"""Read historical trilevel timings without running the study or writing its artifacts."""

import argparse
import csv
import json
import re
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUN_V3 = ROOT / "data/results/trilevel/trilevel_ninefold_student_v3"
STAMP = re.compile(r"^\[(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)\]\s+(.*)$")
GENS = ("RP", "VP", "ADX", "MACD", "CHAIKIN", "KC", "BB", "STOCH", "MA")


def read(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def seconds(later, earlier):
    return (later - earlier).total_seconds()


def calibration(trial_dir, curves):
    import torch

    epochs = []
    for k, curve in enumerate(curves):
        path = trial_dir / "calibration" / str(k) / "last.pt"
        if not path.is_file():
            return {}
        with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
            record = torch.load(path, map_location="cpu", mmap=True, weights_only=True)["rec"]
        fold_epochs = record["epochs"]
        if [ep["validation"]["J"] for ep in fold_epochs] != curve:
            raise ValueError(f"Calibration curves differ from checkpoint {path}")
        epochs.extend(fold_epochs)
    return {
        "cal_train_s": sum(ep["train_seconds"] for ep in epochs),
        "cal_validation_s": sum(ep["validation_seconds"] for ep in epochs),
        "cal_recorded_checkpoint_s": sum(
            ep["epoch_seconds_total"] - ep["train_seconds"] - ep["validation_seconds"]
            for ep in epochs if "epoch_seconds_total" in ep
        ),
        "cal_checkpoint_count_with_timing": sum("epoch_seconds_total" in ep for ep in epochs),
        "cal_peak_allocated_gb": max((ep["peak_vram_gb"] for ep in epochs), default=None),
    }


def v3_log_events(log_paths):
    events = {}
    for path in log_paths:
        for line in path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
            match = STAMP.match(line)
            if match:
                events.setdefault(path, []).append((datetime.fromisoformat(match[1]), match[2]))
    return events


def v3_phases(events, trial, outer, wall, reference_manifest):
    name, tid = trial["name"], trial["teacher_id"]
    for path, lines in events.items():
        selection = [t for t, m in lines if m.startswith(f"{tid} fold {outer}: selection complete")]
        outer_labels = [t for t, m in lines if m.startswith(f"{tid} fold {outer}: labels")]
        cal_labels = [t for t, m in lines if m.startswith(f"{tid} fold 8: labels")]
        epochs = [t for t, m in lines if m.startswith(f"{name}: wspólna epoka ")]
        replay = [t for t, m in lines if m.startswith(f"{name} fold 8: epoka ")]
        if any(len(a) != 1 for a in (selection, outer_labels, cal_labels, replay)) or not epochs:
            continue
        outer_end = datetime.fromisoformat(reference_manifest["t"]).replace(tzinfo=None)
        if not -1 < seconds(outer_labels[0], outer_end) < 2:
            continue  # Stale manifest or a label event from another session.
        end = datetime.fromisoformat(trial["told_at"]).replace(tzinfo=None)
        post = seconds(end, replay[0])
        first = wall - seconds(end, outer_end)
        if not 0 <= post < 15 or first < -0.1 or not outer_end < selection[0] < cal_labels[0] < epochs[-1] < replay[0]:
            continue
        return dict(log=path.name, log_outer_setup_s=first,
                    log_selection_interval_s=seconds(selection[0], outer_end),
                    log_calibration_labels_s=seconds(cal_labels[0], selection[0]),
                    log_calibration_worker_s=seconds(epochs[-1], cal_labels[0]),
                    log_replay_s=seconds(replay[0], epochs[-1]), post_worker_s=post)
    return {}


def profile(run, log_paths, checkpoints):
    ledger = read(run / "trials.json")
    plan = read(run / "plan.json")
    if ledger["protocol_version"] != "trilevel_ninefold_student_v3":
        raise ValueError("Expected the trilevel ninefold v3 protocol")
    outer = plan["fixed"]["selection_horizon"]["fold"]
    segments = v3_log_events(log_paths)
    for trial in ledger["trials"]:
        tid = trial["teacher_id"]
        directory = run / "teachers" / tid
        fold = directory / f"fold{outer}"
        selected = read(fold / "features/selected_features.json")
        seq = read(fold / "features/sequence.json")
        early = read(directory / "early_stopping.json")
        timings = selected.get("timing", {})
        steps = seq.get("steps", [])
        # Two steps may share one prepared Stage when BASE+ does not change.
        stages = {(s["base_plus_hash_before"], s["stage_timing"]["prepare_s"]): s["stage_timing"] for s in steps}
        curves = early.get("curves_J", [])
        row = dict(trial=trial["name"], state=trial["state"], teacher=tid, f=trial["params"]["f"],
                   h_min=trial["params"]["h_min"], columns=selected.get("n_columns"),
                   feature_workers=selected.get("workers"),
                   cal_epochs_common=early.get("stopping", {}).get("epochs_common"),
                   cal_fold_epochs=sum(map(len, curves)) if curves else None, selected_epoch=early.get("selected_epochs"),
                   select_last_session_s=timings.get("sequence_wall_s"),
                   select_studies_s=timings.get("study_wall_s"),
                   select_unique_stage_prepare_s=sum(v["prepare_s"] for v in stages.values()) if stages else None,
                   select_f0_s=sum(v["f0_s"] for v in stages.values()) if stages else None,
                   generation_task_s=timings.get("generation_cpu_s_sum"),
                   scoring_task_s=timings.get("evaluation_cpu_s_sum"),
                   select_peak_rss_gib=selected.get("peak_rss_gib"))
        for family in GENS:
            row[f"study_{family}_s"] = sum(s["study_wall_s"] for s in steps if s["generator"] == family) if steps else None
        wall = trial.get("wall_s_this_session")
        timing = read(directory / "training_timing.json")
        row.update(wall_this_session_s=wall, training_replay_wall_s=timing.get("wall_s"),
                   training_peak_rss_gib=timing.get("peak_rss_gib"))
        if wall is not None:
            row.update(v3_phases(segments, trial, outer, wall, read(fold / "labels/manifest.json")))
        if checkpoints and curves:
            row.update(calibration(directory, curves))
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN_V3)
    parser.add_argument("--checkpoints", action="store_true", help="also read epoch timings with PyTorch")
    parser.add_argument("--csv", type=Path, required=True)
    args = parser.parse_args()
    if args.csv.resolve().is_relative_to(args.run.resolve()):
        parser.error("write the CSV outside the study directory")
    sources = sorted(args.run.glob("*.out.log"))
    rows = list(profile(args.run, sources, args.checkpoints))
    with args.csv.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
