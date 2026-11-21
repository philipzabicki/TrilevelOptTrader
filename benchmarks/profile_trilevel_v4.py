"""Read v4 timings from completed artifacts; never starts or modifies a study."""
import argparse
import csv
import json
import statistics
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def profile(run):
    ledger = read(run / "trials.json")
    if ledger["protocol_version"] != "trilevel_full_oracle_v4":
        raise ValueError("Expected the full-development v4 protocol")
    for trial in ledger["trials"]:
        if trial["state"] != "COMPLETE":
            continue
        directory = run / "teachers" / trial["teacher_id"]
        refit = read(directory / "final_refit.json")
        selected = read(directory / "fold0/features/selected_features.json")
        early = read(directory / "early_stopping.json")
        result = read(directory / "result.json")
        timing = refit["timing"]
        wall = (datetime.fromisoformat(trial["told_at"]) -
                datetime.fromisoformat(trial["proposed_at"])).total_seconds()
        row = dict(trial=trial["name"], number=trial["number"],
                   proposal_to_result_s=wall,
                   selection_s=selected["timing"]["sequence_wall_s"],
                   inputs_s=timing["inputs_s"],
                   calibration_s=timing["calibration_wall_s_this_session"],
                   refit_prediction_s=timing["refit_and_prediction_wall_s_this_session"],
                   replay_s=result["replay_wall_s"],
                   calibration_epochs=len(early["epochs"]), refit_epochs=refit["epochs"],
                   columns=selected["n_columns"], feature_workers=selected["workers"],
                   selection_peak_rss_gib=selected["peak_rss_gib"],
                   student_peak_rss_gib=refit["resources"]["peak_rss_gib"],
                   refit_reserved_gb=refit["resources"]["refit_peak_vram_reserved_gb"])
        row["selection_share"] = row["selection_s"] / wall
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path,
                        default=ROOT / "data/results/trilevel/trilevel_full_oracle_v4")
    parser.add_argument("--csv", type=Path, required=True)
    args = parser.parse_args()
    if args.csv.resolve().is_relative_to(args.run.resolve()):
        parser.error("write the CSV outside the study directory")
    rows = list(profile(args.run))
    if not rows:
        parser.error("no completed trials")
    with args.csv.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    recent = rows[-8:]
    print(json.dumps({"completed": len(rows), "recent_trials": [r["trial"] for r in recent],
                      "recent_medians": {k: statistics.median(r[k] for r in recent)
                                         for k in rows[0] if k not in ("trial", "number")}}, indent=2))


if __name__ == "__main__":
    main()
