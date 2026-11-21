"""Select the epoch in June, refit a fresh Student, and independently book July predictions."""
from __future__ import annotations

import math
import time

import numpy as np

from . import common as C, features as F, student as ST, teacher as T
from .next_status import progress
from .next_study import SLOT, ns, full_reference


def result_path(cfg, tid):
    return C.trial_dir(cfg, tid) / "result.json"


def bounds(grid, period):
    return grid.row(ns(period["train_utc"][1])), grid.row(ns(period["valid_utc"][1]))


def training_rows(grid, data, train_end, width):
    from ..students.market_only.labels import check_label_end, support_rows

    rows = support_rows(train_end, train_end - 1, grid.warm)
    rows = rows[data.available[rows]]
    if len(rows) == 0 or rows[0] < width - 1:
        raise ValueError("invalid Student training support")
    cutoff = grid.history_ns + train_end * C.NS_MIN
    unknown = data.available_at[:train_end] > cutoff
    counts = np.r_[0, unknown.cumsum()]
    rows = rows[counts[rows + 1] == counts[rows - width + 1]]
    if len(rows) == 0 or not check_label_end(grid.minutes, rows, cutoff):
        raise ValueError("invalid Student training rows at the cutoff")
    return rows


def model_inputs(grid, data, X, names, targets, recipe, tcfg, es, period, signature, out, device, epochs=None):
    from ..students.market_only import family_refit as FR, prep
    from ..students.market_only.prep import apply as scale_matrix
    from ..students.market_only.train import TrainData, SOFT

    te, ve = bounds(grid, period)
    rows = training_rows(grid, data, te, recipe["L"])
    pp = prep.fit(X[:te], rows)
    sc = prep.to_json(pp, names)
    sig = dict(signature, calendar=period, scaler_sha=sc["sha"], epochs=epochs,
               training_rows=[int(rows[0]), int(rows[-1]), len(rows)])
    fm = FR.FoldModel(recipe, len(rows), len(names), tcfg, es, out / "model", sig,
                      tcfg["step_mode"], device, log=C.log, epoch_weights=epochs is not None)
    C.jwrite(sc, out / "scaler.json")
    d = TrainData(scale_matrix(X[:ve], pp), rows, targets[rows], device, target_kind=SOFT)
    return fm, d


def calibrate(grid, data, X, names, targets, side, recipe, tcfg, es, period, signature, out, device):
    from ..students.market_only import evaluate as EV, expanding as EX, family_refit as FR
    from ..students.market_only.predict import predict_scores, target_sides

    path = out / "early_stopping.json"
    saved = C.jread(path)
    if saved is not None:
        if saved["inputs"] != signature or saved["calendar"] != period:
            raise RuntimeError("epoch selection belongs to different inputs")
        return saved
    te, ve = bounds(grid, period)
    _, g = grid.sub(te, ve)
    rows = np.arange(g.L, dtype=np.int64)
    fm, inputs = model_inputs(grid, data, X, names, targets, recipe, tcfg, es, period, signature,
                             out / "calibration", device)
    progress(out, "calibration", epochs=fm.epochs_done, limit=es["max_epochs"])

    def validate(model):
        scores = predict_scores(model, inputs.X, te + rows)
        sides = ST.carry_unavailable(target_sides(scores), data.available[te + rows])
        pos = EV.raw_positions(EV.full_targets(g.n, rows, sides), g.exe, 0, g.L)
        return EX.metrics_summary(EV.compare(side[te:ve], pos, grid.minutes[te:ve], 0, g.L), sides)

    def report_epoch(e, cs):
        C.log(f"  calibration epoch {e}: J {cs['means'][-1]:.6f}")
        progress(out, "calibration", epochs=e, limit=es["max_epochs"], best_epoch=cs["best_epoch"],
                 best_J=cs["best"], latest_J=cs["means"][-1])

    stop = FR.common_loop({0: fm}, lambda _: (inputs, validate), es["patience"], es["min_delta"], es["max_epochs"],
                          on_epoch=report_epoch,
                          log=C.log)
    record = {"inputs": signature, "calendar": period, "stopping": stop, "selected_epochs": int(stop["best_epoch"]),
              "epochs": fm.rec["epochs"], "n_training_rows": inputs.n, "validation_decision_rows": len(rows)}
    C.jwrite(record, path)
    return record


def refit_and_predict(cfg, grid, data, X, names, sources, targets, recipe, tcfg, period, signature,
                      epochs, out, device):
    from ..students.market_only import family_eval as FE
    from ..students.market_only.predict import predict_scores, target_sides

    te, ve = bounds(grid, period)
    _, g = grid.sub(te, ve)
    fm, inputs = model_inputs(grid, data, X, names, targets, recipe, tcfg, ST.stopping_block(cfg),
                             period, signature, out / "refit", device, epochs=epochs)
    progress(out, "refit", epochs=fm.epochs_done, limit=epochs)
    while fm.epochs_done < epochs:
        fm.epoch(inputs)
        ep = fm.rec["epochs"][-1]
        progress(out, "refit", epochs=ep["epoch"], limit=epochs, latest_ce=ep["train_loss_mean"])
        C.log(f"  refit epoch {ep['epoch']}/{epochs}: soft CE {ep['train_loss_mean']:.5f} "
              f"({ST.epoch_seconds(ep):.1f}s)")
    if fm.epochs_done != epochs:
        raise RuntimeError("refit checkpoint exceeds the selected epoch")
    wp = fm.epoch_weights_path(epochs)
    progress(out, "prediction")
    rows = np.arange(g.L, dtype=np.int64)
    scores = predict_scores(fm.model, inputs.X, te + rows)
    available = data.available[te + rows]
    sides = ST.carry_unavailable(target_sides(scores), available)
    prediction = FE.write_prediction(out / "july_prediction.parquet", rows, grid.minutes[te:ve][rows], scores, sides)
    return {"inputs": signature, "calendar": period, "epochs": epochs, "weights": C.rel(wp),
            "weights_sha256": C.sha_file(wp), "model_signature": fm.sig, "parameters": fm.rec["params"],
            "n_training_rows": inputs.n, "refit_epochs": fm.rec["epochs"], "prediction": prediction,
            "carried_decisions": int((~available).sum()), "feature_sources": sources,
            "lr_horizon_epochs": int(fm.es["max_epochs"])}


def check_refit(out, signature, record):
    if record["inputs"] != signature:
        raise RuntimeError("refit metadata belongs to different inputs")
    if C.sha_file(C.ROOT / record["weights"]) != record["weights_sha256"]:
        raise RuntimeError("refit weights differ from their manifest")
    return ST.read_prediction_checked(out / "july_prediction.parquet", record["prediction"])


def train(cfg, tid, p, cal, plan_key, device="cuda"):
    import torch
    from ..students.market_only.labels import reference_side
    from . import market as M

    peak = C.Peak()
    t0 = time.perf_counter()
    od = C.trial_dir(cfg, tid)
    ec = C.expanding_config(cfg)
    grid = M.DevGrid(ec)
    rt = full_reference(cfg, grid, p, cal, compute=False)
    selected = F.load_selected(cfg, tid, SLOT)
    manifest = C.jread(T.label_dir(cfg, tid, SLOT) / "manifest.json")
    if not (rt and selected and manifest and selected["labels_key"] == manifest["key"] and
            manifest["source"]["source_sha256"] == rt["source_sha256"]):
        raise RuntimeError("Student must use the feature selection and labels of the full Oracle")
    signature = {"plan": plan_key, "teacher_id": tid, "source_sha256": rt["source_sha256"],
                 "labels_key": manifest["key"], "feature_set": selected["unit_key"]}
    saved = C.jread(od / "final_refit.json")
    if saved:
        check_refit(od, signature, saved)
        return saved
    data = F.ExtDev(cfg)
    if not np.array_equal(data.bmeta["minute_start_ns"], grid.t_ns):
        raise RuntimeError("BASE and market minute grids differ")
    labels = T.load_labels(cfg, tid, SLOT)
    if labels["manifest"]["key"] != manifest["key"]:
        raise RuntimeError("full-development labels changed during training")
    X, names, sources = F.assemble(cfg, selected, data.base_names, data.base_x, grid.n, return_sources=True,
                                   market_data=data)
    inputs_s = time.perf_counter() - t0
    recipe, tcfg, es = ST.recipe_of(cfg), ec["training"], ec["early_stopping"]
    side = reference_side(grid.g, rt["trades"])
    t1 = time.perf_counter()
    cuda = str(device).startswith("cuda")
    saved = calibrate(grid, data, X, names, labels["q"], side, recipe, tcfg, es, cal["calibration"],
                      signature, od, device)
    calibration_s = time.perf_counter() - t1
    if cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    epochs = saved["selected_epochs"]
    if not 1 <= epochs <= es["max_epochs"] == cfg["student"]["lr_horizon_epochs"]:
        raise ValueError("selected epoch outside the configured LR horizon")
    t2 = time.perf_counter()
    result = refit_and_predict(cfg, grid, data, X, names, sources, labels["q"], recipe, tcfg,
                               cal["refit_and_replay"], signature, epochs, od, device)
    result["timing"] = {"inputs_s": inputs_s, "calibration_wall_s_this_session": calibration_s,
                        "refit_and_prediction_wall_s_this_session": time.perf_counter() - t2}
    result["resources"] = {"peak_rss_gib": peak.gib(), "device": device,
                           "refit_peak_vram_reserved_gb": torch.cuda.max_memory_reserved() / 1e9 if cuda else None}
    C.jwrite(result, od / "final_refit.json")
    return result


def replay_student(cfg, grid, tid, cal, plan_key, selected, rt):
    from ..students.market_only import evaluate as EV
    from ..students.market_only.labels import reference_side

    out = C.trial_dir(cfg, tid)
    signature = {"plan": plan_key, "teacher_id": tid, "source_sha256": rt["source_sha256"],
                 "labels_key": selected["labels_key"], "feature_set": selected["unit_key"]}
    refit = C.jread(out / "final_refit.json")
    rows, scores, sides = check_refit(out, signature, refit)
    te, ve = bounds(grid, cal["refit_and_replay"])
    hz, g = grid.sub(te, ve)
    if not np.array_equal(rows, np.arange(g.L)) or not np.isfinite(scores).all():
        raise RuntimeError("July predictions do not cover the evaluation rows")
    side = reference_side(grid.g, rt["trades"])[te:ve]
    bg = ST.BlockGrids(grid, {"hz": hz, "g": g}, te, ve)
    t0 = time.perf_counter()
    if g.equity0 != cfg["replay"]["equity0"]:
        raise ValueError("July Student replay must use the configured starting equity")
    res = EV.evaluate_prediction(bg, "valid", rows, sides, side, f"{tid}_july_student")
    ev = EV.write_eval(out, "july_replay", res, {"teacher_id": tid, "prediction": refit["prediction"],
                                               "calendar": cal["refit_and_replay"]})
    if ev["status"] != "COMPLETE":
        raise RuntimeError(f"{tid}: July replay checks failed")
    student = ST.account(ev["economics"], g.equity0, allow_nonpositive=True)
    student.update(J=ev["metrics"]["J"], accuracy=ev["metrics"]["accuracy"])
    july_start = rt["equity_before_replay"]
    oracle_end = rt["replay_equity_final"]
    oracle = {"period_utc": cal["oracle_utc"], "equity0": grid.g.equity0, "equity_final": oracle_end,
              "log_equity_ratio_development": math.log(oracle_end / grid.g.equity0),
              "equity_before_july": july_start,
              "july_log_equity_ratio": math.log(oracle_end / july_start) if july_start > 0 else None,
              "reference": T.ref_meta(rt)}
    result = {"inputs": signature, "student": student, "oracle": oracle,
              "model": {k: refit[k] for k in ("epochs", "weights", "weights_sha256", "lr_horizon_epochs")},
              "replay": C.rel(out / "july_replay.json"), "replay_sha256": C.sha_file(out / "july_replay.json"),
              "replay_wall_s": time.perf_counter() - t0, "complete": True}
    C.jwrite(result, result_path(cfg, tid))
    C.log(f"  July replay: {student['equity_final']:,.2f} USDC | Y {student['log_equity_ratio']:.6f}")
    return result


def check_result(cfg, tid, plan_key, result):
    sig = result["inputs"]
    if not result["complete"] or sig["plan"] != plan_key or sig["teacher_id"] != tid:
        raise RuntimeError("July replay belongs to a different trial or plan")
    if C.sha_file(C.ROOT / result["replay"]) != result["replay_sha256"]:
        raise RuntimeError("July replay differs from its manifest")
    od = C.trial_dir(cfg, tid)
    check_refit(od, sig, C.jread(od / "final_refit.json"))
    return result
