"""Common-J FoldModel calibration, followed by replay of that exact common epoch.

No refit. Uses the existing CUDA trainer, prediction format and mtm_v2 executor.
"""
from __future__ import annotations

import time

import numpy as np

from . import common as C, features as F, student as ST, teacher as T


def restore_epoch(fm, epoch):
    import torch
    path = fm.epoch_weights_path(epoch)
    ck = torch.load(path, map_location=fm.dev, weights_only=False)
    if ck["epoch"] != epoch or ck["signature"] != fm.sig:
        raise RuntimeError("selected common epoch checkpoint has another signature/epoch")
    fm.model.load_state_dict(ck["model"])
    return path


def train(cfg, trial, inner, outer):
    import torch
    from ..students.market_only import evaluate as EV, expanding as EX, family_eval as FE
    from ..students.market_only import family_refit as FR, labels as LB, prep
    from ..students.market_only.prep import apply as scale_apply
    from ..students.market_only.predict import predict_scores, target_sides
    from ..students.market_only.train import TrainData, SOFT
    from . import market as M, space as S

    C.high_qos()
    torch.set_num_threads(int(cfg["execution"]["student_cpu_threads"]))
    ec = C.expanding_config(cfg)
    grid, data = M.DevGrid(ec), F.ExtDev(cfg)
    tid, p = trial["teacher_id"], S.from_record(trial["params"])
    od = C.trial_dir(cfg, tid)
    sel = F.load_selected(cfg, tid, outer["fold"])
    if sel is None:
        raise RuntimeError("one completed feature selection is required")
    if not np.array_equal(data.bmeta["minute_start_ns"], grid.t_ns):
        raise RuntimeError("BASE/market minute grids differ")
    saved = C.jread(od / "early_stopping.json")
    if saved and saved["feature_set"] != sel["unit_key"]:
        raise RuntimeError("early stopping belongs to another feature set")
    if saved and all(ST.load_result(cfg, tid, f["fold"]) for f in inner):
        return
    start = time.perf_counter()
    peak = C.Peak()
    end = grid.row(outer["train"][1])
    X, names = F.assemble(cfg, sel, data.base_names, data.base_x, end)
    X[np.isinf(X)] = np.nan
    es, tc = ec["early_stopping"], ec["training"]
    recipe = ST.recipe_of(cfg)
    models, inputs = {}, {}
    for f in inner:
        k = f["fold"]
        te, ve = T.fold_rows(grid, f)
        rt, rv = T.fold_references(cfg, grid, p, f, 1, compute=False)
        lab = T.load_labels(cfg, tid, k)
        if lab["manifest"]["source"]["source_sha256"] != rt["source_sha256"]:
            raise RuntimeError("training target reference changed")
        rows = LB.support_rows(rt["g"].n, rt["g"].L, grid.warm)
        rows = rows[data.available[rows]]
        counts = np.r_[0, (data.available_at[:te] > f["train"][1]).cumsum()]
        rows = rows[counts[rows + 1] == counts[rows - recipe["L"] + 1]]
        if not len(rows) or not LB.check_label_end(grid.minutes, rows, f["train"][1]):
            raise RuntimeError("invalid training support / future training labels")
        pp = prep.fit(X[:te], rows)
        side = LB.reference_side(rv["g"], rv["trades"])
        inputs[k] = (te, ve, rows, lab["q"][rows], pp, rv, side)
        sig = {"protocol": cfg["protocol_version"], "feature_set": sel["unit_key"], "columns": names,
               "fold": f, "labels": lab["manifest"]["key"], "scaler": prep.sha(pp),
               "validation_ref": rv["source_sha256"]}
        models[k] = FR.FoldModel(recipe, len(rows), len(names), tc, es, od / "calibration" / str(k),
                                 sig, tc["step_mode"], "cuda", epoch_weights=True)
        C.jwrite(prep.to_json(pp, names), C.fold_dir(cfg, tid, k) / "preprocessing.json")

    def data_of(k):
        te, ve, rows, q, pp, rv, side = inputs[k]
        d = TrainData(scale_apply(X[:ve], pp), rows, q, "cuda", target_kind=SOFT)
        vr = np.arange(rv["g"].L, dtype=np.int64)

        def validate(model):
            scores = predict_scores(model, d.X, te + vr)
            sides = ST.carry_unavailable(target_sides(scores), data.available[te + vr])
            pos = EV.raw_positions(EV.full_targets(rv["g"].n, vr, sides), rv["g"].exe, 0, rv["g"].L)
            return EX.metrics_summary(EV.compare(side, pos, grid.minutes[te:ve], 0, rv["g"].L), sides)
        return d, validate

    def on_epoch(e, stop):
        C.jwrite({"feature_set": sel["unit_key"], "curves_J": FR.fold_curves(models), "stopping": stop},
                 od / "calibration_progress.json")
        C.log(f"{trial['name']}: wspólna epoka {e}, J={stop['means'][-1]:.6f}, "
              f"najlepsza={stop['best_epoch']}")

    if saved is None:
        stop = FR.common_loop(models, data_of, es["patience"], es["min_delta"], es["max_epochs"],
                              on_epoch=on_epoch, log=C.log)
        saved = {"protocol": cfg["protocol_version"], "feature_set": sel["unit_key"],
                 "curves_J": FR.fold_curves(models), "stopping": stop, "selected_epochs": int(stop["best_epoch"])}
        C.jwrite(saved, od / "early_stopping.json")
    E = saved["selected_epochs"]
    for f in inner:
        k = f["fold"]
        if ST.load_result(cfg, tid, k):
            continue
        te, ve, rows, q, pp, rv, side = inputs[k]
        fm = models[k]
        wp = restore_epoch(fm, E)
        d, validate = data_of(k)
        vr = np.arange(rv["g"].L, dtype=np.int64)
        scores = predict_scores(fm.model, d.X, te + vr)
        av = data.available[te + vr]
        sides = ST.carry_unavailable(target_sides(scores), av)
        out = ST.stud_dir(cfg, tid, k)
        fp = out / "valid_prediction.parquet"
        pred = FE.write_prediction(fp, vr, grid.minutes[te:ve][vr], scores, sides)
        rr, sc, ss = ST.read_prediction_checked(fp, pred)
        res = EV.evaluate_prediction(ST.BlockGrids(grid, rv, te, ve), "valid", rr, ss, side, f"v3_{tid}_{k}")
        ST.read_prediction_checked(fp, pred)
        stu = ST.account(res["economics"], rv["g"].equity0)
        stu.update(checks_ok=bool(res["checks"]["ok"]), J=res["metrics"]["J"],
                   decisions_carried_unavailable=int((~av).sum()))
        if stu["J"] != saved["curves_J"][k][E - 1]:
            raise RuntimeError("restored common epoch does not reproduce its recorded validation J")
        orc = ST.oracle_account(rv, side, f"v3_{tid}_{k}_oracle")
        ev = EV.write_eval(out, "valid", res, {"prediction": pred, "fold": f, "epoch": E})
        if ev["status"] != "COMPLETE" or not orc["checks_ok"]:
            raise RuntimeError("fold booking checks failed")
        result = {"protocol": cfg["protocol_version"], "teacher_id": tid, "fold": k,
                  "train_utc": f["train_utc"], "valid_utc": f["valid_utc"],
                  "features": {"unit_key": sel["unit_key"], "columns": names},
                  "model": {"epochs": E, "weights": C.rel(wp), "weights_sha256": C.sha_file(wp),
                            "signature": fm.sig, "recipe": recipe, "epochs_executed": fm.epochs_done,
                            "peak_vram_allocated_through_prediction_gb": torch.cuda.max_memory_allocated() / 1e9,
                            "peak_vram_reserved_through_prediction_gb": torch.cuda.max_memory_reserved() / 1e9},
                  "preprocessing": C.rel(C.fold_dir(cfg, tid, k) / "preprocessing.json"),
                  "preprocessing_sha256": C.sha_file(C.fold_dir(cfg, tid, k) / "preprocessing.json"),
                  "prediction": pred, "student": stu, "oracle": orc, "equity0": rv["g"].equity0,
                  "terminal": "mtm_v2", "complete": True, "t": C.now()}
        C.jwrite(result, out / "result.json")
        C.log(f"{trial['name']} fold {k}: epoka {E}, zwrot {stu['equity_ratio'] - 1:+.2%}")
        del d, validate
        torch.cuda.empty_cache()
    C.jwrite({"wall_s": time.perf_counter() - start, "peak_rss_gib": peak.gib(),
              "scope": "this training/replay session"}, od / "training_timing.json")
