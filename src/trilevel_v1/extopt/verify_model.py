"""Re-infer one saved fold model on development validation; no fitting or new evaluation.

Run in .venv-nn: python -m trilevel_v1.extopt.verify_model --trial N --fold K.
Scores: fixed tolerance 1e-5 + 1e-5*abs(saved); rows and executed target decisions must match exactly.
The global GPU lock is shared with training workers. The process exits after durable output,
before destroying CUDA buffers on Windows.
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from . import common as C


def verify(cfg, number, k, after_complete=None):
    import torch
    from . import features as F, teacher as T, student as ST, run as R
    from .market import DevGrid
    from .space import from_record
    from .. import base25mc
    from ..students.market_only import labels as LB, prep as PP, train as TR
    from ..students.market_only.prep import apply as scale_matrix
    from ..students.market_only.predict import predict_scores, target_sides
    _, ledger = R.require_plan(cfg)
    tr = ledger["trials"][int(number)]
    fold = C.folds(cfg)[int(k)]
    tid = tr["teacher_id"]
    res = ST.load_result(cfg, tid, k)
    if res is None:
        raise RuntimeError("fold not complete; no model to verify")
    out = ST.stud_dir(cfg, tid, k) / "model_verification.json"
    wp = C.ROOT / res["model"]["weights"]
    if C.sha_file(wp) != res["model"]["weights_sha256"]:
        raise RuntimeError("weights file changed")
    hardware = C.jread(C.run_dir(cfg) / "hardware_events.json") or []
    key = C.sha_obj({"weights": res["model"]["weights_sha256"], "prediction": res["prediction"]["sha256"],
                      "hardware_events": hardware, "verifier_sha": C.sha_file(C.HERE / "verify_model.py"),
                      "torch": torch.__version__, "atol": 1e-5, "rtol": 1e-5})
    old = C.jread(out)
    if old and old.get("complete") and old.get("key") == key:
        C.log(f"model verification {tr['name']} fold {k}: cached, ok={old['ok']}")
        if after_complete:
            after_complete(0 if old["ok"] else 2)
        return old
    with C.file_lock(C.run_dir(cfg) / "gpu.lock", wait=True):
        t0 = time.perf_counter()
        grid = DevGrid(C.expanding_config(cfg))
        ref, _ = T.fold_references(cfg, grid, from_record(tr["params"]), fold, 1, compute=False)
        names, bx, meta = base25mc.load(int(cfg["features"]["base"]["repair_seed"]))
        te, ve = T.fold_rows(grid, fold)
        sel = F.load_selected(cfg, tid, k)
        X, names, evaluation_sources = F.assemble(cfg, sel, names, bx, ve, return_sources=True)
        if evaluation_sources != res["features"]["evaluation_sources"]:
            raise RuntimeError("evaluation feature sources differ from the model result")
        X[np.isinf(X)] = np.nan
        avail = np.asarray(meta["features_available"], bool)
        rr = LB.support_rows(ref["g"].n, ref["g"].L, grid.warm)
        rr = rr[avail[rr]]
        pp = PP.fit(X, rr)
        if PP.sha(pp) != res["model"]["signature"]["preprocessing_sha"]:
            raise RuntimeError("recomputed preprocessing differs from the model signature")
        Xn = scale_matrix(X, pp)
        rows, saved, sides = ST.read_prediction_checked(ST.stud_dir(cfg, tid, k) / "valid_prediction.parquet",
                                                       res["prediction"])
        ck = torch.load(wp, map_location="cuda", weights_only=False)
        model = TR.build(res["model"]["recipe"], len(names), int(cfg["student"]["seed"]), "cuda")
        model.load_state_dict(ck["model"])
        xt = torch.as_tensor(Xn, device="cuda", dtype=torch.float32)
        scores = predict_scores(model, xt, rows + te)
        current = ST.carry_unavailable(target_sides(scores), avail[rows + te])
        delta = np.abs(scores.astype(np.float64) - saved.astype(np.float64))
        finite = bool(np.isfinite(scores).all())
        close = bool(np.all(delta <= 1e-5 + 1e-5 * np.abs(saved)))
        decisions_equal = bool(np.array_equal(current, sides))
        weights_finite = all(bool(torch.isfinite(p).all()) for p in model.parameters())
        result = {"t": C.now(), "key": key, "trial": tr["name"], "teacher_id": tid, "fold": int(k),
                  "kind": "re-inference of saved weights; no fit, no new objective", "weights_sha256": C.sha_file(wp),
                  "prediction_sha256": res["prediction"]["sha256"], "preprocessing_equal": True,
                  "rows": int(len(rows)), "scores_bitwise_equal": bool(np.array_equal(scores, saved)),
                  "score_atol": 1e-5, "score_rtol": 1e-5, "max_abs_score_difference": float(delta.max()),
                  "scores_within_fixed_tolerance": close, "scores_finite": finite, "weights_finite": weights_finite,
                  "decisions_equal": decisions_equal, "decision_differences": int((current != sides).sum()),
                  "torch": torch.__version__, "device": torch.cuda.get_device_name(0),
                  "inference_peak_allocated_gb": torch.cuda.max_memory_allocated() / 1e9,
                  "inference_peak_reserved_gb": torch.cuda.max_memory_reserved() / 1e9,
                  "hardware_events": hardware, "seconds": time.perf_counter() - t0,
                  "ok": bool(close and finite and weights_finite and decisions_equal), "complete": True}
        C.jwrite(result, out)
        C.log(f"model verification {tr['name']} fold {k}: ok={result['ok']}, max score delta "
              f"{result['max_abs_score_difference']:.3g}, decision differences {result['decision_differences']}")
        if after_complete:
            after_complete(0 if result["ok"] else 2)
        return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trial", type=int, required=True)
    p.add_argument("--fold", type=int, required=True)
    a = p.parse_args()
    C.high_qos()
    verify(C.load_config(), a.trial, a.fold, after_complete=C.exit_worker)


if __name__ == "__main__":
    main()
