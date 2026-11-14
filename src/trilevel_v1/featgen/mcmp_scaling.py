"""Scaling of the dominant operations with all allowed rows of fold 5 (instruction 2026-11-14 NAPRAWA_LUK section 12.1):
first teacher, largest context, one configuration per family (the first of the frozen subset), train = every allowed row
of B0..B4, validation = every allowed row of B5 (no sampling). Method B is run in full. Method A: the exact neighbour
search is measured on validation chunks first (CPU numba float64; CuPy float32 / float64 GEMM + selection as a probe
with transfers and synchronisation), the full cost extrapolated; it is run in full (chunked, exact, CPU) only when the
estimate for the three configurations is <= the threshold recorded in scaling/plan.json before the measurement,
otherwise NOT_RUN_COST. Nothing here is a sample presented as the full run."""
from __future__ import annotations

import json
import time

import numpy as np

from . import gen3, mcmp, mcmp_real, select5

THRESHOLD_S = 7200.0
CHUNK = 512


def run(log=print) -> dict:
    from hlhist.io import atomic_write_json
    from . import common
    cfg = mcmp.load_config()
    v5cfg = select5.load_config()
    root = mcmp_real.out_root(cfg) / "scaling"
    root.mkdir(parents=True, exist_ok=True)
    plan = mcmp_real.make_plan(log=log)
    sid = cfg["teachers"][0]
    tp = plan["teachers"][sid]
    cx = tp["contexts"][-1]
    cmap = {c["key"]: c for c in plan["pool"]["candidates"]}
    fams = cfg["pool"]["families"]
    keys = [next(k for k in plan["pool"]["subset"] if cmap[k]["family"] == f) for f in fams]
    pf = root / "plan.json"
    sp = {"teacher": sid, "context": cx["id"], "columns": cx["columns"], "fold": 5, "configs": keys,
          "rule_a": f"run the exact chunked CPU search only if the measured estimate for the 3 configurations <= "
                    f"{THRESHOLD_S:.0f} s, else NOT_RUN_COST (recorded before the measurement)",
          "threshold_s": THRESHOLD_S, "chunk_rows": CHUNK, "created_at": select5.now()}
    if pf.exists():
        old = json.loads(pf.read_text())
        if {k: old[k] for k in ("teacher", "context", "configs", "threshold_s")} != \
                {k: sp[k] for k in ("teacher", "context", "configs", "threshold_s")}:
            raise RuntimeError("scaling plan differs")
        sp = old
    else:
        atomic_write_json(sp, pf)
    resf = root / "results.json"
    res = json.loads(resf.read_text()) if resf.exists() else {"plan": sp}
    meter = common.PeakRSS()
    data = mcmp_real.RealData(37)
    teacher = data.teacher(sid, v5cfg)
    X = np.ascontiguousarray(np.column_stack([data.base_x] + [data.gen(c["family"], c["params"]) for c in cx["configs"]]))
    names = list(data.base_names) + [n for c in cx["configs"] for n in gen3.column_names(c["family"], c["params"])]
    f5 = teacher.folds[-1]
    fold = {"fold": 5, "train": f5["train"], "val": f5["val"], "a": f5["val_block"][0], "b": f5["val_block"][1],
            "n_val": f5["val_block"][1] - f5["val_block"][0]}
    shifts = [int(x) for x in tp["shifts"][cx["id"]]["5"]]
    res["rows"] = {"train": int(fold["train"].size), "val": int(fold["val"].size), "x_columns": int(X.shape[1])}
    t0 = time.perf_counter()
    prep = mcmp.FoldPrep(X, names, teacher.q, fold, shifts)
    res["encode_s"] = time.perf_counter() - t0
    Z = {k: np.ascontiguousarray(data.gen(cmap[k]["family"], cmap[k]["params"]), dtype=np.float64) for k in keys}
    zc = {k: prep.z_coords(Z[k], gen3.column_names(cmap[k]["family"], cmap[k]["params"])) for k in keys}
    mb, ma = cfg["method_b"], cfg["method_a"]
    # ---- method B, full
    if "B" not in res:
        t0 = time.perf_counter()
        pb = prep.prep_b(mb["x_components"], mb["ridge_rel"], 37, f"{sid}|{cx['id']}")
        rb = {"prepare_s": time.perf_counter() - t0, "p": pb["p"], "configs": {}}
        for k in keys:
            t1 = time.perf_counter()
            r = prep.eval_b(zc[k], mb["x_components"], mb["xz_components"], mb["ridge_rel"], 37,
                            f"{sid}|{cx['id']}", k)
            pen = max(0.0, *r["T"][1:])
            rb["configs"][k] = {"family": cmap[k]["family"], "T": r["T"], "score_fold5": r["T"][0] - pen,
                                "seconds": time.perf_counter() - t1}
        rb["peak_rss_gb"] = meter.gb()
        res["B"] = rb
        atomic_write_json(res, resf)
        log(f"scaling B full fold 5: prepare {rb['prepare_s']:.1f}s, {[round(v['seconds'], 1) for v in rb['configs'].values()]}")
        prep.B.clear()
    # ---- method A: measurement on chunks (CPU) + GPU probe, estimate, decision
    if "A_measure" not in res:
        nv, ntr = fold["val"].size, fold["train"].size
        c = slice(0, CHUNK)
        DXc = np.empty((CHUNK, ntr))
        mcmp.sqdist(prep.CXv[c], prep.CXtr, DXc)                 # compile / warm
        t0 = time.perf_counter()
        mcmp.sqdist(prep.CXv[c], prep.CXtr, DXc)
        t_dx = time.perf_counter() - t0
        prior = mcmp.soft_prior(prep.Qtr, ma["prior_pseudocount"])
        ce = np.empty(CHUNK)
        tt = np.empty(CHUNK, np.int64)
        ztr, zv, _ = zc[keys[-1]]                                 # the widest configuration (RP)
        mcmp.knn_ce(DXc, 0.5, zv[0][c], ztr, 0.5, ma["k"], prep.Qtr, prior, ma["alpha"], prep.Qv[c], ce, tt)
        t0 = time.perf_counter()
        mcmp.knn_ce(DXc, 0.5, zv[0][c], ztr, 0.5, ma["k"], prep.Qtr, prior, ma["alpha"], prep.Qv[c], ce, tt)
        t_knn = time.perf_counter() - t0
        n_chunks = int(np.ceil(nv / CHUNK))
        est = n_chunks * (t_dx + t_knn * (1 + 4 * len(keys)))
        gpu = gpu_probe(prep.CXv[:2048], prep.CXtr, ma["k"])
        res["A_measure"] = {"chunk_rows": CHUNK, "dx_chunk_s": t_dx, "knn_chunk_s_widest": t_knn,
                            "chunks": n_chunks, "estimate_s_3_configs": est, "dims_x": int(prep.CXtr.shape[1]),
                            "dims_z_widest": int(ztr.shape[1]), "dx_chunk_gb": DXc.nbytes / 1e9, "gpu_probe": gpu,
                            "decision": "RUN" if est <= THRESHOLD_S else "NOT_RUN_COST"}
        del DXc
        atomic_write_json(res, resf)
        log(f"scaling A measure: estimate {est:.0f}s -> {res['A_measure']['decision']}; gpu {gpu}")
    if res["A_measure"]["decision"] == "RUN" and "A" not in res:
        t0 = time.perf_counter()
        nv, ntr = fold["val"].size, fold["train"].size
        prior = mcmp.soft_prior(prep.Qtr, ma["prior_pseudocount"])
        LX = 0.0
        L = {k: [0.0] * 4 for k in keys}
        DXc = np.empty((CHUNK, ntr))
        ce = np.empty(CHUNK)
        tt = np.empty(CHUNK, np.int64)
        for s0 in range(0, nv, CHUNK):
            c = slice(s0, min(nv, s0 + CHUNK))
            m = c.stop - c.start
            D = DXc[:m]
            mcmp.sqdist(prep.CXv[c], prep.CXtr, D)
            mcmp.knn_ce(D, 1.0, np.empty((m, 0)), np.empty((ntr, 0)), 0.0, ma["k"], prep.Qtr, prior, ma["alpha"],
                        prep.Qv[c], ce[:m], tt[:m])
            LX += float(ce[:m].sum())
            for k in keys:
                ztr, zv, _ = zc[k]
                for j in range(4):
                    mcmp.knn_ce(D, 0.5, zv[j][c], ztr, 0.5, ma["k"], prep.Qtr, prior, ma["alpha"], prep.Qv[c],
                                ce[:m], tt[:m])
                    L[k][j] += float(ce[:m].sum())
        ra = {"seconds": time.perf_counter() - t0, "L_X": LX, "configs": {}}
        for k in keys:
            s = [(LX - x) / LX for x in L[k]]
            ra["configs"][k] = {"family": cmap[k]["family"], "L": L[k], "s": s,
                                "score_fold5": s[0] - max(0.0, *s[1:])}
        ra["peak_rss_gb"] = meter.gb()
        res["A"] = ra
        atomic_write_json(res, resf)
        log(f"scaling A full fold 5: {ra['seconds']:.0f}s")
    elif res["A_measure"]["decision"] != "RUN":
        res["A"] = {"status": "NOT_RUN_COST", "estimate_s": res["A_measure"]["estimate_s_3_configs"]}
        atomic_write_json(res, resf)
    # sampled fold-5 values of the same cases (main sample, from the bank) for the direction of the change
    res["peak_rss_gb"] = meter.gb()
    meter.stop()
    atomic_write_json(res, resf)
    return res


def gpu_probe(Av: np.ndarray, Btr: np.ndarray, k: int) -> dict:
    """CuPy GEMM distance + per-row selection (argpartition) on 2 048 validation rows x the full train, float32 and
    float64, with host->device transfer of the train coordinates and synchronisation (measurement only)."""
    try:
        import cupy as cp
    except Exception as e:                                      # no GPU stack: recorded, not fatal
        return {"status": "UNAVAILABLE", "reason": str(e)}
    out = {"status": "OK", "device": cp.cuda.runtime.getDeviceProperties(0)["name"].decode()}
    for dt in (np.float32, np.float64):
        try:
            t0 = time.perf_counter()
            B = cp.asarray(Btr.astype(dt))
            bn = (B * B).sum(axis=1)
            cp.cuda.Stream.null.synchronize()
            t_tr = time.perf_counter() - t0
            rows = 256 if dt == np.float64 else 512
            t0 = time.perf_counter()
            for s0 in range(0, Av.shape[0], rows):
                A = cp.asarray(Av[s0:s0 + rows].astype(dt))
                D = (A * A).sum(axis=1)[:, None] + bn[None, :] - 2.0 * (A @ B.T)
                idx = cp.argpartition(D, k - 1, axis=1)[:, :k]
                _ = cp.asnumpy(idx)
            cp.cuda.Stream.null.synchronize()
            t_q = time.perf_counter() - t0
            out[np.dtype(dt).name] = {"train_transfer_s": t_tr, "rows": int(Av.shape[0]), "seconds": t_q,
                                      "per_row_s": t_q / Av.shape[0]}
            del B, bn
            cp.get_default_memory_pool().free_all_blocks()
        except Exception as e:
            out[np.dtype(dt).name] = {"status": "FAILED", "reason": str(e)[:300]}
    return out
