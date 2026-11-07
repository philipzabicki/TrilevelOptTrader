"""Exact reference paths of the former BOUNDS_ONLY Oracles (f64_h0, f97.4_h0) by the family solver, resumable.

docs/oracle_action_targets_contract.md §6. The family stage marked these points BOUNDS_ONLY only because of
its compute budget (configs/oracle_family.json budget.max_layers_per_point = 20000 < K). The exact layered DP
of oracle_budget (solve_family / _solve_bounded) has no other limit; this module runs the same kernels
(_layer0, _run_stack, _walk: identical arithmetic, identical tie rules as every stored family reference) with

  * the layer checkpoints (every C layers) written to disk, so a stopped run resumes from the last one;
  * the reconstruction state (walk position + rows) written after every segment;
  * a progress line with the layer, rate and RSS.

Layer k + 1 depends only on layer k (the wave buffers are reset per layer), so a resumed run gives the same
result as an uninterrupted one (tests/test_oracle_targets_fill.py). The family artefacts are not changed."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from . import oracle_budget as ob


def _rss_gb() -> float:
    import psutil
    return psutil.Process().memory_info().rss / 1e9


def _save(path: Path, arr: np.ndarray) -> None:
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, arr)
    tmp.replace(path)


def solve_resumable(g, K: int, h_min: int, ckdir: Path, threads: int = 1, log=print,
                    progress_every_s: float = 60.0) -> ob.FamilySolution:
    """oracle_budget.solve_family(g, K, h_min) from the period start (flat, equity0) with disk checkpoints in
    ckdir (created; reused when its meta matches)."""
    from hlhist.io import atomic_write_json
    h = ob.eff_hold(h_min)
    st = ob.Start(t0=1, cash=g.equity0)
    t_all = time.perf_counter()
    obj_u, tr_u, ie_u, st_u = ob._solve_unlimited(g, h, st)
    if np.isfinite(obj_u) and len(tr_u) <= K:
        det = ob._detail_from_path(g, st, tr_u, ie_u)
        return ob.FamilySolution(K, h_min, obj_u, tr_u, len(tr_u), "EXACT",
                                 dict(st_u, stop="unlimited_fits_budget"), det, ie_u)
    stop_value = obj_u
    ckdir = Path(ckdir)
    ckdir.mkdir(parents=True, exist_ok=True)
    n2, L = g.n + 2, g.L
    P = max(1, min(threads, K))
    per_layer = n2 * (8 + 16 + 1 + 8)
    C = max(1, math.isqrt(max(K, 1)) + 1)
    meta = {"K": int(K), "h": int(h), "n": int(g.n), "L": int(L), "C": int(C), "equity0": float(g.equity0)}
    fm = ckdir / "meta.json"
    if fm.exists() and json.loads(fm.read_text())["meta"] != meta:
        raise RuntimeError(f"checkpoint dir {ckdir} belongs to another problem")
    state = json.loads(fm.read_text()) if fm.exists() else {"meta": meta, "forward_done": False, "k": 0,
                                                             "kf": None, "stop": None, "fwd_seconds": 0.0,
                                                             "queries": 0, "lines": 0}

    def ck_path(k):
        return ckdir / f"layer_{k:06d}.npy"

    bufs = ob._Bufs(g, P)
    if not ck_path(0).exists():
        bf0, cv0 = ob._layer0(g, h, st)
        _save(ck_path(0), np.vstack([bf0[None, :], cv0]))
        atomic_write_json(state, fm)

    def ck_get(k):
        a = np.load(ck_path(k))
        return a[0].copy(), a[1:].copy()

    # ---- forward pass (resumes at the last checkpoint layer)
    if not state["forward_done"]:
        k = state["k"]
        BF, CV = np.full((P + 1, n2), ob.NEG_INF), np.full((P + 1, 2, n2), ob.NEG_INF)
        BF[0], CV[0] = ck_get(k)
        if k:
            log(f"    forward resumed at layer {k}/{K}")
        stop = "budget"
        kf = k
        t0 = time.perf_counter()
        t_last = t0
        k_start = k
        next_log = t0 + progress_every_s
        while k < K:
            pe = min(P, K - k)
            imp = ob._run_stack(g, h, st.t0, bufs, BF[:pe + 1], CV[:pe + 1], pe)
            last = 0
            for i in range(pe):
                kk = k + i + 1
                if not imp[i]:
                    stop = "saturated"
                    break
                last = i + 1
                if kk % C == 0:
                    _save(ck_path(kk), np.vstack([BF[i + 1][None, :], CV[i + 1]]))
                    state.update(k=kk, fwd_seconds=state["fwd_seconds"] + time.perf_counter() - t_last,
                                 queries=state["queries"] + bufs.queries, lines=state["lines"] + bufs.lines)
                    bufs.queries = bufs.lines = 0
                    t_last = time.perf_counter()
                    atomic_write_json(state, fm)
                if stop_value is not None and BF[i + 1, L + 1] >= stop_value:
                    stop = "unlimited_optimum_reached"
                    break
            kf = k + last
            BF[0], CV[0] = BF[last].copy(), CV[last].copy()
            if stop != "budget":
                break
            k += pe
            if time.perf_counter() >= next_log:
                next_log = time.perf_counter() + progress_every_s
                rate = (k - k_start) / max(time.perf_counter() - t0, 1e-9)
                log(f"    forward layer {k}/{K} ({k / K:.1%}), {rate:.2f} layers/s, ETA "
                    f"{(K - k) / max(rate, 1e-9) / 60:.0f} min, RSS {_rss_gb():.1f} GB")
        # the final frontier (layer kf) is stored as its own file for the reconstruction check
        _save(ckdir / "final_layer.npy", np.vstack([BF[0][None, :], CV[0]]))
        state.update(forward_done=True, kf=int(kf), stop=stop,
                     fwd_seconds=state["fwd_seconds"] + time.perf_counter() - t_last,
                     queries=state["queries"] + bufs.queries, lines=state["lines"] + bufs.lines,
                     walk={"k": int(kf), "t": int(L + 1), "kind": 0, "sd": 0, "nout": 0})
        bufs.queries = bufs.lines = 0
        atomic_write_json(state, fm)
        del BF, CV
        log(f"    forward done: layers {kf}, stop {stop}, {state['fwd_seconds']:.0f}s")
    kf = state["kf"]
    fin = np.load(ckdir / "final_layer.npy")
    lo_bf = fin[0].copy()
    obj = float(lo_bf[L + 1])
    if not np.isfinite(obj):
        return ob.FamilySolution(K, h_min, obj, ob._trades([]), 0, "INFEASIBLE", dict(state))
    # ---- reconstruction, one segment of C layers at a time (top down), resumable per segment
    fr = ckdir / "walk_rows.npy"
    rows = np.zeros((kf + 2, 6))
    w = state["walk"]
    if fr.exists() and w["nout"]:
        a = np.load(fr)
        rows[:len(a)] = a
    k, t, kind, sd, nout = w["k"], w["t"], w["kind"], w["sd"], w["nout"]
    t_rec = time.perf_counter()
    nseg = -(-kf // C)
    while k > 0:
        a = C * ((k - 1) // C)
        b = min(a + C, kf)
        m = b - a
        SBF, SCV = np.full((m + 1, n2), ob.NEG_INF), np.full((m + 1, 2, n2), ob.NEG_INF)
        SRBF, SRCV = np.zeros((m + 1, n2), np.int8), np.full((m + 1, 2, n2), -1, np.int32)
        SBF[0], SCV[0] = ck_get(a)
        j = 0
        while j < m:
            pe = min(P, m - j)
            ob._run_stack(g, h, st.t0, bufs, SBF[j:j + pe + 1], SCV[j:j + pe + 1], pe, SRBF[j:j + pe + 1],
                          SRCV[j:j + pe + 1])
            j += pe
        if b == kf and not np.array_equal(SBF[m, :L + 2], lo_bf[:L + 2]):
            raise RuntimeError("segment recomputation differs from the forward pass")
        if b % C == 0 and b < kf and ck_path(b).exists():
            ref_b, _ = ck_get(b)
            if not np.array_equal(SBF[m, :L + 2], ref_b[:L + 2]):
                raise RuntimeError(f"segment recomputation differs from checkpoint {b}")
        k, t, kind, sd, nout = ob._walk(k, t, kind, sd, a, SBF, SCV, SRBF, SRCV, rows, nout)
        del SBF, SCV, SRBF, SRCV
        _save(fr, rows[:nout])
        state["walk"] = {"k": int(k), "t": int(t), "kind": int(kind), "sd": int(sd), "nout": int(nout)}
        atomic_write_json(state, fm)
        done = nseg - (-(-k // C))
        el = time.perf_counter() - t_rec
        log(f"    reconstruction segment {done}/{nseg} (layer {k}), {el:.0f}s, RSS {_rss_gb():.1f} GB")
    rows = rows[:nout][::-1]
    tr = ob._trades([(int(j), int(e), 1 if int(s) == 0 else -1, int(e) == L + 1) for j, e, s, *_ in rows])
    detail = {"qty": np.array([ob.qty(g, cb, int(s), int(j)) for j, e, s, cb, ca, src in rows]),
              "cash_before": rows[:, 3].copy(), "cash_after": rows[:, 4].copy()}
    stats = {"layers": kf, "segment": C, "threads": P, "stop": state["stop"],
             "forward_seconds": state["fwd_seconds"], "queries": state["queries"], "lines_created": state["lines"],
             "checkpoints": len(list(ckdir.glob("layer_*.npy"))), "segment_mb": (C + 1) * per_layer / 1e6,
             "reconstruct_seconds_this_run": time.perf_counter() - t_rec, "unlimited_trades": len(tr_u),
             "unlimited_objective": obj_u, "seconds_this_run": time.perf_counter() - t_all}
    return ob.FamilySolution(K, h_min, obj, tr, len(tr), "EXACT", stats, detail, None)


def clear(ckdir: Path) -> None:
    """Remove the checkpoints after the reference is written."""
    import shutil
    shutil.rmtree(ckdir, ignore_errors=True)
