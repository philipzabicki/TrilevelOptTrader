"""Short technical measurement of the market-only Student training path (student_expanding_v1,
docs/student_expanding_performance_contract.md §8). NOT a model comparison: development rows only, weights of the
measurement are discarded, labels = the existing v2 calibration reference of the label source used as a WORKLOAD
(not a validation; the fold references are generated only after the fold rule is approved).

Written to <run root>/profile/<id>/profile.json:
  stages         grid / features / labels / preprocessing fit + apply / host -> device / permutation
  equivalence    identical snapshot, batches and dropout RNG: sync_foreach (historical v1 step) vs sync_fused vs
                 device_fused after N steps (parameters, loss), first-step loss / gradients
  steps          per spec x step mode: ms per optimizer step (warm-up excluded; R repeats of S steps, median and
                 spread; CUDA synchronised at the measurement boundaries only), cold first steps, peak VRAM
  validation     per spec: full prediction of a 30-day block (43 200 decision rows) + J, and a full-development
                 prediction for one model (cost of the training-range J)
  checkpoint     per spec: last.pt write (model + optimizer + record)
  epoch          one representative model: a full pass over every support row + 30-day validation + checkpoint,
                 historical step vs new step (the whole flow, not a micro-benchmark)
  profiler       torch.profiler (CPU + CUDA) of a short warm fragment per step mode: host<->device copies and
                 synchronisations per step, top CUDA kernels, profiler overhead"""
from __future__ import annotations

import math
import platform
import statistics as stt
import tempfile
import time
from pathlib import Path

import numpy as np

from hlhist.io import atomic_write_json

from .. import common as C
from .. import v2common as V

WARM_STEPS = 20
MEAS_STEPS = 150
REPEATS = 3
EQ_STEPS = 30
VAL_ROWS = 43_200
REP_MODEL = ("TCN", 64, "L")


def _sync():
    import torch
    torch.cuda.synchronize()


def _env() -> dict:
    import numba
    import polars as pl
    import psutil
    import torch
    vm = psutil.virtual_memory()
    return {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(), "gpu": torch.cuda.get_device_name(0),
            "gpu_mem_gb": torch.cuda.get_device_properties(0).total_memory / 1e9, "numpy": np.__version__,
            "polars": pl.__version__, "numba": numba.__version__, "cpu": platform.processor(),
            "logical_cpus": psutil.cpu_count(), "ram_gb": vm.total / 1e9, "ram_available_gb_at_start": vm.available / 1e9,
            "torch_threads": torch.get_num_threads(), "git_head": _git_head()}


def _git_head():
    import subprocess
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=C.ROOT).stdout.strip()
    except OSError:
        return None


def _model(sp, n_feat, seed=37):
    from .train import build
    return build({k: sp[k] for k in ("family", "L", "width")} | {"id": sp["id"], "size": sp["size"]}, n_feat, seed)


def _stepper(model, d, sp, tcfg, mode):
    from .es import Stepper
    spe = math.ceil(d.n / tcfg["batch"])
    total = 12 * spe
    return Stepper(model, d, sp["L"], tcfg, mode, total, math.ceil(0.05 * total), tcfg["batch"])


def _steps(st, perm_t, step0, n):
    B = st.B
    for b in range(n):
        st.step(perm_t[(step0 + b) * B:(step0 + b + 1) * B], step0 + b)
        if st.n_acc == 50:
            st.flush()
    st.flush()


def bench_steps(d, sp, tcfg, mode, perm_t) -> dict:
    import torch
    model = _model(sp, d.n_feat)
    model.train(True)
    st = _stepper(model, d, sp, tcfg, mode)
    torch.cuda.reset_peak_memory_stats()
    _sync()
    t0 = time.perf_counter()
    _steps(st, perm_t, 0, WARM_STEPS)
    _sync()
    cold = (time.perf_counter() - t0) / WARM_STEPS
    reps, k = [], WARM_STEPS
    for _ in range(REPEATS):
        _sync()
        t0 = time.perf_counter()
        _steps(st, perm_t, k, MEAS_STEPS)
        _sync()
        reps.append((time.perf_counter() - t0) / MEAS_STEPS)
        k += MEAS_STEPS
    out = {"ms_per_step_median": 1e3 * stt.median(reps), "ms_per_step_reps": [1e3 * r for r in reps],
           "ms_per_step_cold_first": 1e3 * cold, "peak_vram_gb": torch.cuda.max_memory_allocated() / 1e9,
           "microbatch": st.mb}
    del st, model
    torch.cuda.empty_cache()
    return out


def equivalence(d, sp, tcfg, perm_t) -> dict:
    """Same initial weights, batches and dropout RNG; parameters / loss after EQ_STEPS steps per mode."""
    import torch
    from .train import _amp, loss_rows
    base = _model(sp, d.n_feat)
    snap = {k: v.detach().clone() for k, v in base.state_dict().items()}
    res, params = {}, {}
    for mode in ("sync_foreach", "sync_fused", "device_fused"):
        m = _model(sp, d.n_feat)
        m.load_state_dict(snap)
        m.train(True)
        torch.manual_seed(1234)
        torch.cuda.manual_seed(1234)
        idx = perm_t[:tcfg["batch"]]
        with _amp(d.dev, tcfg):
            o = m(d.windows(d.rows[idx], sp["L"]))
        l0 = loss_rows(o, d.y[idx]).mean()
        l0.backward()
        g0 = torch.cat([p.grad.flatten() for p in m.parameters()]).float().cpu()
        m.zero_grad(set_to_none=True)
        m.load_state_dict(snap)
        torch.manual_seed(1234)
        torch.cuda.manual_seed(1234)
        st = _stepper(m, d, sp, tcfg, mode)
        curve = []
        for b in range(EQ_STEPS):
            st.step(perm_t[b * tcfg["batch"]:(b + 1) * tcfg["batch"]], b)
        curve.append(st.flush())
        params[mode] = torch.cat([p.detach().flatten() for p in m.parameters()]).float().cpu()
        res[mode] = {"first_loss": float(l0), "first_grad": g0, "loss_mean": curve[0]["loss"],
                     "skipped": curve[0]["skipped"]}
        del st, m
    out = {"spec": sp["id"], "steps": EQ_STEPS}
    ref = params["sync_foreach"]
    for mode in ("sync_fused", "device_fused"):
        dp = (params[mode] - ref).abs()
        out[f"{mode}_vs_sync_foreach"] = {
            "params_max_abs": float(dp.max()), "params_max_rel": float((dp / ref.abs().clamp_min(1e-12)).max()),
            "params_rel_l2": float(dp.norm() / ref.norm()),
            "first_loss_equal": res[mode]["first_loss"] == res["sync_foreach"]["first_loss"],
            "first_grad_bitwise_equal": bool(torch.equal(res[mode]["first_grad"], res["sync_foreach"]["first_grad"])),
            "loss_mean_diff": res[mode]["loss_mean"] - res["sync_foreach"]["loss_mean"]}
    out["device_fused_vs_sync_fused_params_bitwise_equal"] = bool(torch.equal(params["device_fused"],
                                                                              params["sync_fused"]))
    out["skipped"] = {k: v["skipped"] for k, v in res.items()}
    return out


def validation_cost(d, sp, side_cal, grid, rows_val) -> dict:
    """Full prediction of VAL_ROWS decision rows + J (workload: the calibration reference side on those rows)."""
    from . import evaluate as EV
    from .predict import predict_scores, target_sides
    model = _model(sp, d.n_feat)
    model.eval()
    t_pred = []
    for _ in range(REPEATS):
        _sync()
        t0 = time.perf_counter()
        sc = predict_scores(model, d.X, rows_val)
        t_pred.append(time.perf_counter() - t0)
    sides = target_sides(sc)
    a, b = int(rows_val[0]), int(rows_val[-1]) + 2
    t0 = time.perf_counter()
    pos = EV.raw_positions(EV.full_targets(b - a, rows_val - a, sides), grid.g.exe[a:b], 0, b - a - 1)
    EV.compare(side_cal[a:b], pos, grid.minutes[a:b], 0, b - a - 1)
    t_j = time.perf_counter() - t0
    del model
    return {"rows": int(len(rows_val)), "predict_s_median": stt.median(t_pred), "predict_s_reps": t_pred,
            "J_s": t_j}


def checkpoint_cost(d, sp, tcfg) -> dict:
    import torch
    from .train import _atomic_save
    model = _model(sp, d.n_feat)
    st = _stepper(model, d, sp, tcfg, "device_fused")
    perm_t = torch.arange(tcfg["batch"], device=d.dev)
    st.step(perm_t, 0)
    st.flush()
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "last.pt"
        ts = []
        for _ in range(REPEATS):
            t0 = time.perf_counter()
            _atomic_save({"model": model.state_dict(), "opt": st.opt.state_dict(), "rec": {"curve": [{}] * 600},
                          "rng_cpu": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state()}, p)
            ts.append(time.perf_counter() - t0)
        size = p.stat().st_size
    del st, model
    return {"seconds_median": stt.median(ts), "bytes": int(size)}


def full_epoch(d, sp, tcfg, mode, side_cal, grid, rows_val) -> dict:
    """A full pass over all support rows + 30-day validation + checkpoint (the whole epoch flow)."""
    import torch
    from .es import run_pass
    from .train import _atomic_save
    model = _model(sp, d.n_feat)
    model.train(True)
    st = _stepper(model, d, sp, tcfg, mode)
    _sync()
    t0 = time.perf_counter()
    perm_t = torch.as_tensor(np.random.default_rng([37, 1]).permutation(d.n), device=d.dev)
    t_perm = time.perf_counter() - t0
    curve = []
    ps = run_pass(st, perm_t, 0, 1, curve)
    _sync()
    t1 = time.perf_counter()
    vc = validation_cost_model(model, d, side_cal, grid, rows_val)
    t2 = time.perf_counter()
    with tempfile.TemporaryDirectory() as td:
        _atomic_save({"model": model.state_dict(), "opt": st.opt.state_dict(), "rec": {"curve": curve},
                      "rng_cpu": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state()}, Path(td) / "last.pt")
    t3 = time.perf_counter()
    out = {"mode": mode, "spec": sp["id"], "rows": d.n, "steps": ps["steps"], "skipped": ps["skipped"],
           "loss_mean": ps["loss_mean"], "permutation_s": t_perm, "train_s": t1 - t0, "validation_s": t2 - t1,
           "checkpoint_s": t3 - t2, "total_s": t3 - t0, "samples_per_s": d.n / (t1 - t0)}
    del st, model
    torch.cuda.empty_cache()
    return out


def validation_cost_model(model, d, side_cal, grid, rows_val):
    from . import evaluate as EV
    from .es import run_validation
    from .predict import predict_scores, target_sides
    a, b = int(rows_val[0]), int(rows_val[-1]) + 2

    def val(m):
        sc = predict_scores(m, d.X, rows_val)
        pos = EV.raw_positions(EV.full_targets(b - a, rows_val - a, target_sides(sc)), grid.g.exe[a:b], 0, b - a - 1)
        return {"J": EV.compare(side_cal[a:b], pos, grid.minutes[a:b], 0, b - a - 1)["J"]}
    return run_validation(model, val, True)


def profiler_trace(d, sp, tcfg, mode, perm_t, out: Path) -> dict:
    import torch
    from torch.profiler import ProfilerActivity, profile, record_function
    model = _model(sp, d.n_feat)
    model.train(True)
    st = _stepper(model, d, sp, tcfg, mode)
    _steps(st, perm_t, 0, WARM_STEPS)
    n = 40
    _sync()
    t0 = time.perf_counter()
    _steps(st, perm_t, WARM_STEPS, n)
    _sync()
    plain = time.perf_counter() - t0
    acts = [ProfilerActivity.CPU, ProfilerActivity.CUDA]
    _sync()
    t0 = time.perf_counter()
    with profile(activities=acts, record_shapes=False) as prof:
        B = st.B
        for b in range(n):
            k = WARM_STEPS + n + b
            with record_function("train_step"):
                st.step(perm_t[k * B:(k + 1) * B], k)
            if st.n_acc == 50:
                with record_function("diag_flush"):
                    st.flush()
        with record_function("diag_flush"):
            st.flush()
        _sync()
    traced = time.perf_counter() - t0
    ev = prof.key_averages()
    cnt = {}
    for e in ev:
        k = e.key
        if any(s in k for s in ("cudaStreamSynchronize", "cudaDeviceSynchronize", "Memcpy DtoH", "aten::_local_scalar_dense",
                                "aten::item", "cudaMemcpyAsync", "aten::copy_", "Memcpy HtoD", "cudaLaunchKernel")):
            cnt[k] = {"count": int(e.count), "cpu_ms": e.cpu_time_total / 1e3,
                      "device_ms": getattr(e, "device_time_total", getattr(e, "cuda_time_total", 0.0)) / 1e3}
    top = sorted(ev, key=lambda e: getattr(e, "device_time_total", getattr(e, "cuda_time_total", 0.0)), reverse=True)[:12]
    tf = out / f"trace_{sp['id']}_{mode}.json"
    try:
        prof.export_chrome_trace(str(tf))
    except Exception:                                  # noqa: BLE001 (trace export is optional)
        tf = None
    del st, model
    torch.cuda.empty_cache()
    return {"mode": mode, "spec": sp["id"], "steps": n, "plain_ms_per_step": 1e3 * plain / n,
            "traced_ms_per_step": 1e3 * traced / n, "profiler_overhead": traced / plain - 1,
            "per_step": {k: dict(v, per_step=v["count"] / n) for k, v in cnt.items()},
            "top_device_ops": [{"op": e.key, "device_ms": getattr(e, "device_time_total", 0.0) / 1e3,
                                "cpu_ms": e.cpu_time_total / 1e3, "count": int(e.count)} for e in top],
            "trace": str(tf.relative_to(C.ROOT)).replace("\\", "/") if tf else None}


def run(cfg: dict, pid: str | None = None) -> dict:
    import psutil
    import torch
    from . import labels as LB
    from . import prep as PP
    from .expanding import DevFeatures, DevGrid, run_dir, specs, workload_side
    from .train import TrainData
    pid = pid or time.strftime("%Y%m%dT%H%M%S")
    out = run_dir(cfg, "profile") / pid
    out.mkdir(parents=True, exist_ok=True)
    tcfg = dict(cfg["training"])
    R = {"id": pid, "t": V.now(), "environment": _env(), "what": __doc__, "constants": {
        "warm_steps": WARM_STEPS, "measured_steps": MEAS_STEPS, "repeats": REPEATS, "equivalence_steps": EQ_STEPS,
        "validation_rows": VAL_ROWS, "batch": tcfg["batch"], "amp": tcfg["amp"]},
        "other_processes": _foreign()}
    S = {}
    t0 = time.perf_counter()
    grid = DevGrid(cfg)
    S["grid_load_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    feat = DevFeatures(cfg, grid)
    S["features_load_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    side = workload_side(cfg, grid)
    rows = LB.support_rows(grid.g.n, grid.g.L, grid.warm)
    y = LB.position_labels(side, rows)
    S["labels_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    pp = PP.fit(feat.X, rows)
    S["preprocessing_fit_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    Xn = PP.apply(feat.X, pp)
    S["preprocessing_apply_s"] = time.perf_counter() - t0
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    d = TrainData(Xn, rows, y, "cuda")
    torch.cuda.synchronize()
    S["host_to_device_s"] = time.perf_counter() - t0
    S["matrix_bytes_device"] = int(d.X.numel() * 4)
    t0 = time.perf_counter()
    perm_t = torch.as_tensor(np.random.default_rng([37, 1]).permutation(d.n), device="cuda")
    torch.cuda.synchronize()
    S["permutation_s"] = time.perf_counter() - t0
    S["support_rows"], S["n_feat"] = int(d.n), int(d.n_feat)
    R["stages"] = S
    V.log(f"profile stages: {S}")
    sp = specs(cfg, d.n_feat)
    R["specs"] = sp
    R["window_tensor_bytes_if_materialised"] = {
        f"W{W}": int(d.n) * W * d.n_feat * 4 for W in (1, 16, 32, 64)}
    rows_val = np.arange(grid.g.L - VAL_ROWS, grid.g.L, dtype=np.int64)
    rep = next(s for s in sp if (s["family"], s["L"], s["size"]) == REP_MODEL)
    R["equivalence"] = [equivalence(d, s, tcfg, perm_t) for s in sp
                        if (s["family"], s["L"], s["size"]) in (REP_MODEL, ("GRU", 16, "S"), ("TRANSFORMER", 32, "S"))]
    V.log(f"equivalence: {[(e['spec'], e['device_fused_vs_sync_fused_params_bitwise_equal']) for e in R['equivalence']]}")
    atomic_write_json(R, out / "profile.json")
    R["steps"] = {}
    for s in sp:
        R["steps"][s["id"]] = {}
        for mode in ("sync_foreach", "sync_fused", "device_fused"):
            R["steps"][s["id"]][mode] = bench_steps(d, s, tcfg, mode, perm_t)
        b = R["steps"][s["id"]]
        V.log(f"steps {s['id']}: " + " ".join(f"{m} {b[m]['ms_per_step_median']:.2f}ms" for m in b))
        atomic_write_json(R, out / "profile.json")
    R["validation"] = {s["id"]: validation_cost(d, s, side, grid, rows_val) for s in sp}
    R["validation_full_development_rep"] = validation_cost(d, rep, side, grid, rows)
    R["checkpoint"] = {s["id"]: checkpoint_cost(d, s, tcfg) for s in sp}
    atomic_write_json(R, out / "profile.json")
    R["cudnn_benchmark"] = {}
    for key in (REP_MODEL, ("GRU", 64, "L")):
        s = next(x for x in sp if (x["family"], x["L"], x["size"]) == key)
        torch.backends.cudnn.benchmark = True
        R["cudnn_benchmark"][s["id"]] = bench_steps(d, s, tcfg, "device_fused", perm_t)
        torch.backends.cudnn.benchmark = False
    R["profiler"] = [profiler_trace(d, rep, tcfg, m, perm_t, out) for m in ("sync_foreach", "device_fused")]
    atomic_write_json(R, out / "profile.json")
    R["epoch"] = [full_epoch(d, rep, tcfg, m, side, grid, rows_val) for m in ("sync_foreach", "device_fused")]
    V.log(f"epoch: {[(e['mode'], round(e['total_s'], 1)) for e in R['epoch']]}")
    R["peak_rss_gb"] = psutil.Process().memory_info().peak_wset / 1e9 if hasattr(psutil.Process().memory_info(), "peak_wset") else None
    R["t_end"] = V.now()
    atomic_write_json(R, out / "profile.json")
    return R


def _foreign() -> list[dict]:
    import psutil
    out = []
    for p in psutil.process_iter(["pid", "name", "cpu_percent", "memory_info"]):
        try:
            if p.info["name"] and p.info["name"].lower().startswith(("python", "lightgbm")) and p.pid != psutil.Process().pid:
                out.append({"pid": p.pid, "name": p.info["name"], "rss_gb": p.info["memory_info"].rss / 1e9})
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return out
