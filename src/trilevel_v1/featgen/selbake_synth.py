"""Test 1 of the feature selector bake-off: synthetic controls with an answer known by construction
(docs/feature_selector_bakeoff_plan.md §4; cases taken from the removed featgen/mcmp_synth.py, commit 3442b5e^).

Layout like the meta-study inner calendar: edges 0, 4u, 5u, 6u, 7u (u = unit_rows): three expanding folds whose
validation blocks are the last three units; sampled 24 576 train / 4 096 validation rows per fold in sequences of
128 minutes (featgen.mcmp.make_folds, as in production). X = 25 columns (x1..x5, correlated copies, independent).

For every capacity of the config and every case: the v5 score of the case's Z on that capacity's Stage, its noise
gate (null scores of day-permuted copies) and the per-case pool+shadow decision. Results: one JSON line per
(regime, seed, target, capacity, case); summary written by summarize()."""
from __future__ import annotations

import copy
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import mcmp, metric5, select5, selbake

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "configs" / "feature_selector_bakeoff_v1.json"

# (case, target, expected class): null = no new information about q; pos = new information; weak = graded signal
CASES = [
    ("noise", "base", "null"), ("copy", "base", "null"), ("rescale", "base", "null"), ("func_x", "base", "null"),
    ("redundant_joint", "base", "null"), ("signal", "base", "pos"), ("weak_0.25", "base", "weak"),
    ("weak_0.5", "base", "weak"), ("weak_1", "base", "weak"), ("weak_2", "base", "weak"), ("weak_4", "base", "weak"),
    ("width_copies", "base", "pos"), ("width_noise", "base", "pos"), ("nan_random", "base", "pos"),
    ("nan_pattern", "base", "pos"), ("xor", "xor", "pos"), ("pair", "pair", "pos"), ("pair_single", "pair", "null"),
    ("t_const", "tconst", "pos"), ("t_off", "toff", "late_null"), ("t_flip", "tflip", "late_null"),
]


def _proc(rng, n, k, regime):
    e = rng.standard_normal((n, k))
    if regime == "iid":
        return e
    phi, c = 0.98, np.sqrt(1 - 0.98 ** 2)
    out = np.empty_like(e)
    out[0] = e[0]
    for t in range(1, n):
        out[t] = phi * out[t - 1] + c * e[t]
    return out


def softmax3(u):
    z = np.stack([np.zeros_like(u), u, -u], 1)
    z -= z.max(axis=1, keepdims=True)
    q = np.exp(z)
    return q / q.sum(axis=1, keepdims=True)


def latent(seed: int, regime: str, n: int, width: int) -> dict:
    rng = selbake.rng_of({"rule": "selbake-synth-1.0", "seed": seed, "regime": regime, "n": n})
    L = _proc(rng, n, 19 + width, regime)
    lat = {f"x{i + 1}": L[:, i] for i in range(5)}
    lat.update(S=L[:, 5], S2=L[:, 6], s1=L[:, 7], s2=L[:, 8], enan=L[:, 9], ew=L[:, 10])
    lat["e"] = L[:, 11:19]
    lat["extra"] = L[:, 19:]
    return lat


def x_matrix(lat, width, target):
    base = [lat[f"x{i + 1}"] for i in range(5)]
    if target == "xor":
        base[0] = np.sign(lat["x1"])
    cols = list(base)
    extra = width - 5
    for j in range(extra):
        cols.append(lat[f"x{(j % 5) + 1}"] + 0.5 * lat["extra"][:, j] if j < extra // 2 else lat["extra"][:, j])
    return np.column_stack(cols), [f"x{i}" for i in range(width)]


def target_q(lat, target, late_start):
    n = lat["x1"].size
    late = np.arange(n) >= late_start
    if target == "base":
        return softmax3(lat["x1"] + 0.8 * (lat["x2"] ** 2 - 1) + 0.7 * lat["S"])
    if target in ("xor", "pair"):
        a = np.sign(lat["x1"]) if target == "xor" else np.sign(lat["s2"])
        agree = a * np.sign(lat["s1"]) > 0
        return np.where(agree[:, None], np.array([0.1, 0.8, 0.1]), np.array([0.1, 0.1, 0.8]))
    if target == "tconst":
        return softmax3(lat["x1"] + 1.2 * lat["S2"])
    if target == "toff":
        return softmax3(lat["x1"] + np.where(late, 0.0, 1.2) * lat["S2"])
    if target == "tflip":
        return softmax3(lat["x1"] + np.where(late, -1.2, 1.2) * lat["S2"])
    raise KeyError(target)


def z_matrix(case, lat):
    S, e = lat["S"], lat["e"]
    if case == "noise":
        return e[:, :2]
    if case == "copy":
        return np.column_stack([lat["x1"], lat["x2"]])
    if case == "rescale":
        return (3 * lat["x1"] + 1)[:, None]
    if case == "func_x":
        return (lat["x2"] ** 2)[:, None]
    if case == "redundant_joint":
        return (lat["x1"] + 0.8 * (lat["x2"] ** 2 - 1))[:, None]
    if case == "signal":
        return S[:, None]
    if case.startswith("weak_"):
        return (S + float(case.split("_")[1]) * lat["ew"])[:, None]
    if case == "width_copies":
        return np.tile(S[:, None], (1, 8))
    if case == "width_noise":
        return np.column_stack([S, e[:, :7]])
    if case == "nan_random":
        z = S.copy()
        z[np.abs(lat["enan"]) < 0.2533] = np.nan
        return z[:, None]
    if case == "nan_pattern":
        return np.where(S < 0.5, S, np.nan)[:, None]
    if case in ("xor", "pair_single"):
        return np.sign(lat["s1"])[:, None]
    if case == "pair":
        return np.column_stack([np.sign(lat["s1"]), np.sign(lat["s2"])])
    if case in ("t_const", "t_off", "t_flip"):
        return lat["S2"][:, None]
    raise KeyError(case)


def load_config(path: Path = CONFIG) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def run(out: Path, workers: int = 4, only_caps: list[str] | None = None, pool_shadow: bool = True,
        log=print) -> dict:
    cfg = load_config()
    sc = cfg["test1_synthetic"]
    gate = cfg["noise_gate"]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    resf = out / "results.jsonl"
    done = set()
    if resf.exists():
        for line in resf.read_text().splitlines():
            r = json.loads(line)
            done.add((r["regime"], r["seed"], r["case"], r["capacity"]))
    u = int(sc["unit_rows"])
    edges = np.cumsum([0] + [int(b) * u for b in sc["blocks_units"]]).astype(np.int64)
    n = int(edges[-1])
    late_start = int(edges[2])                    # dependence of t_off / t_flip changes after the first validation
    base5 = select5.load_config()
    base5["cv"] = dict(base5["cv"], warmup_minutes=0, blocks=len(edges) - 1, folds=len(edges) - 2)
    caps = {k: v for k, v in sc["capacities"].items() if only_caps is None or k in only_caps}
    smp = sc["sample"]
    ps = sc["pool_shadow"]
    by_target: dict = {}
    for c, t, x in CASES:
        by_target.setdefault(t, []).append((c, x))
    pool = ThreadPoolExecutor(max_workers=int(workers))
    t_all = time.perf_counter()
    try:
        for regime in sc["regimes"]:
            for seed in sc["seeds"]:
                lat = latent(int(seed), regime, n, int(sc["x_width"]))
                for target, cases in by_target.items():
                    X, names = x_matrix(lat, int(sc["x_width"]), target)
                    q = target_q(lat, target, late_start)
                    mask = np.ones(n, bool)
                    ctx = f"synthetic:{regime}:{seed}:{target}"
                    folds = mcmp.make_folds(mask, edges, int(smp["train"]), int(smp["val"]), int(smp["seed"]), ctx,
                                            sequence_minutes=int(smp["sequence_minutes"]))
                    sh = mcmp.shift_plan(folds, "synthetic", ctx)
                    for cap, cc in caps.items():
                        todo = [(c, x) for c, x in cases if (regime, seed, c, cap) not in done]
                        if not todo:
                            continue
                        v5c = selbake.v5_cfg(base5, cc["reference"], cc["correction"])
                        t0 = time.perf_counter()
                        st = mcmp.v5_stage(ctx, q, mask, folds, sh, X, names, v5c, log=lambda *a: None)
                        prep = time.perf_counter() - t0
                        lines = []
                        for c, x in todo:
                            Z = z_matrix(c, lat)
                            t1 = time.perf_counter()
                            r = st.evaluate(Z)
                            ev_s = time.perf_counter() - t1
                            nulls = selbake.null_scores(st, Z, 0, int(gate["null_draws"]),
                                                        {"ctx": ctx, "case": c, "cap": cap},
                                                        int(gate["chunk_minutes"]), pool=pool)
                            g = selbake.gate_decision(float(r["score"]), nulls, float(gate["quantile"]))
                            lines.append({"regime": regime, "seed": seed, "target": target, "case": c, "expected": x,
                                          "capacity": cap, "score": r["score"], "s": r["s"],
                                          "accept_v5_rule": bool(r["score"] > 0), "accept_gate": g["pass"],
                                          "gate": g, "nulls": nulls, "eval_s": ev_s, "stage_prepare_s": prep})
                        with open(resf, "a", encoding="utf-8") as fh:
                            for r in lines:
                                fh.write(json.dumps(r) + "\n")
                        log(f"{ctx} {cap}: {len(lines)} cases, prepare {prep:.1f}s, "
                            f"evals {sum(r['eval_s'] for r in lines):.1f}s, wall {time.perf_counter() - t0:.1f}s")
                    if pool_shadow:
                        _pool_shadow(out, regime, seed, target, cases, lat, X, q, mask, edges, smp, ps, ctx, log)
    finally:
        pool.shutdown()
    return {"wall_s": time.perf_counter() - t_all, "results": str(resf)}


def _pool_shadow(out, regime, seed, target, cases, lat, X, q, mask, edges, smp, ps, ctx, log):
    """Per case: a pool of the single case (its own shadow as the only shadow) -> kept or not; then one joint pool of
    all cases of the target (redundancy: copies / weaker versions of the same signal should not all be kept)."""
    resf = out / "pool_shadow.jsonl"
    done = set()
    if resf.exists():
        for line in resf.read_text().splitlines():
            r = json.loads(line)
            done.add((r["regime"], r["seed"], r["target"], r["case"]))
    seeds = [int(s) for s in ps["sample_seeds"]]
    fcache = {}

    def folds_of(r):
        if r not in fcache:
            fcache[r] = mcmp.make_folds(mask, edges, int(smp["train"]), int(smp["val"]), seeds[r], ctx,
                                        sequence_minutes=int(smp["sequence_minutes"]))
        return fcache[r]
    lines = []
    for c, x in cases:
        if (regime, seed, target, c) in done:
            continue
        t0 = time.perf_counter()
        res = selbake.shadow_selection(q, folds_of, X, [{"name": c, "Z": z_matrix(c, lat)}], ps["joint_model"],
                                       int(ps["repeats"]), int(ps["need"]), 0, {"ctx": ctx, "case": c},
                                       shadows=int(ps["shadows_per_candidate"]), log=lambda *a: None)
        lines.append({"regime": regime, "seed": seed, "target": target, "case": c, "expected": x, "mode": "single",
                      "hits": res["hits"][0], "kept": bool(res["final"]), "result": res,
                      "seconds": time.perf_counter() - t0})
        log(f"{ctx} pool_shadow {c}: hits {res['hits'][0]}/{ps['repeats']}, kept {bool(res['final'])}, "
            f"{time.perf_counter() - t0:.1f}s")
    if len(cases) > 1 and (regime, seed, target, "*joint*") not in done:
        t0 = time.perf_counter()
        res = selbake.shadow_selection(q, folds_of, X, [{"name": c, "Z": z_matrix(c, lat)} for c, _ in cases],
                                       ps["joint_model"], int(ps["repeats"]), int(ps["need"]), 0,
                                       {"ctx": ctx, "case": "*joint*"},
                                       shadows=int(ps["shadows_per_candidate"]), log=log)
        lines.append({"regime": regime, "seed": seed, "target": target, "case": "*joint*", "expected": None,
                      "mode": "joint", "kept_cases": [res["names"][i] for i in res["final"]], "result": res,
                      "seconds": time.perf_counter() - t0})
    with open(resf, "a", encoding="utf-8") as fh:
        for r in lines:
            fh.write(json.dumps(r) + "\n")


def summarize(out: Path) -> dict:
    """Per capacity: false accepts on null cases, accepts on late_null, detection of pos cases and of each weak level,
    with the v5 rule (score > 0) and with the noise gate; mean seconds per evaluation."""
    out = Path(out)
    rows = [json.loads(x) for x in (out / "results.jsonl").read_text().splitlines()]
    caps = sorted({r["capacity"] for r in rows})
    summ = {}
    for cap in caps:
        rr = [r for r in rows if r["capacity"] == cap]
        d = {"n": len(rr), "eval_s_mean": float(np.mean([r["eval_s"] for r in rr]))}
        for rule in ("accept_v5_rule", "accept_gate"):
            dd = {}
            for cls in ("null", "late_null", "pos"):
                xs = [r[rule] for r in rr if r["expected"] == cls]
                dd[cls] = {"accepted": int(sum(xs)), "of": len(xs)}
            for w in ("weak_0.25", "weak_0.5", "weak_1", "weak_2", "weak_4"):
                xs = [r[rule] for r in rr if r["case"] == w]
                dd[w] = {"accepted": int(sum(xs)), "of": len(xs)}
            dd["false_accept_cases"] = sorted({f"{r['case']}" for r in rr if r["expected"] == "null" and r[rule]})
            dd["missed_pos_cases"] = sorted({f"{r['case']}" for r in rr if r["expected"] == "pos" and not r[rule]})
            d[rule] = dd
        summ[cap] = d
    ps = out / "pool_shadow.jsonl"
    if ps.exists():
        pr = [json.loads(x) for x in ps.read_text().splitlines()]
        single = [r for r in pr if r["mode"] == "single"]
        d = {"seconds_mean": float(np.mean([r["seconds"] for r in single])) if single else None}
        for cls in ("null", "late_null", "pos"):
            xs = [r["kept"] for r in single if r["expected"] == cls]
            d[cls] = {"accepted": int(sum(xs)), "of": len(xs)}
        for w in ("weak_0.25", "weak_0.5", "weak_1", "weak_2", "weak_4"):
            xs = [r["kept"] for r in single if r["case"] == w]
            d[w] = {"accepted": int(sum(xs)), "of": len(xs)}
        d["false_accept_cases"] = sorted({r["case"] for r in single if r["expected"] == "null" and r["kept"]})
        d["missed_pos_cases"] = sorted({r["case"] for r in single if r["expected"] == "pos" and not r["kept"]})
        d["joint"] = [{"regime": r["regime"], "seed": r["seed"], "target": r["target"], "kept": r["kept_cases"]}
                      for r in pr if r["mode"] == "joint"]
        summ["pool_shadow"] = d
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    return summ


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data" / "results" / "featgen" / "selector_bakeoff" / "test1"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--caps", nargs="*")
    ap.add_argument("--no-pool", action="store_true")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if not a.summary:
        print(run(Path(a.out), a.workers, a.caps, not a.no_pool, log=lambda *x: print(*x, flush=True)))
    print(json.dumps(summarize(Path(a.out)), indent=1))
