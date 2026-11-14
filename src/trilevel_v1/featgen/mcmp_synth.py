"""Controls with an answer known by construction for the two experimental scores and the v5 diagnostic (instruction
2026-11-14 NAPRAWA_LUK section 11). Generators, parameters and expected relations are written to expected.json before
any evaluation. 36 864 rows (6 blocks of 6 144, the v5 expanding folds without warm-up), three soft classes (never
argmax), seeds 37 / 38 / 39, an iid and a persistent (AR(1) 0.98) regime, X widths 5 / 25 / 75 / 150 (x1..x5 plus
half correlated copies x_((j mod 5)+1) + 0.5 e and half independent columns). Not a gate for any generator."""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import numpy as np

from . import mcmp

TARGETS = {
    "base": "u = x1 + 0.8 (x2^2 - 1) + 0.7 S; q = softmax(0, u, -u)  (S not in X)",
    "xor": "X1 = sign(x1) in X, Z1 = sign(s1): q = (0.1, 0.8, 0.1) if X1 Z1 > 0 else (0.1, 0.1, 0.8)",
    "pair": "q = (0.1, 0.8, 0.1) if sign(s1) sign(s2) > 0 else (0.1, 0.1, 0.8); X = x1..x5 unrelated",
    "tconst": "u = x1 + 1.2 S2 in every block",
    "toff": "u = x1 + g S2, g = 1.2 in blocks 0-2 and 0 in blocks 3-5 (dependence disappears)",
    "tflip": "u = x1 + g S2, g = +1.2 in blocks 0-2 and -1.2 in blocks 3-5 (dependence reverses)",
    "constq": "q = (0.2, 0.5, 0.3) for every row (constant target)",
    "constx": "target base, X = constant columns (degenerate X)",
}
# (case, target, Z construction, expected relation)
CASES = [
    ("noise", "base", "[e1, e2]", "null: no useful new information"),
    ("copy", "base", "[x1, x2]", "no information gain (exact copy of X columns)"),
    ("rescale", "base", "[3 x1 + 1]", "no information gain (invertible rescale of an X column)"),
    ("func_x", "base", "[x2^2]", "no information gain; a function of X only (a positive score is a representation effect)"),
    ("redundant_joint", "base", "[x1 + 0.8 (x2^2 - 1)]", "no information gain; the X part of the signal (several X columns jointly)"),
    ("signal", "base", "[S]", "positive: S moves q and is not in X"),
    ("weak_0.25", "base", "[S + 0.25 e]", "positive; weak_* decreasing in the noise level"),
    ("weak_0.5", "base", "[S + 0.5 e]", "positive; weak_* decreasing"),
    ("weak_1", "base", "[S + 1 e]", "positive; weak_* decreasing"),
    ("weak_2", "base", "[S + 2 e]", "weak_* decreasing"),
    ("weak_4", "base", "[S + 4 e]", "weak_* decreasing (close to null)"),
    ("width_copies", "base", "[S] x 8", "not above signal (no premium for width)"),
    ("width_noise", "base", "[S, e1..e7]", "not above signal (no premium for width)"),
    ("nan_random", "base", "[S with 20 % NaN unrelated to q]", "positive, not above signal"),
    ("nan_pattern", "base", "[S if S < 0.5 else NaN]", "positive (the missing pattern itself is informative)"),
    ("xor", "xor", "[Z1]", "positive: interaction with X1 (Z1 marginally independent of q)"),
    ("pair", "pair", "[Z1, Z2]", "positive: the pair as a whole"),
    ("pair_single", "pair", "[Z1]", "null: one column of the pair alone is useless"),
    ("t_const", "tconst", "[S2]", "positive (stable dependence)"),
    ("t_off", "toff", "[S2]", "below t_const (dependence absent in the later validation blocks)"),
    ("t_flip", "tflip", "[S2]", "below t_const, possibly negative (dependence reverses)"),
    ("const_q", "constq", "[S]", "degenerate target: finite score, no NaN"),
    ("const_x", "constx", "[S]", "degenerate X: finite score (positive expected), no NaN"),
    ("empty", "base", "[] (no column)", "exactly 0"),
    ("const_z", "base", "[constant]", "exactly 0 (no non-constant train column = empty)"),
]
NULL_CASES = ("noise", "copy", "rescale", "func_x", "redundant_joint", "pair_single")
POSITIVE_CASES = ("signal", "nan_random", "nan_pattern", "xor", "pair", "t_const", "const_x")
WEAK = ("weak_0.25", "weak_0.5", "weak_1", "weak_2", "weak_4")


def _proc(rng, n, k, regime):
    e = rng.standard_normal((n, k))
    if regime == "iid":
        return e
    phi = 0.98
    out = np.empty_like(e)
    out[0] = e[0]
    c = np.sqrt(1 - phi * phi)
    for t in range(1, n):
        out[t] = phi * out[t - 1] + c * e[t]
    return out


def softmax3(u):
    z = np.stack([np.zeros_like(u), u, -u], 1)
    z -= z.max(axis=1, keepdims=True)
    q = np.exp(z)
    return q / q.sum(axis=1, keepdims=True)


def latent(seed: int, regime: str, n: int, wmax: int) -> dict:
    rng = mcmp.rng_from({"rule": "mcmp-synth-1.0", "seed": seed, "regime": regime})
    L = _proc(rng, n, 5 + 6 + 8 + wmax, regime)
    lat = {f"x{i + 1}": L[:, i] for i in range(5)}
    lat.update(S=L[:, 5], S2=L[:, 6], s1=L[:, 7], s2=L[:, 8], enan=L[:, 9], ew=L[:, 10])
    lat["e"] = L[:, 11:19]
    lat["extra"] = L[:, 19:]
    return lat


def x_matrix(lat, width, target):
    n = lat["x1"].size
    if target == "constx":
        return np.ones((n, width)), [f"c{i}" for i in range(width)]
    base = [lat[f"x{i + 1}"] for i in range(5)]
    if target == "xor":
        base[0] = np.sign(lat["x1"])
    cols, names = list(base), [f"x{i + 1}" for i in range(5)]
    extra = width - 5
    nc = extra // 2
    for j in range(extra):
        if j < nc:
            cols.append(lat[f"x{(j % 5) + 1}"] + 0.5 * lat["extra"][:, j])
            names.append(f"corr{j}")
        else:
            cols.append(lat["extra"][:, j])
            names.append(f"irr{j}")
    return np.column_stack(cols), names


def target_q(lat, target, edges):
    n = lat["x1"].size
    blk = np.searchsorted(edges, np.arange(n), side="right") - 1
    if target in ("base", "constx"):
        return softmax3(lat["x1"] + 0.8 * (lat["x2"] ** 2 - 1) + 0.7 * lat["S"])
    if target in ("xor", "pair"):
        a = np.sign(lat["x1"]) if target == "xor" else np.sign(lat["s2"])
        agree = a * np.sign(lat["s1"]) > 0
        return np.where(agree[:, None], np.array([0.1, 0.8, 0.1]), np.array([0.1, 0.1, 0.8]))
    if target == "tconst":
        return softmax3(lat["x1"] + 1.2 * lat["S2"])
    if target == "toff":
        return softmax3(lat["x1"] + np.where(blk <= 2, 1.2, 0.0) * lat["S2"])
    if target == "tflip":
        return softmax3(lat["x1"] + np.where(blk <= 2, 1.2, -1.2) * lat["S2"])
    if target == "constq":
        return np.tile(np.array([0.2, 0.5, 0.3]), (n, 1))
    raise KeyError(target)


def z_matrix(case, lat):
    n = lat["x1"].size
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
    if case in ("signal", "const_q", "const_x"):
        return S[:, None]
    if case.startswith("weak_"):
        return (S + float(case.split("_")[1]) * lat["ew"])[:, None]
    if case == "width_copies":
        return np.tile(S[:, None], (1, 8))
    if case == "width_noise":
        return np.column_stack([S, e[:, :7]])
    if case == "nan_random":
        z = S.copy()
        z[np.abs(lat["enan"]) < 0.2533] = np.nan          # P(|N(0,1)| < 0.2533) = 0.2
        return z[:, None]
    if case == "nan_pattern":
        return np.where(S < 0.5, S, np.nan)[:, None]
    if case in ("xor", "pair_single"):
        return np.sign(lat["s1"])[:, None]
    if case == "pair":
        return np.column_stack([np.sign(lat["s1"]), np.sign(lat["s2"])])
    if case in ("t_const", "t_off", "t_flip"):
        return lat["S2"][:, None]
    if case == "empty":
        return np.empty((n, 0))
    if case == "const_z":
        return np.full((n, 1), 3.0)
    raise KeyError(case)


def expected_doc(cfg) -> dict:
    sc = cfg["synthetic"]
    return {"targets": TARGETS, "cases": [{"case": c, "target": t, "Z": z, "expected": x} for c, t, z, x in CASES],
            "null_cases": NULL_CASES, "positive_cases": POSITIVE_CASES, "weak_series": WEAK,
            "rows": sc["rows"], "blocks": sc["blocks"], "seeds": sc["seeds"], "regimes": sc["regimes"],
            "x_widths": sc["x_widths"], "x_extra": sc["x_extra"],
            "methods": {"A": {"k": cfg["method_a"]["k"], "alpha": cfg["method_a"]["alpha"]},
                        "B": {k: cfg["method_b"][k] for k in ("x_components", "xz_components", "ridge_rel")},
                        "v5": "metric5 unchanged (reference 150 rounds depth 4, correction 8 trees depth 3)"},
            "samples": {"train": cfg["sampling"]["train"], "val": cfg["sampling"]["val"]},
            "shortcut": "no bitwise-duplicate shortcut exists in the scores: every case is computed in full",
            "written_before_results": True}


def run(out: Path, log=print) -> dict:
    from hlhist.io import atomic_write_json
    from . import select5
    cfg = mcmp.load_config()
    sc = cfg["synthetic"]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ef = out / "expected.json"
    exp = expected_doc(cfg)
    if ef.exists():
        old = json.loads(ef.read_text())
        if {k: v for k, v in old.items() if k != "written_at"} != json.loads(json.dumps(exp)):
            raise RuntimeError("synthetic expected.json differs from the current definition")
    else:
        atomic_write_json(dict(exp, written_at=select5.now()), ef)
    resf = out / "results.jsonl"
    done = set()
    if resf.exists():
        for line in resf.read_text().splitlines():
            r = json.loads(line)
            done.add((r["regime"], r["seed"], r["width"], r["case"], r["method"]))
    n, B = int(sc["rows"]), int(sc["blocks"])
    edges = np.arange(B + 1) * (n // B)
    v5cfg = copy.deepcopy(select5.load_config())
    v5cfg["cv"]["warmup_minutes"] = 0
    ma, mb = cfg["method_a"], cfg["method_b"]
    by_target = {}
    for c, t, _, _ in CASES:
        by_target.setdefault(t, []).append(c)
    t_all = time.perf_counter()
    for regime in sc["regimes"]:
        rk = "iid" if regime == "iid" else "persistent"
        for seed in sc["seeds"]:
            lat = latent(seed, rk, n, max(sc["x_widths"]))
            for width in sc["x_widths"]:
                for target, cases in by_target.items():
                    todo = [c for c in cases for m in ("A", "B", "v5")
                            if (rk, seed, width, c, m) not in done and (m != "v5" or width in sc["v5_widths"])]
                    if not todo:
                        continue
                    X, names = x_matrix(lat, width, target)
                    q = target_q(lat, target, edges)
                    mask = np.ones(n, bool)
                    folds = mcmp.make_folds(mask, edges, cfg["sampling"]["train"], cfg["sampling"]["val"],
                                            cfg["sampling"]["seed"], f"synthetic:{rk}:{seed}:{target}")
                    ctx = f"synthetic:{rk}:{seed}:{width}:{target}"
                    sh = mcmp.shift_plan(folds, "synthetic", ctx)
                    t0 = time.perf_counter()
                    preps = [mcmp.FoldPrep(X, names, q, f, sh[f["fold"]]) for f in folds]
                    st = None
                    if width in sc["v5_widths"]:
                        st = mcmp.v5_stage("synthetic", q, mask, folds, sh, X, names, v5cfg, log=lambda *a: None)
                    prep_s = time.perf_counter() - t0
                    lines = []
                    for c in cases:
                        Z = z_matrix(c, lat)
                        zn = [f"z{i}" for i in range(Z.shape[1])]
                        zcs = [p.z_coords(Z, zn) if Z.shape[1] else None for p in preps]
                        base = {"regime": rk, "seed": seed, "width": width, "case": c, "target": target,
                                "z_columns": int(Z.shape[1])}
                        if (rk, seed, width, c, "A") not in done:
                            t1 = time.perf_counter()
                            ra = mcmp.combine_a([p.eval_a(z, ma["k"], ma["alpha"], ma["prior_pseudocount"])
                                                 for p, z in zip(preps, zcs)])
                            lines.append(dict(base, method="A", seconds=time.perf_counter() - t1, **ra))
                        if (rk, seed, width, c, "B") not in done:
                            t1 = time.perf_counter()
                            rb = mcmp.combine_b([p.eval_b(z, mb["x_components"], mb["xz_components"], mb["ridge_rel"],
                                                          cfg["sampling"]["seed"], ctx, c)
                                                 for p, z in zip(preps, zcs)])
                            lines.append(dict(base, method="B", seconds=time.perf_counter() - t1, **rb))
                        if st is not None and (rk, seed, width, c, "v5") not in done:
                            t1 = time.perf_counter()
                            if Z.shape[1] == 0 or all(z is None for z in zcs):
                                rv = {"status": "EMPTY_Z", "score": 0.0, "raw": 0.0, "penalty": 0.0}
                            else:
                                r5 = st.evaluate(Z)
                                rv = {"status": r5["status"], "score": r5["score"], "raw": None if r5["s"] is None
                                      else r5["s"][0], "penalty": r5["penalty"], "s": r5["s"], "L": r5["L"],
                                      "L_control": r5["L_control"],
                                      "L_f0": float(sum(f["L_f0"] for f in st.folds))}
                            lines.append(dict(base, method="v5", seconds=time.perf_counter() - t1, **rv))
                    with open(resf, "a", encoding="utf-8") as fh:
                        for r in lines:
                            fh.write(json.dumps(r) + "\n")
                    for r in lines:
                        done.add((r["regime"], r["seed"], r["width"], r["case"], r["method"]))
                    log(f"synthetic {rk} seed {seed} width {width} {target}: {len(lines)} evaluations "
                        f"(prep {prep_s:.1f}s)")
    return {"wall_s": time.perf_counter() - t_all, "results": str(resf)}


# ------------------------------------------------------------------------------------------------ analysis
def analyse(out: Path) -> dict:
    out = Path(out)
    rows = [json.loads(x) for x in (out / "results.jsonl").read_text().splitlines()]
    res = {"n_results": len(rows), "groups": []}
    import itertools
    methods = ("A", "B", "v5")
    regimes = sorted({r["regime"] for r in rows})
    widths = sorted({r["width"] for r in rows})
    idx = {(r["regime"], r["seed"], r["width"], r["case"], r["method"]): r for r in rows}
    seeds = sorted({r["seed"] for r in rows})

    def sc(rg, s, w, c, m, key="score"):
        r = idx.get((rg, s, w, c, m))
        return None if r is None or r.get(key) is None else float(r[key])

    for m, rg, w in itertools.product(methods, regimes, widths):
        if not any((rg, s, w, "signal", m) in idx for s in seeds):
            continue
        g = {"method": m, "regime": rg, "width": w, "cases": {}}
        for c, *_ in CASES:
            v = [sc(rg, s, w, c, m) for s in seeds]
            raw = [sc(rg, s, w, c, m, "raw") for s in seeds]
            pen = [sc(rg, s, w, c, m, "penalty") for s in seeds]
            vv = [x for x in v if x is not None]
            g["cases"][c] = {"score": v, "raw": raw, "penalty": pen,
                             "mean": float(np.mean(vv)) if vv else None, "sd": float(np.std(vv)) if vv else None,
                             "nan": sum(1 for r in [idx.get((rg, s, w, c, m)) for s in seeds]
                                        if r is not None and r.get("score") is None)}
        nulls = [x for c in NULL_CASES for x in g["cases"][c]["score"] if x is not None]
        nulls_raw = [x for c in NULL_CASES for x in g["cases"][c]["raw"] if x is not None]
        pos = [x for c in POSITIVE_CASES for x in g["cases"][c]["score"] if x is not None]
        g["null_positive_share"] = float(np.mean([x > 0 for x in nulls])) if nulls else None
        g["null_positive_share_raw"] = float(np.mean([x > 0 for x in nulls_raw])) if nulls_raw else None
        g["positive_detected_share"] = float(np.mean([x > 0 for x in pos])) if pos else None
        # signal-noise ordering: weak series monotone (per seed) and signal above every null case
        mono = []
        for s in seeds:
            ws = [sc(rg, s, w, c, m) for c in WEAK]
            if None not in ws:
                mono.append(all(ws[i] >= ws[i + 1] for i in range(len(ws) - 1)))
        g["weak_monotone_seeds"] = int(sum(mono))
        order = []
        for s in seeds:
            sg = sc(rg, s, w, "signal", m)
            nl = [sc(rg, s, w, c, m) for c in NULL_CASES]
            if sg is not None and None not in nl:
                order.append(float(np.mean([sg > x for x in nl])))
        g["signal_above_null_share"] = float(np.mean(order)) if order else None
        prem = []
        for s in seeds:
            sg = sc(rg, s, w, "signal", m)
            for c in ("width_copies", "width_noise"):
                x = sc(rg, s, w, c, m)
                if sg is not None and x is not None:
                    prem.append(x - sg)
        g["width_premium_max"] = float(np.max(prem)) if prem else None
        tv = []
        for s in seeds:
            a, b, c = (sc(rg, s, w, k, m) for k in ("t_const", "t_off", "t_flip"))
            if None not in (a, b, c):
                tv.append(b < a and c < a)
        g["timevar_below_const_seeds"] = int(sum(tv))
        g["xor_detected_seeds"] = int(sum(1 for s in seeds if (sc(rg, s, w, "xor", m) or 0) > 0))
        g["pair_gt_single_seeds"] = int(sum(1 for s in seeds if sc(rg, s, w, "pair", m) is not None and
                                            sc(rg, s, w, "pair_single", m) is not None and
                                            sc(rg, s, w, "pair", m) > sc(rg, s, w, "pair_single", m)))
        g["degenerate_ok"] = bool(all(g["cases"][c]["nan"] == 0 for c in ("const_q", "const_x", "empty", "const_z"))
                                  and all(x == 0.0 for c in ("empty", "const_z") for x in g["cases"][c]["score"]
                                          if x is not None))
        res["groups"].append(g)
    from hlhist.io import atomic_write_json
    atomic_write_json(res, out / "analysis.json")
    return res
