"""Data for the meta v7 Gaussian-process explainer page (2026-12-15).

Uses the model fitted by scripts/meta7_gp_rank.py exactly as stored in reports/meta7_gp_rank.json (same signal
variance, length scales and noise; no refit), the v7 ledger and the top-3 final check. Writes one JSON file per
chart, {rows, meta}, to reports/meta7_gp_explainer/.

    python scripts/meta7_gp_explainer_data.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from meta7_gp_rank import F_HI, F_LO, H_HI, TAU_HI, TAU_LO, W_HI, encode, matern52  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "data/results/trilevel/trilevel_meta_v7"
REPORT = ROOT / "reports/meta7_gp_rank.json"
OUT = ROOT / "reports/meta7_gp_explainer"
CODE = Path(__file__).read_text(encoding="utf-8")


def write(name: str, rows: list[dict], what: str) -> None:
    meta = [{"label": "meta7_gp_explainer_data.py", "value": CODE, "type": "code", "lang": "python"},
            {"label": "Input", "value": "trilevel_meta_v7/trials.json, final.json, reports/meta7_gp_rank.json"},
            {"label": "What", "value": what}]
    (OUT / f"{name}.json").write_text(json.dumps({"rows": rows, "meta": meta}, separators=(",", ":")), encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rep = json.loads(REPORT.read_text())
    trials = json.loads((RUN / "trials.json").read_text())["trials"]
    final = json.loads((RUN / "final.json").read_text())
    adm = [t for t in trials if t.get("admissible")]
    X = np.array([encode(t["params"]) for t in adm])
    y = np.array([t["Y"] for t in adm])
    s2 = rep["gp"]["signal_sd"] ** 2
    ls = np.array([rep["gp"]["length_scales"][k] for k in ("log_f", "h_min", "log_tau", "W")])
    noise = np.full(len(y), rep["noise_sd_2seed_mean"] ** 2)
    K = s2 * matern52(X, X, ls) + np.diag(noise)
    Ki = np.linalg.inv(K)
    one = np.ones(len(y))
    mu = float(one @ Ki @ y / (one @ Ki @ one))
    alpha = Ki @ (y - mu)

    def predict(P: list[dict]):
        Z = np.array([encode(p) for p in P])
        k = s2 * matern52(Z, X, ls)
        m = mu + k @ alpha
        v = np.maximum(s2 - np.einsum("ij,jk,ik->i", k, Ki, k), 0.0)
        return m, np.sqrt(v)

    by = {r["name"]: r for r in rep["trials"]}
    t00 = next(t for t in trials if t["name"] == "t00")["params"]
    t20 = next(t for t in trials if t["name"] == "t20")["params"]

    # 1. the seed noise: seed 37 vs seed 38 for every admissible trial
    write("seeds", [{"trial": t["name"], "s37": t["seeds"]["37"], "s38": t["seeds"]["38"], "mean2": t["Y"]}
                    for t in adm], "SQN of seed 37 and seed 38 for each admissible trial")

    # 2. every trial: raw, GP, leave-one-out
    rows = []
    for t in adm:
        r = by[t["name"]]
        p = t["params"]
        rows.append({"trial": t["name"], "origin": t["origin"], "f": p["f"], "f_unlimited": p["f_mode"] != "finite",
                     "h_min": p["h_min"], "tau": p["tau"], "W": p["W"], "raw": r["raw"], "gp": r["gp_mean"],
                     "gp_sd": r["gp_sd"], "loo": r["loo_pred"], "raw_rank": r["raw_rank"], "gp_rank": r["gp_rank"]})
    rows.sort(key=lambda r: r["raw_rank"])
    write("trials", rows, "each admissible v7 trial: raw 2-seed mean, GP smoothed value and its sd, leave-one-out "
                          "prediction (the GP fitted without that trial)")

    # 3. slices along f at W = t00 (52) and W = t20 (5); h_min, tau of t00 (they barely matter)
    fs = np.exp(np.linspace(math.log(F_LO), math.log(F_HI), 161))
    out = []
    for label, W in (("W 52 (t00)", 52), ("W 5 (t20)", 5)):
        P = [{"f_mode": "finite", "f": float(f), "h_min": t00["h_min"], "tau": t00["tau"], "W": W} for f in fs]
        m, sd = predict(P)
        out += [{"curve": label, "W": W, "f": float(f), "mean": float(a), "lo": float(a - b), "hi": float(a + b)}
                for f, a, b in zip(fs, m, sd)]
    write("slice_f", out, "GP mean and +-1 sd along f, other inputs fixed (h_min 594, tau 1.48e-3; W 52 or 5)")

    # 4. map over f x W
    fg = np.exp(np.linspace(math.log(F_LO), math.log(F_HI), 60))
    Wg = np.arange(1, W_HI + 1)
    P = [{"f_mode": "finite", "f": float(f), "h_min": t00["h_min"], "tau": t00["tau"], "W": int(W)}
         for W in Wg for f in fg]
    m, sd = predict(P)
    write("map", [{"f": round(p["f"], 5), "W": p["W"], "mean": round(float(a), 5), "sd": round(float(b), 5)} for p, a, b in zip(P, m, sd)],
          "GP mean over f x W (h_min 594, tau 1.48e-3)")

    # 5. h_min and tau: slices to show they change nothing
    hs = np.linspace(1, H_HI, 73)
    P = [{"f_mode": "finite", "f": t00["f"], "h_min": float(h), "tau": t00["tau"], "W": t00["W"]} for h in hs]
    m1, _ = predict(P)
    ts = np.exp(np.linspace(math.log(TAU_LO), math.log(TAU_HI), 73))
    P = [{"f_mode": "finite", "f": t00["f"], "h_min": t00["h_min"], "tau": float(t), "W": t00["W"]} for t in ts]
    m2, _ = predict(P)
    write("other_inputs", [{"input": "h_min", "x": float(h), "mean": float(a)} for h, a in zip(hs, m1)]
          + [{"input": "tau", "x": float(t), "mean": float(a)} for t, a in zip(ts, m2)],
          "GP mean along h_min and along tau at t00's other values")

    # 6. the top-3 check
    rows = []
    for r in final["trials"]:
        new = [r["seeds"][s] for s in ("39", "40", "41")]
        ok = [v for v in new if v is not None]
        rows.append({"trial": r["name"], "raw2": r["search_value"], "gp": by[r["name"]]["gp_mean"],
                     "gp_rank": by[r["name"]]["gp_rank"], "s39": new[0], "s40": new[1], "s41": new[2],
                     "new_mean_admissible": sum(ok) / len(ok) if ok else None,
                     "new_inadmissible": sum(v is None for v in new), "final": r["final_value"]})
    order = {"t20": 0, "t00": 1, "t01": 2}
    rows.sort(key=lambda r: order.get(r["trial"], 9))
    write("check", rows, "top-3 final check: 2-seed search value, GP prediction, seeds 39-41, final value "
                         "(mean of 5 seeds, -1 if any seed inadmissible)")

    sd1 = rep["seed_sd_single"]
    write("summary", [{"noise_sd_2seed": rep["noise_sd_2seed_mean"], "seed_sd": sd1, "signal_sd": rep["gp"]["signal_sd"],
                       "gp_mean_level": rep["gp"]["mean"], "loo_corr": rep["loo_corr_pred_vs_raw"],
                       "seed_corr": float(np.corrcoef([t["seeds"]["37"] for t in adm],
                                                      [t["seeds"]["38"] for t in adm])[0, 1]),
                       "ls_f": ls[0], "ls_h_min": ls[1], "ls_tau": ls[2], "ls_W": ls[3],
                       "n_admissible": len(adm), "n_trials": len(trials),
                       "gp_max": max(r["gp_mean"] for r in rep["trials"])}],
          "model summary: noise, signal, length scales (in [0,1] input units; 20 = the upper bound = no effect)")
    print("written", sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
