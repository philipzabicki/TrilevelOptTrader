"""Comparison of candidate objectives on the rescored meta-study v5 trials (configs/meta5_pnl_v2.json).

For every measure m: in each fold the pair (checkpoint, theta) with the highest m on the 2 ES weeks is chosen among
the admissible pairs (>= 1 close; trade-based measures also need >= 2 trades), ties -> earlier checkpoint, then
smaller theta; the trial value = m on the pooled validation months (hourly equity returns or trades of the 3
months together). A fold without an admissible pair or a validation month without a close -> inadmissible.

    python -m trilevel_v1.extopt.meta5_pnl_measures [--out reports/meta5_pnl_v2]
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np

os.environ.setdefault("TRILEVEL_META5_PNL_CFG", "configs/meta5_pnl_v2.json")

from . import common as C          # noqa: E402
from . import meta5_pnl as MP      # noqa: E402

HOURS_PER_YEAR = 24 * 365
E0 = 1000.0


def hourly(eq: np.ndarray) -> np.ndarray:
    return np.diff(np.log(np.maximum(eq, 1e-6)))


def m_logret(h, t):
    return float(h.sum())


def m_sharpe(h, t):
    s = h.std()
    return float(h.mean() / s * math.sqrt(HOURS_PER_YEAR)) if s > 0 else float("nan")


def m_sortino(h, t):
    d = math.sqrt(float(np.mean(np.minimum(h, 0.0) ** 2)))
    return float(h.mean() / d * math.sqrt(HOURS_PER_YEAR)) if d > 0 else float("nan")


def m_trade_t(t, *_):
    if len(t) < 2:
        return float("nan")
    r = np.log1p(np.maximum(t, -0.999999))
    s = r.std(ddof=1)
    return float(r.mean() / s * math.sqrt(len(r))) if s > 0 else float("nan")


def m_trade_sharpe(t, *_):
    if len(t) < 2:
        return float("nan")
    r = np.log1p(np.maximum(t, -0.999999))
    s = r.std(ddof=1)
    return float(r.mean() / s) if s > 0 else float("nan")


def m_no_best(t, *_):
    if len(t) < 2:
        return float("nan")
    r = np.sort(np.log1p(np.maximum(t, -0.999999)))
    return float(r[:-1].sum())


# name -> (uses trades?, function, description)
MEASURES = {
    "log_growth": (False, m_logret, "log(E_end/E_start): plain PnL (the v1 objective)"),
    "sharpe_h": (False, m_sharpe, "Sharpe of hourly equity log returns (annualised)"),
    "sortino_h": (False, m_sortino, "Sortino of hourly equity log returns (annualised; downside = mean square of negative hours)"),
    "trade_t": (True, m_trade_t, "mean / std of trade log returns x sqrt(number of trades) (t-statistic, SQN)"),
    "trade_sharpe": (True, m_trade_sharpe, "mean / std of trade log returns (per trade, no count factor)"),
    "no_best_trade": (True, m_no_best, "sum of trade log returns without the single best trade"),
}


def load_trial(d: Path):
    r = C.jread(d / "result.json")
    if not r or not r.get("complete"):
        return None
    folds = []
    for f in r.get("folds", []):
        p = d / f"fold{f['fold']}.npz"
        if not p.exists():
            return None
        z = np.load(p)
        folds.append({k: z[k] for k in z.files})
    return r, folds


def trades_of_pair(tr: np.ndarray, pair: int) -> np.ndarray:
    return tr[tr[:, 0] == pair, 4] if len(tr) else np.zeros(0)


def evaluate(r, folds) -> dict:
    out = {}
    n_folds = 3
    for name, (use_t, fn, _) in MEASURES.items():
        ch, vh, vt, ok = [], [], [], len(folds) == n_folds
        for z in folds:
            if not ok:
                break
            npair = len(z["pairs"])
            best, bkey = None, None
            for i in range(npair):
                if z["es_closes"][i] < 1:
                    continue
                t = trades_of_pair(z["es_trades"], i)
                h = hourly(z["es_eq"][i])
                v = fn(t) if use_t else fn(h, t)
                if not np.isfinite(v):
                    continue
                key = (v, -z["pairs"][i][0], -z["pairs"][i][1])
                if bkey is None or key > bkey:
                    best, bkey = i, key
            if best is None or z["val_closes"][best] < 1:
                ok = False
                break
            ch.append({"ci": int(z["pairs"][best][0]), "theta": float(z["pairs"][best][1]),
                       "es": float(bkey[0]), "val_pnl": float(z["val_pnl"][best]),
                       "val_closes": int(z["val_closes"][best]), "val_fees": float(z["val_fees"][best]),
                       "val_trades": int((z["val_trades"][:, 0] == best).sum()) if len(z["val_trades"]) else 0})
            vh.append(hourly(z["val_eq"][best]))
            vt.append(trades_of_pair(z["val_trades"], best))
        if ok:
            h, t = np.concatenate(vh), np.concatenate(vt)
            v = fn(t) if use_t else fn(h, t)
            ok = bool(np.isfinite(v))
        out[name] = {"value": float(v) if ok else None, "admissible": ok, "folds": ch if ok else None}
    return out


def oracle_text(p) -> str:
    fm = p.get("f_mode")
    f = "unlimited" if fm == "unlimited" else f"{p.get('f'):.4g}"
    return f"f={f} h_min={p.get('h_min')} tau={p.get('tau'):.3g} W={p.get('W')}"


def watch(lead: str = "trade_t", every: float = 20.0) -> None:
    """One line per newly finished trial: the current leader by `lead` and its values of the other measures."""
    import time
    cache = {}
    while True:
        new = False
        for d in sorted(MP.out_dir().glob("t*")):
            if d.name in cache:
                continue
            x = load_trial(d)
            if x is None:
                continue
            r, folds = x
            cache[d.name] = {"name": r["name"], "params": r["params"], "m": evaluate(r, folds)}
            new = True
        if new:
            rows = list(cache.values())
            adm = [x for x in rows if x["m"][lead]["admissible"]]
            if not adm:
                print(f"{len(rows)} done, none admissible by {lead}", flush=True)
            else:
                b = max(adm, key=lambda x: x["m"][lead]["value"])
                ranks = {}
                for m in MEASURES:
                    am = sorted([x for x in rows if x["m"][m]["admissible"]], key=lambda x: -x["m"][m]["value"])
                    ranks[m] = next((i + 1 for i, x in enumerate(am) if x["name"] == b["name"]), None)
                oth = " ".join(f"{m}={b['m'][m]['value']:+.3f}(#{ranks[m]})" if b["m"][m]["admissible"]
                               else f"{m}=-" for m in MEASURES if m != lead)
                mon = " | ".join(f"{g['val_pnl']:+.0f}$ {g['val_trades']}tr" for g in b["m"][lead]["folds"])
                print(f"{len(rows)} done ({len(adm)} adm) | {lead} leader {b['name']} {b['m'][lead]['value']:+.3f} "
                      f"[{oracle_text(b['params'])}] | {oth} | Aug/Sep/Oct {mon}", flush=True)
        time.sleep(every)


def seeds(protocol: str = "meta5_sqn_seeds_v1", lead: str = "trade_t") -> dict:
    """Value of `lead` per (trial, seed); seed 37 = the study run rescored in this run directory."""
    pc = C.jread(C.ROOT / "configs" / f"{protocol}.json")
    out = {}
    for t in pc["trials"]:
        row = {}
        for s in [37] + list(pc["seeds"]):
            d = MP.out_dir() / t if s == 37 else MP.out_dir() / protocol / t / f"s{s}"
            x = load_trial(d)
            if x is None:
                continue
            m = evaluate(*x)[lead]
            row[s] = {"value": m["value"], "folds": [(round(g["val_pnl"]), g["val_trades"]) for g in m["folds"]]
                      if m["admissible"] else None}
        vals = [v["value"] for v in row.values() if v["value"] is not None]
        n_inadm = sum(v["value"] is None for v in row.values())
        out[t] = {"by_seed": row, "n": len(row), "inadmissible": n_inadm,
                  "excluded": n_inadm > 0,                 # user 2026-12-11: one inadmissible seed excludes the trial
                  "mean_admissible": float(np.mean(vals)) if vals else None}
        txt = "  ".join(f"s{s_}" + (" -" if v["value"] is None else f" {v['value']:+.2f}") for s_, v in row.items())
        print(f"{t}: {txt}  | mean of admissible {out[t]['mean_admissible']}  inadmissible {n_inadm}/{len(row)}" + ("  EXCLUDED" if n_inadm else ""))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="reports/meta5_pnl_v2")
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--seeds", action="store_true")
    a = ap.parse_args(argv)
    if a.seeds:
        C.jwrite(seeds(), C.ROOT / a.out / "seeds.json")
        return 0
    if a.watch:
        watch()
        return 0
    rows = []
    for d in sorted(MP.out_dir().glob("t*")):
        x = load_trial(d)
        if x is None:
            continue
        r, folds = x
        rows.append({"name": r["name"], "params": r["params"], "Y_ce": r.get("Y_ce"),
                     "labels_refused": bool(r.get("labels_refused")), "m": evaluate(r, folds)})
    od = C.ROOT / a.out
    od.mkdir(parents=True, exist_ok=True)
    rank = {}
    for name in MEASURES:
        adm = [x for x in rows if x["m"][name]["admissible"]]
        adm.sort(key=lambda x: -x["m"][name]["value"])
        rank[name] = {x["name"]: i + 1 for i, x in enumerate(adm)}
    names = [x["name"] for x in rows]
    corr = {}
    from scipy.stats import spearmanr
    for m1 in MEASURES:
        for m2 in MEASURES:
            if m1 < m2:
                common = [n for n in names if n in rank[m1] and n in rank[m2]]
                if len(common) > 3:
                    corr[f"{m1}~{m2}"] = float(spearmanr([rank[m1][n] for n in common],
                                                         [rank[m2][n] for n in common])[0])
    C.jwrite({"measures": {k: v[2] for k, v in MEASURES.items()}, "trials": rows, "rank": rank,
              "rank_correlation": corr}, od / "measures.json")
    print(json.dumps({"trials": len(rows), "admissible": {m: len(rank[m]) for m in MEASURES},
                      "corr": {k: round(v, 2) for k, v in corr.items()}}, indent=1))
    for name in MEASURES:
        top = sorted([x for x in rows if x["m"][name]["admissible"]], key=lambda x: -x["m"][name]["value"])[:5]
        print(f"\n== {name}: {MEASURES[name][2]}")
        for x in top:
            f = x["m"][name]["folds"]
            print(f"  {x['name']:4s} {x['m'][name]['value']:+.4f}  {oracle_text(x['params'])}  "
                  + " | ".join(f"{g['val_pnl']:+.0f} USDC {g['val_trades']} tr th{g['theta']}" for g in f)
                  + "  ranks " + ",".join(f"{m}:{rank[m].get(x['name'], '-')}" for m in MEASURES if m != name))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
