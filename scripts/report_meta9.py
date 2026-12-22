"""Read-only summary report for trilevel_meta_v9 (trials, seeds, Val CE, GP ranking, params, vs meta8 HoF)."""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

from trilevel_v1.extopt import common as C, gp_smooth as G, meta9, run as R

ROOT = Path(__file__).resolve().parents[1]


def val_ce(seed_rec: dict | None):
    if not seed_rec:
        return None
    folds = seed_rec.get("folds") or []
    if len(folds) != 3 or any("validation_ce" not in f for f in folds):
        return None
    return float(np.average([f["validation_ce"] for f in folds], weights=[f["validation_rows"] for f in folds]))


def main():
    meta9.configure()
    from trilevel_v1.extopt import meta6 as B
    cfg = B.config()
    led = R.load_ledger(cfg)
    if not led:
        print("No meta9 ledger yet.")
        return
    trials = led["trials"]
    done = [t for t in trials if t["state"] == R.COMPLETE]
    n_auth = R.authorised(led)
    print(f"=== trilevel_meta_v9 SUMMARY: {len(done)}/{n_auth} authorized complete (total listed: {len(trials)}) ===")

    pts = [{"name": t["name"], "params": t["params"], "seeds": list((t.get("seeds") or {}).values())}
           for t in done if t.get("admissible")]
    gp = G.assess(pts, starts=20) if len(pts) >= 6 else None

    rows = []
    for t in done:
        tid = t["teacher_id"]
        sdict = t.get("seeds") or {}
        vces, sel_s, cols, pnls = [], [], [], []
        for s_str in sdict:
            sr = B.seed_result(cfg, tid, int(s_str))
            if sr:
                c = val_ce(sr)
                if c is not None:
                    vces.append(c)
                if sr.get("timing", {}).get("selection_s") is not None:
                    sel_s.append(sr["timing"]["selection_s"])
                if sr.get("selection", {}).get("columns") is not None:
                    cols.append(sr["selection"]["columns"])
                if sr.get("admissible"):
                    pnls.extend(f["val"]["pnl_usd"] for f in sr["folds"])
        g = gp["trials"].get(t["name"]) if gp else None
        rows.append((t, vces, sel_s, cols, pnls, g))

    rows.sort(key=lambda x: -(x[0]["Y"] if x[0]["Y"] is not None else -999))
    print(f"\n{'Name':<5} {'Src':<28} {'nS':>2} {'SQN':>7} {'GP':>12} {'ValCE':>6} {'PnL/m':>7} {'Cols':>5} {'Sel_s':>6} | Params (f, h_min, tau, W)")
    for t, vces, sel_s, cols, pnls, g in rows:
        src = f"{t.get('source_study', t['origin'])}/{t.get('source_trial', '')}".rstrip("/")
        if len(src) > 28:
            src = src.replace("trilevel_", "").replace("oracle_external_opt_", "extopt_")
        sdict = t.get("seeds") or {}
        p = t["params"]
        fstr = "unlim" if p.get("f") is None else f"{p['f']:.3g}"
        gstr = f"{g['mean']:+.3f} (#{g['rank']})" if g else "—"
        cstr = f"{np.mean(vces):.4f}" if vces else "—"
        pstr = f"{np.mean(pnls):+6.1f}" if pnls else "—"
        colstr = f"{np.mean(cols):5.0f}" if cols else "—"
        sstr = f"{np.mean(sel_s):5.0f}s" if sel_s else "—"
        seed_str = ", ".join(f"s{k}:{'inadm' if v is None else f'{v:+.2f}'}" for k, v in sdict.items())
        print(f"{t['name']:<5} {src:<28} {len(sdict):2d} {t['Y']:+7.3f} {gstr:>12} {cstr:>6} {pstr:>7} {colstr:>5} {sstr:>6} | f={fstr} h={p['h_min']} tau={p['tau']:.2e} W={p['W']} | [{seed_str}]")

    if done:
        adm = [t for t in done if t.get("admissible")]
        print(f"\nAdmissible: {len(adm)}/{len(done)} | Total seed runs: {sum(len(t.get('seeds') or {}) for t in done)}")
        if gp:
            print(f"GP seed_sd={gp.get('seed_sd', float('nan')):.3f} | signal_sd={gp.get('signal_sd', float('nan')):.3f}")


if __name__ == "__main__":
    main()
