"""Read-only summary report for a Stage-2 (`nets2`) architecture search study."""
from __future__ import annotations

import argparse
import os
from collections import Counter
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

from trilevel_v1.extopt import common as C


def _describe(genome: dict) -> str:
    st = f"p{genome['stem']['patch']}" if genome["stem"]["kind"] == "patch" else "1m"
    bdesc = []
    for blk in genome["blocks"]:
        ms = "+".join(m["type"] for m in blk["mixers"])
        if len(blk["mixers"]) == 2:
            ms = f"({ms}:{blk.get('combine', 'sum')})"
        bdesc.append(ms)
    return f"W{genome['window']}/{st} d{genome['d']} [{', '.join(bdesc)}] -> {genome['readout']}"


def _best_ce(t: dict):
    for k in ("rung2_ce_drop", "rung1_ce_drop", "fold1_ce_drop"):
        v = t.get(k)
        if v is not None and np.isfinite(v):
            return float(v)
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="Path to Stage-2 config JSON")
    ap.add_argument("--top", type=int, default=15)
    a = ap.parse_args(argv)

    cfg_path = C.ROOT / a.config if not Path(a.config).is_absolute() else Path(a.config)
    cfg = C.jread(cfg_path)
    if cfg is None:
        raise SystemExit(f"missing config: {cfg_path}")
    r = cfg["run"]
    rdir = C.ROOT / r["root"] / r["run_label"]
    led = C.jread(rdir / "trials.json")
    if led is None:
        print(f"Study {cfg['protocol_version']} has not started yet ({C.rel(rdir)}).")
        return 0

    ts = led["trials"]
    states = Counter(t.get("state") for t in ts)
    auth = sum(int(g["n"]) for g in led["budget"]["grants"])
    print(f"=== {cfg['protocol_version']} SUMMARY: {len(ts)}/{auth} authorized | states={dict(states)} ===")

    r2 = [t for t in ts if t.get("state") == "COMPLETE_RUNG2"]
    r1 = [t for t in ts if t.get("rung1_ce_drop") is not None]

    if r2:
        r2_sorted = sorted(r2, key=lambda t: (-(t.get("sqn_mean_strict") or -999.0), -(t.get("rung2_ce_drop") or -999.0)))
        print(f"\n--- TOP RUNG 2 (promoted finalists, n={len(r2)}) ---")
        print(f"{'Name':<5} {'Src':<10} {'SQN(6s)':>8} {'EnsSQN':>8} {'PnL/m':>7} {'CEdrop':>8} {'Params':>8} {'VRAM':>5} | Architecture & Training")
        for t in r2_sorted[:a.top]:
            gm = t["candidate"]["genome"]
            tr = t["candidate"]["training"]
            sqn = t.get("sqn_mean_strict", float("nan"))
            esqn = t.get("ensemble_sqn")
            pnl = t.get("pnl_mean_admissible")
            ced = t.get("rung2_ce_drop", float("nan"))
            vram = t.get("peak_vram_gb")
            print(
                f"{t['name']:<5} {t['origin']:<10} {sqn:+8.3f} "
                f"{'—' if esqn is None else f'{esqn:+8.3f}':>8} "
                f"{'—' if pnl is None else f'{pnl:+7.1f}':>7} "
                f"{ced*100:+7.2f}% {t.get('n_params', 0):8d} "
                f"{'—' if vram is None else f'{vram:4.2f}G':>5} | "
                f"{_describe(gm)} | lr={tr['lr']} B={tr['batch']} wd={tr['weight_decay']}"
            )

    if r1:
        r1_sorted = sorted(r1, key=lambda t: -(_best_ce(t) or -999.0))
        print(f"\n--- TOP BY CE DROP (Rung 1+2, n={len(r1)}) ---")
        print(f"{'Name':<5} {'State':<14} {'Src':<10} {'CEdrop':>8} {'F1drop':>8} {'Params':>8} {'Wall':>6} | Architecture")
        for t in r1_sorted[:a.top]:
            gm = t["candidate"]["genome"]
            ced = _best_ce(t)
            f1d = t.get("fold1_ce_drop", float("nan"))
            print(
                f"{t['name']:<5} {t['state']:<14} {t['origin']:<10} {ced*100:+7.2f}% {f1d*100:+7.2f}% "
                f"{t.get('n_params', 0):8d} {t.get('wall_s', 0):5.0f}s | {_describe(gm)}"
            )

    fam_drops: dict[str, list[float]] = {}
    for t in r1:
        ced = _best_ce(t)
        if ced is None:
            continue
        mix_types = sorted({m["type"] for b in t["candidate"]["genome"]["blocks"] for m in b["mixers"]})
        key = "+".join(mix_types) if len(mix_types) <= 2 else "multi(3+)"
        fam_drops.setdefault(key, []).append(ced)
    if fam_drops:
        print("\n--- CE DROP BY MIXER FAMILY ---")
        for k, vs in sorted(fam_drops.items(), key=lambda kv: -float(np.mean(kv[1])))[:12]:
            print(f"  {k:<20} n={len(vs):3d} | mean={100*np.mean(vs):+6.2f}% | best={100*np.max(vs):+6.2f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
