"""Read-only summary report for a multi-task Stage-2 (`nets2_mt`) architecture search study."""
from __future__ import annotations

import argparse
import os
from collections import Counter
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

from trilevel_v1.extopt import common as C


def _describe(genome: dict) -> str:
    s = genome["stem"]
    if s["kind"] == "patch":
        st = f"p{s['patch']}"
    elif s["kind"] == "multiscale":
        st = f"ms{s['patches'][0]}+{s['patches'][1]}"
    else:
        st = "1m"
    d0 = int(genome["d"])
    blk_ds = [int(b.get("d", d0)) for b in genome["blocks"]]
    d_tag = f"d{d0}" if all(x == d0 for x in blk_ds) else ("d[" + "->".join(str(x) for x in blk_ds) + "]")
    bdesc = []
    for blk in genome["blocks"]:
        ms = "+".join(m["type"] for m in blk["mixers"])
        if len(blk["mixers"]) == 2:
            ms = f"({ms}:{blk.get('combine', 'sum')})"
        bdesc.append(ms)
    extras = []
    if int(genome.get("d_z", 128)) != 128:
        extras.append(f"z{genome['d_z']}")
    reg = genome.get("input_reg") or {}
    if reg.get("revin"):
        extras.append("RevIN")
    if float(reg.get("noise_std", 0.0)) > 0:
        extras.append(f"ns={reg['noise_std']}")
    dp = genome.get("dropout") or {}
    if float(dp.get("feat", 0.0)) > 0:
        extras.append(f"fd={dp['feat']}")
    if float(dp.get("drop_path", 0.0)) > 0:
        extras.append(f"dp={dp['drop_path']}")
    ex_s = (" {" + ",".join(extras) + "}") if extras else ""
    return f"W{genome['window']}/{st} {d_tag} [{', '.join(bdesc)}] -> {genome['readout']}{ex_s}"


def _fmt_tr(tr: dict) -> str:
    s = f"lr={tr['lr']} B={tr['batch']} wd={tr['weight_decay']}"
    if tr.get("ema_decay"):
        s += f" ema={tr['ema_decay']}"
    if tr.get("label_smoothing"):
        s += f" ls={tr['label_smoothing']}"
    if tr.get("beta2"):
        s += f" b2={tr['beta2']}"
    return s


def _best_ce(t: dict):
    for k in ("rung2_ce_drop", "rung1_ce_drop"):
        v = t.get(k)
        if v is not None and np.isfinite(v):
            return float(v)
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="Path to multi-task Stage-2 config JSON")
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
    hnames = led.get("head_names") or [h["name"] for h in cfg["source"]["heads"]]
    states = Counter(t.get("state") for t in ts)
    auth = sum(int(g["n"]) for g in led["budget"]["grants"])
    print(f"=== {cfg['protocol_version']} SUMMARY: {len(ts)}/{auth} authorized | states={dict(states)} ===")

    r2 = [t for t in ts if t.get("state") == "COMPLETE_RUNG2"]
    r1 = [t for t in ts if t.get("rung1_ce_drop") is not None]

    if r2:
        r2_sorted = sorted(
            r2,
            key=lambda t: (-(t.get("mean_3h_log_growth_dd_strict") or -999.0), -(t.get("rung2_ce_drop") or -999.0)),
        )
        h_hdr = " ".join(f"{hn[:7]:>7}" for hn in hnames)
        print(f"\n--- TOP RUNG 2 (promoted finalists, n={len(r2)}) ---")
        print(f"{'Name':<5} {'Src':<9} {'Mean3h':>8} {'Ens3h':>8} {h_hdr} {'CEdrop':>8} {'Adm':>5} {'Params':>8} {'VRAM':>5} | Architecture & Training")
        for t in r2_sorted[:a.top]:
            gm = t["candidate"]["genome"]
            tr = t["candidate"]["training"]
            m3 = t.get("mean_3h_log_growth_dd_strict", float("nan"))
            em3 = t.get("ensemble_mean_3h_log_growth_dd_strict")
            eok = bool(t.get("ensemble_admissible_all"))
            h_vals = []
            for hn in hnames:
                hd = (t.get("heads") or {}).get(hn) or {}
                v = hd.get("log_growth_dd_admissible")
                h_vals.append(f"{'—':>7}" if v is None else f"{v:+7.4f}")
            ced = t.get("rung2_ce_drop", float("nan"))
            adm = f"{t.get('admissible_pairs_count', 0)}/{t.get('admissible_pairs_total', 0)}"
            vram = t.get("peak_vram_gb")
            print(
                f"{t['name']:<5} {t['origin']:<9} {m3:+8.4f} "
                f"{'—' if (not eok or em3 is None) else f'{em3:+8.4f}':>8} "
                f"{' '.join(h_vals)} {ced*100:+7.2f}% {adm:>5} {t.get('n_params', 0):8d} "
                f"{'—' if vram is None else f'{vram:4.2f}G':>5} | "
                f"{_describe(gm)} | {_fmt_tr(tr)}"
            )

    if r1:
        r1_sorted = sorted(r1, key=lambda t: -(_best_ce(t) or -999.0))
        h_hdr = " ".join(f"{hn[:7]:>7}" for hn in hnames)
        print(f"\n--- TOP BY 3-HEAD CE DROP (Rung 1+2, n={len(r1)}) ---")
        print(f"{'Name':<5} {'State':<14} {'Src':<9} {'CEdrop':>8} {h_hdr} {'Params':>8} {'Wall':>6} | Architecture")
        for t in r1_sorted[:a.top]:
            gm = t["candidate"]["genome"]
            ced = _best_ce(t) or float("nan")
            hmap = t.get("rung2_ce_drop_by_head") or t.get("rung1_ce_drop_by_head") or {}
            h_vals = [f"{hmap[hn]*100:+6.2f}%" if hn in hmap else f"{'—':>7}" for hn in hnames]
            print(
                f"{t['name']:<5} {t.get('state', ''):<14} {t['origin']:<9} {ced*100:+7.2f}% "
                f"{' '.join(h_vals)} {t.get('n_params', 0):8d} {t.get('wall_s', 0.0):5.0f}s | {_describe(gm)}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
