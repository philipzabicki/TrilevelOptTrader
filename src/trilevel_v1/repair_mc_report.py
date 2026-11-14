"""Small figures / tables of the gap repair report (reports/market_gap_repair_mc_20261114.md, reports/metric_comparison/).
Observations blue, simulations orange with a hatch (identity never by colour alone)."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl

from . import base25mc as bm
from . import base_features as bf
from . import repair_mc as rm

REPO = bf.REPO
OUT = REPO / "reports" / "metric_comparison"
OBS, SYN, THIRD = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED = "#0b0b0b", "#52514e"
UTC = timezone.utc


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.grid": True, "grid.color": "#e6e5e1", "grid.linewidth": 0.6,
                         "axes.spines.top": False, "axes.spines.right": False})
    return plt


def candles(ax, axv, o, h, l, c, v, syn, x0=0):
    x = np.arange(o.size) + x0
    for flag, col, hatch, lab in ((False, OBS, None, "observed"), (True, SYN, "////", "synthetic (repair)")):
        m = syn == flag
        if not m.any():
            continue
        ax.vlines(x[m], l[m], h[m], color=col, linewidth=1.0)
        lo, hi = np.minimum(o, c)[m], np.maximum(o, c)[m]
        hgt = np.maximum(hi - lo, (h.max() - l.min()) * 0.002)
        ax.bar(x[m], hgt, bottom=lo, width=0.7, color=col if not flag else "white", edgecolor=col, hatch=hatch,
               linewidth=0.8, label=lab)
        axv.bar(x[m], v[m], width=0.7, color=col if not flag else "white", edgecolor=col, hatch=hatch, linewidth=0.8)
    ax.set_ylabel("price (USD)")
    axv.set_ylabel("volume (BTC)")
    ax.legend(loc="upper left", frameon=False)


def _window(view: pl.DataFrame, s: int, e: int, ctx: int):
    lo, hi = max(0, s - ctx), min(view.height, e + ctx)
    w = view.slice(lo, hi - lo)
    arr = {k: w[k].cast(pl.Float64).to_numpy() for k in ("open", "high", "low", "close", "volume_btc")}
    return arr, (w["origin"] == "synthetic").to_numpy(), w["minute_start"].to_list(), lo


def gap_figure(view, g, title, path, ctx=30):
    plt = _plt()
    arr, syn, ts, lo = _window(view, g["start_row"], g["end_row"], ctx)
    fig, (ax, axv) = plt.subplots(2, 1, figsize=(9, 4.6), sharex=True, gridspec_kw={"height_ratios": [3, 1]},
                                  constrained_layout=True)
    candles(ax, axv, arr["open"], arr["high"], arr["low"], arr["close"], arr["volume_btc"], syn)
    ticks = np.linspace(0, len(ts) - 1, 6).astype(int)
    axv.set_xticks(ticks, [ts[i].strftime("%m-%d %H:%M") for i in ticks])
    ax.set_title(title, loc="left", color=INK)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def hidden_examples(a, cfg, plan, path, seed=37):
    """Three masked fragments (the first 15-, 42- and 5-minute ones of the frozen plan): true path vs MC repair."""
    plt = _plt()
    picks = []
    for L in (42, 15, 5):
        picks.append(next(f for f in plan["fragments"] if f["length"] == L))
    hid = np.zeros(a["ms"].size, bool)
    only = []
    for f in plan["fragments"]:
        hid[f["start_row"]:f["end_row"]] = True
        only.append((f["start_row"], f["end_row"]))
    r, _ = rm.repair(a, cfg, seed, hidden=hid, only=only)
    fig, axs = plt.subplots(2, 3, figsize=(12, 5), gridspec_kw={"height_ratios": [3, 1]}, constrained_layout=True)
    for j, f in enumerate(picks):
        s, e = f["start_row"], f["end_row"]
        lo, hi = s - 10, e + 10
        x = np.arange(hi - lo)
        ax, axv = axs[0, j], axs[1, j]
        ax.plot(x, a["close"][lo:hi], color=OBS, linewidth=2, label="true close (masked inside)")
        m = np.zeros(hi - lo, bool)
        m[s - lo:e - lo] = True
        ax.plot(x[m], r["close"][lo:hi][m], color=SYN, linewidth=2, linestyle="--", marker="o", markersize=3,
                label="MC repair close")
        ax.fill_between(x[m], r["low"][lo:hi][m], r["high"][lo:hi][m], color=SYN, alpha=0.15, hatch="///",
                        edgecolor=SYN, label="MC high-low")
        ax.fill_between(x[m], a["low"][lo:hi][m], a["high"][lo:hi][m], color=OBS, alpha=0.12, label="true high-low")
        ax.set_title(f"{f['length']}-min fragment {f['start'][:16]}", loc="left", fontsize=9)
        axv.bar(x[m] - 0.18, a["volume_btc"][lo:hi][m], width=0.36, color=OBS, label="true volume")
        axv.bar(x[m] + 0.18, r["volume_btc"][lo:hi][m], width=0.36, color="white", edgecolor=SYN, hatch="////",
                label="MC volume")
        if j == 0:
            ax.legend(frameon=False, fontsize=7, loc="best")
            axv.legend(frameon=False, fontsize=7)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def midnight_illustration(a, cfg, path, seed=37) -> dict:
    """No real gap crosses UTC midnight: illustration only (not part of the 100-fragment check) - the first
    development midnight after the 30-day calibration prefix whose window [23:40, 00:22) and +-60 min are fully
    observed is masked as a 42-minute gap (23:40 .. 00:21) and repaired with the same code; true vs repaired."""
    plt = _plt()
    W = int(cfg["calibration"]["window_minutes"])
    ms0 = int(a["ms"][0] // bf.NS_MIN)
    first_mid = (ms0 // 1440 + 1) * 1440 - ms0
    s = None
    for m in range(first_mid, a["ms"].size, 1440):
        st = m - 20
        if st - 60 >= W and np.all(a["obs"][st - 60:st + 42 + 60]):
            s = st
            break
    hid = np.zeros(a["ms"].size, bool)
    hid[s:s + 42] = True
    r, _ = rm.repair(a, cfg, seed, hidden=hid, only=[(s, s + 42)])
    lo, hi = s - 30, s + 42 + 30
    o, h, l, c, v = (r[k][lo:hi] for k in ("open", "high", "low", "close", "volume_btc"))
    syn = hid[lo:hi]
    fig, axs = plt.subplots(2, 2, figsize=(12, 4.8), sharex=True, gridspec_kw={"height_ratios": [3, 1]},
                            constrained_layout=True)
    candles(axs[0, 0], axs[1, 0], *(a[k][lo:hi] for k in ("open", "high", "low", "close", "volume_btc")),
            np.zeros(hi - lo, bool))
    axs[0, 0].set_title("true observed candles", loc="left")
    candles(axs[0, 1], axs[1, 1], o, h, l, c, v, syn)
    axs[0, 1].set_title("23:40-00:21 masked and repaired (illustration)", loc="left")
    for ax in axs[0]:
        ax.axvline(30 + 20 - 0.5, color=MUTED, linewidth=1, linestyle=":")
    tlabels = [datetime.fromtimestamp(a["ms"][lo + i] / 1e9, UTC).strftime("%H:%M") for i in range(0, hi - lo, 20)]
    for ax in axs[1]:
        ax.set_xticks(range(0, hi - lo, 20), tlabels)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return {"start": rm.gap_iso(int(a["ms"][s])), "rows": 42, "note": "illustration, no real gap crosses midnight"}


def availability_figure(chk, path):
    plt = _plt()
    av = chk["availability_by_day"]
    d = [datetime.fromisoformat(x) for x in av["day"]]
    fig, ax = plt.subplots(figsize=(9, 3), constrained_layout=True)
    ax.plot(d, np.array(av["old1d"]) * 100, color=OBS, linewidth=1.5, label="base-2.0 (null after a gap minute)")
    ax.plot(d, np.array(av["new1d"]) * 100, color=SYN, linewidth=2, linestyle="--", label="base-2.1-mc (repaired)")
    ax.set_ylabel("rows with 1D candle feature (%)")
    ax.set_ylim(-3, 103)
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("Availability of htf_*_1d per day (development)", loc="left")
    fig.savefig(path, dpi=130)
    plt.close(fig)


def hidden_error_figure(tab: pl.DataFrame, path):
    plt = _plt()
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.4), constrained_layout=True)
    Ls = sorted(tab["length"].unique().to_list())
    for ax, (col, lab) in zip(axs, (("abs_log_err_close", "|ln C_rep / C_true| (mean in fragment)"),
                                    ("abs_log_err_range", "|ln(1+range) error|"),
                                    ("abs_log_err_volume", "|ln V_rep / V_true|"))):
        for k, (vn, cl) in enumerate((("mc", SYN), ("constant", OBS), ("linear", THIRD))):
            cname = f"{vn}_{col}"
            if cname not in tab.columns:
                continue
            med = [float(tab.filter(pl.col("length") == L)[cname].median()) for L in Ls]
            q1 = [float(tab.filter(pl.col("length") == L)[cname].quantile(0.25)) for L in Ls]
            q3 = [float(tab.filter(pl.col("length") == L)[cname].quantile(0.75)) for L in Ls]
            x = np.arange(len(Ls)) + (k - 1) * 0.22
            ax.errorbar(x, med, yerr=[np.subtract(med, q1), np.subtract(q3, med)], fmt="o", color=cl, markersize=5,
                        capsize=2, label={"mc": "MC repair", "constant": "constant price", "linear": "linear bridge"}[vn])
        ax.set_xticks(np.arange(len(Ls)), [f"{L} min" for L in Ls])
        ax.set_title(lab, loc="left", fontsize=9)
    axs[0].legend(frameon=False, fontsize=8)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def run(seed: int = 37, log=print) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = rm.load_config()
    d = rm.view_dir(seed, cfg)
    view, man = rm.load_view(seed, cfg)
    gaps = json.loads((d / "gaps.json").read_text())["gaps"]
    chk = json.loads((d / "checks.json").read_text())
    stream = json.loads((d / "stream_check.json").read_text())
    bchk = json.loads((bm.out_dir(seed) / "checks.json").read_text())
    hroot = rm.out_root(cfg) / "hidden_check"
    hid = json.loads((hroot / f"hidden_seed{seed}.json").read_text())
    plan = json.loads((hroot / "plan.json").read_text())
    tab = pl.read_csv(hroot / "fragments.csv")
    out = {"figures": {}}
    big = max(gaps, key=lambda g: g["rows"])
    gap_figure(view, big, f"Largest gap: {big['rows']} min from {big['start'][:16]} UTC", OUT / "repair_gap_largest.png")
    single = next(g for g in gaps if g["rows"] == 1)
    gap_figure(view, single, f"Single-minute gap {single['start'][:16]} UTC", OUT / "repair_gap_single.png", ctx=15)
    mid = [g for g in gaps if g["start"][:10] != g["end_exclusive"][:10] and not g["end_exclusive"].endswith("00:00:00Z")]
    if not mid:
        mid = [g for g in gaps if g["end_exclusive"].endswith("T00:00:00Z") or g["start"].endswith("T00:00:00Z")]
    out["midnight_gap"] = mid[0]["gap_id"] if mid else None
    df, _ = rm.load_source(cfg)
    a = rm.arrays(df)
    if mid:
        gap_figure(view, mid[0], f"Gap at the UTC midnight boundary {mid[0]['start'][:16]} ({mid[0]['rows']} min)",
                   OUT / "repair_gap_midnight.png", ctx=20)
    else:
        out["midnight_illustration"] = midnight_illustration(a, cfg, OUT / "repair_gap_midnight.png", seed)
    hidden_examples(a, cfg, plan, OUT / "repair_hidden_examples.png", seed)
    availability_figure(bchk, OUT / "repair_availability_1d.png")
    hidden_error_figure(tab, OUT / "repair_hidden_errors.png")
    # small tables
    gl = pl.DataFrame([{k: g.get(k) for k in ("gap_id", "rows", "anchor_kind", "calibration_kind", "available_at",
                                              "left_anchor_close", "right_anchor_open", "bridge_correction_total",
                                              "donor_ring_max", "volume_map_fallbacks")} for g in gaps])
    gl.write_csv(OUT / "repair_gaps.csv")
    dev_end = bf.utc(cfg["source"]["development_end"])
    lens = np.array([g["rows"] for g in gaps])
    dev = np.array([bf.utc(g["start"]) < dev_end for g in gaps])
    out["inventory"] = {
        "full": {"gap_minutes": int(lens.sum()), "runs": int(lens.size), "max": int(lens.max()),
                 "length_hist": {int(k): int(v) for k, v in zip(*np.unique(lens, return_counts=True))}},
        "development": {"gap_minutes": int(lens[dev].sum()), "runs": int(dev.sum()), "max": int(lens[dev].max()),
                        "length_hist": {int(k): int(v) for k, v in zip(*np.unique(lens[dev], return_counts=True))}},
        "gap_kinds": view.filter(pl.col("origin") == "synthetic").group_by("original_gap_kind").len()
        .sort("original_gap_kind").rows()}
    nt = bchk["null_table"]["columns"]
    old = bchk["vs_base_2_0"]["old_null_table"]
    rows = [{"column": c, "null_base_2_0": old[c], "null_base_2_1_mc": nt[c]["null"],
             "initial_partial_bucket": nt[c].get("initial_partial_bucket", 0),
             "first_row": nt[c].get("first_row_no_previous_minute", 0), "other": nt[c]["other"],
             "null_in_available_rows": nt[c]["null_in_available_rows"]} for c in bm.FEATURES]
    pl.DataFrame(rows).write_csv(OUT / "repair_null_table.csv")
    out["null_rows"] = rows
    out["hidden"] = hid
    out["checks"] = {"view": chk, "stream": {k: stream[k] for k in ("ok", "stream_s", "restarts", "prefix_invariance")},
                     "base_ok": bchk["ok"]}
    from hlhist.io import atomic_write_json
    atomic_write_json(out, OUT / "repair_summary.json")
    log("repair report figures / tables written")
    return out
