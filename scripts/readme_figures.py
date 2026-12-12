"""Figures for README.md (docs/img/).

    python scripts/readme_figures.py stage1                      # from reports/meta5_pnl_v2/*.json
    python scripts/readme_figures.py features --start 2026-10-06 --end 2026-10-09
                                                                 # real promoted 1m bars (hlhist.bars.load_bars)
    python scripts/readme_figures.py features --synthetic        # no data/: labelled synthetic price path

The feature panels are computed with the project's own generators (trilevel_v1.featgen.indicators /
profiles), on one hand-picked illustrative configuration per family, not on the configuration chosen by any study.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = ROOT / "docs" / "img"
BLUE, INK, INK2, GRID, MUTED = "#257de0", "#191919", "#666666", "#e6e6e6", "#b3b3b3"


def _style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#cccccc")
    ax.tick_params(colors=INK2, labelsize=8)


def stage1() -> Path:
    meas = json.loads((ROOT / "reports/meta5_pnl_v2/measures.json").read_text(encoding="utf-8"))
    seeds = json.loads((ROOT / "reports/meta5_pnl_v2/seeds.json").read_text(encoding="utf-8"))
    trials = [(t["name"], t["m"]["trade_t"]["value"], t["m"]["trade_t"]["admissible"]) for t in meas["trials"]]
    adm = sorted([t for t in trials if t[2] and t[1] is not None], key=lambda t: -t[1])
    n_inadm = len(trials) - len(adm)
    checked = sorted([(k, v) for k, v in seeds.items() if isinstance(v, dict) and v.get("n") == 5 and not v.get("excluded")],
                     key=lambda kv: -kv[1]["mean_admissible"])

    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=200, gridspec_kw={"width_ratios": [2.2, 1]})
    x = np.arange(len(adm))
    cols = [BLUE if n == "t70" else MUTED for n, _, _ in adm]
    a.bar(x, [v for _, v, _ in adm], color=cols, width=0.8)
    a.axhline(0, color=INK2, lw=1)
    a.annotate("t70 (leader)", (0, adm[0][1]), xytext=(1.2, adm[0][1] - 0.05), fontsize=8, color=INK, va="bottom")
    a.set_xlim(-1, len(adm))
    a.set_xticks([0, len(adm) // 2, len(adm) - 1], ["best", "", "worst"])
    a.set_xlabel(f"{len(adm)} admissible Oracle configurations, ranked ({n_inadm} more had no closed trade in some fold)",
                 fontsize=8, color=INK2)
    a.set_ylabel("Student SQN after costs", fontsize=9, color=INK)
    a.set_title("Meta-study v5: every trial (seed 37)", fontsize=10, color=INK, loc="left")
    _style(a)

    for i, (name, v) in enumerate(checked):
        vals = [s["value"] for s in v["by_seed"].values() if s.get("value") is not None]
        jitter = np.linspace(-0.12, 0.12, len(vals))
        b.scatter(i + jitter, vals, s=22, color=INK2, alpha=0.55, lw=0, zorder=2)
        m = v["mean_admissible"]
        b.hlines(m, i - 0.3, i + 0.3, color=BLUE if name == "t70" else INK, lw=2.5, zorder=3)
        b.text(i + 0.33, m, f"{m:+.2f}", fontsize=8, color=INK, va="center")
    b.axhline(0, color=INK2, lw=1)
    b.set_xticks(range(len(checked)), [k for k, _ in checked])
    b.set_xlim(-0.5, len(checked) - 0.2)
    b.set_xlabel("top trials, re-trained on 5 Student seeds", fontsize=8, color=INK2)
    b.set_ylabel("Student SQN after costs", fontsize=9, color=INK)
    b.set_title("Seed check: dots = seeds, bar = mean", fontsize=10, color=INK, loc="left")
    _style(b)

    fig.text(0.01, 0.005, "SQN = t-statistic of per-trade log returns (mean / std x sqrt(trades)); validation folds "
             "Aug, Sep, Oct 2026; 1000 USDC account, taker fees. Source: reports/meta5_pnl_v2/.",
             fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    out = OUT / "stage1_sqn.png"
    fig.savefig(out, facecolor="white")
    return out


def _synthetic(n=4320, seed=37):
    rng = np.random.default_rng(seed)
    vol = np.empty(n)
    v = 4e-4
    for i in range(n):                                   # GARCH-like volatility clustering
        v = 0.97 * v + 0.03 * 4e-4 * (1 + 3 * (rng.random() < 0.01))
        vol[i] = v
    drift = np.repeat(rng.normal(0, 6e-5, n // 360 + 1), 360)[:n]
    c = 95000 * np.exp(np.cumsum(drift + vol * rng.standard_normal(n)))
    o = np.r_[c[0], c[:-1]]
    span = np.abs(rng.normal(0, 1, n)) * vol * c
    h, l = np.maximum(o, c) + span * 0.5, np.minimum(o, c) - span * 0.5
    volume = rng.lognormal(1.0, 0.6, n) * (1 + 40 * vol)
    t = np.datetime64("2026-01-05T00:00") + np.arange(n).astype("timedelta64[m]")
    return t, dict(open=o, high=h, low=l, close=c, volume=volume)


def _real(start, end):
    from hlhist.bars import load_bars
    b = load_bars(start, end, columns=["open", "high", "low", "close", "volume_btc"])
    t = b["minute_start"].to_numpy().astype("datetime64[m]")
    out = {k: b[k].to_numpy().astype(np.float64) for k in ("open", "high", "low", "close")}
    out["volume"] = b["volume_btc"].to_numpy().astype(np.float64)
    return t, out


def features(start=None, end=None, synthetic=False) -> Path:
    from trilevel_v1.featgen import indicators, profiles

    t, cols = _synthetic() if synthetic else _real(start, end)
    specs = [
        ("MA", dict(ma_type="EMA", ma_period=240, source="close"), 0, "MA distance\nlog(close / EMA 240)"),
        ("BB", dict(ma_type="SMA", ma_period=120, ma_source="close", std_ma_type="SMA", std_ma_period=120,
                    std_source="close"), 0, "Bollinger z\n(SMA 120, std units)"),
        ("ADX", dict(ma_type_atr="RMA", atr_period=60, ma_type_posDM="RMA", posDM_period=60, ma_type_negDM="RMA",
                     negDM_period=60, ma_type_adx="RMA", adx_period=60), 0, "ADX 60\n(trend strength, 0-100)"),
        ("STOCH", dict(fastK_period=240, slowK_ma_type="SMA", slowK_period=15, slowD_ma_type="SMA", slowD_period=30),
         0, "Stochastic K - D\n(240 min, points)"),
        ("MACD", dict(fast_ma_type="EMA", fast_period=60, fast_source="close", slow_ma_type="EMA", slow_period=240,
                      slow_source="close", signal_ma_type="EMA", signal_period=45), 0,
         "MACD histogram\n(EMA 60 / 240 / 45,\nfraction of price)"),
    ]
    panels = []
    for fam, p, col, label in specs:
        if fam == "VP":
            g = profiles.VolumeProfile(p)
            y = g.run(cols)[:, g.outputs.index(col)]
        else:
            y = indicators.make(fam, p).run(cols)[:, col]
        panels.append((label, y))

    warm = 720                                                     # hide the generators' first 12 hours
    sl = slice(warm, None)
    fig, axes = plt.subplots(len(panels) + 1, 1, figsize=(11, 1.55 * (len(panels) + 1) + 0.6), dpi=200, sharex=True,
                             gridspec_kw={"height_ratios": [2.2] + [1] * len(panels)})
    axes[0].plot(t[sl], cols["close"][sl], color=INK, lw=0.9)
    axes[0].set_ylabel("BTC-PERP close\n(USD, 1 min)", fontsize=8, color=INK)
    for ax, (label, y) in zip(axes[1:], panels):
        ax.plot(t[sl], y[sl], color=BLUE, lw=0.9)
        ax.set_ylabel(label, fontsize=7.5, color=INK, rotation=0, ha="right", va="center")
        if np.nanmin(y[sl]) < 0 < np.nanmax(y[sl]):
            ax.axhline(0, color=INK2, lw=0.7)
    for ax in axes:
        _style(ax)
    title = "Feature generators on 1-minute candles"
    if synthetic:
        title += " - SYNTHETIC price path (illustration only, not market data)"
    axes[0].set_title(title, fontsize=10, color=INK, loc="left")
    fig.text(0.01, 0.005, "Computed with trilevel_v1.featgen (causal, stateful). One illustrative configuration per "
             "family; studies search over the type, period and source of every stage.", fontsize=7, color=INK2)
    fig.align_ylabels(axes)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    out = OUT / "feature_generators.png"
    fig.savefig(out, facecolor="white")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["stage1", "features", "all"])
    ap.add_argument("--start")
    ap.add_argument("--end")
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.what in ("stage1", "all"):
        print(stage1())
    if a.what in ("features", "all"):
        if not a.synthetic and not (a.start and a.end):
            ap.error("features needs --start and --end (real bars) or --synthetic")
        print(features(a.start, a.end, a.synthetic))


if __name__ == "__main__":
    main()
