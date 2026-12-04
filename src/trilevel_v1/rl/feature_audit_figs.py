"""Figures and per-feature summary of the input audit (reports/rl_feature_audit_v1), from the tables written by
trilevel_v1.rl.feature_audit. Needs matplotlib (main checkout .venv); reads only development rows (< 2026-08-01).

    python -m trilevel_v1.rl.feature_audit_figs
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

WT = Path(__file__).resolve().parents[3]
OUT = WT / "reports" / "rl_feature_audit_v1"
FEAT = WT / "data" / "rl" / "features2"
MLP6 = WT.parent / "TrilevelOptTrader-mlp6"
SCALER = MLP6 / "data/rl/runs/tcn_oracle_v2/scalers/train_before_july.json"
# reference palette (dataviz skill, light mode)
C = {"blue": "#257de0", "orange": "#f47230", "aqua": "#00b894", "text": "#191919", "text2": "#666666",
     "grid": "#e6e6e6", "mid": "#efefef", "red": "#ec4647"}
FAM_C = {"BASE25": C["blue"], "t221": C["orange"], "t68": C["aqua"]}
SEQ = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("div", ["#1757ac", "#84b9f3", C["mid"], "#f5a3a3", "#b8292a"])
TH = {"missing": 0.001, "z10": 1e-4, "tail": 0.5, "sdr": 3.0, "med": 0.5, "iqr": (0.5, 2.0), "ks": 0.2}
plt.rcParams.update({"font.size": 8, "axes.edgecolor": C["text2"], "axes.labelcolor": C["text"],
                     "xtick.color": C["text2"], "ytick.color": C["text2"], "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": C["grid"], "grid.linewidth": 0.6})


def _style(ax):
    ax.set_axisbelow(True)


def summary() -> pl.DataFrame:
    t = pl.read_parquet(OUT / "feature_period_stats.parquet")
    inv = pl.read_csv(OUT / "inventory.csv").select("j", "feature", "family", "generator")
    tr = t.filter(pl.col("period") == "train")
    ju = t.filter(pl.col("period") == "july").select(
        "feature", pl.col("share_nan").alias("july_share_nan"), pl.col("median").alias("july_median"),
        pl.col("iqr").alias("july_iqr"), pl.col("z_n_abs_gt5").alias("july_z_n_gt5"),
        pl.col("z_n_abs_gt10").alias("july_z_n_gt10"), pl.col("z_p50").alias("july_z_median"),
        pl.col("change_share").alias("july_change_share"))
    ks = pl.read_csv(OUT / "ks_july.csv").select("feature", "ks_july_vs_train")
    lead = pl.read_csv(OUT / "leading_missing.csv")
    s = (inv.join(tr.select("feature", "n_unique", "top_value_share", "share_nan", "share_zero", "min", "max", "std",
                            "median", "iqr", "tail_ss_share", "sd_over_robust", "change_share", "longest_const_run",
                            "z_share_imputed", "z_min", "z_max", "z_n_abs_gt5", "z_n_abs_gt10", "z_share_abs_gt10"),
                  on="feature")
         .join(ju, on="feature").join(ks, on="feature").join(lead, on="feature"))
    s = s.with_columns(
        ((pl.col("july_median") - pl.col("median")) / pl.col("iqr")).alias("july_median_shift_iqr"),
        (pl.col("july_iqr") / pl.col("iqr")).alias("july_iqr_ratio"),
        (pl.col("july_change_share") / pl.col("change_share")).alias("july_change_ratio"))
    s = s.with_columns(
        (pl.max_horizontal("share_nan", "july_share_nan") > TH["missing"]).alias("flag_missing"),
        (pl.max_horizontal("share_nan", "july_share_nan") > 0).alias("flag_any_missing_after_warmup"),
        ((pl.col("top_value_share") >= 0.99) | (pl.col("n_unique") <= 10)).alias("flag_near_constant"),
        (pl.col("z_share_abs_gt10") >= TH["z10"]).alias("flag_extreme_z"),
        ((pl.col("tail_ss_share") >= TH["tail"]) | (pl.col("sd_over_robust") >= TH["sdr"])).alias("flag_spike_sd"),
        ((pl.col("july_median_shift_iqr").abs() > TH["med"]) | (pl.col("july_iqr_ratio") < TH["iqr"][0])
         | (pl.col("july_iqr_ratio") > TH["iqr"][1]) | (pl.col("ks_july_vs_train") > TH["ks"])).alias("flag_drift_july"))
    s = s.sort("j")
    s.write_csv(OUT / "feature_summary.csv")
    return s


def load_cols(names: list[str]):
    meta = json.loads((FEAT / "meta.json").read_text(encoding="utf-8"))
    n = int(meta["dev_rows"])
    idx = [meta["columns"].index(x) for x in names]
    with np.load(FEAT / "features.npz") as z:
        X = z["X"]
        sub = np.array(X[:n][:, idx])
        minute = np.array(z["minute_start_ns"][:n])
        del X
    return sub, minute, idx


def fig_missing(names: list[str]):
    d = np.load(OUT / "missing_by_day.npz")
    share, days, cols = d["share"], d["day_start"], list(d["names"])
    rp = [i for i, c in enumerate(cols) if c.endswith("center_dist")]
    fig, (a0, a1) = plt.subplots(2, 1, figsize=(11, 7.2), gridspec_kw={"height_ratios": [1, 4]}, sharex=True)
    cnt = (share > 0).sum(1)
    a0.plot(np.arange(len(days)), cnt, color=C["blue"], lw=1.5)
    a0.set_ylabel("features with\nany NaN that day")
    a0.set_title("Missing values by UTC day, development rows 2025-03-22 .. 2026-07-31 (warm-up = first 30 days)",
                 loc="left", color=C["text"])
    a0.axvline(30, color=C["text2"], lw=0.8, ls="--")
    _style(a0)
    im = a1.imshow(share[:, rp].T, aspect="auto", cmap=SEQ, vmin=0, vmax=max(0.02, float(share[30:, rp].max())),
                   interpolation="nearest")
    a1.set_yticks(range(len(rp)))
    a1.set_yticklabels([cols[i].replace("_center_dist", "_cd") for i in rp], fontsize=6)
    a1.grid(False)
    for x in (30, int(np.flatnonzero(np.char.startswith(days.astype(str), "2026-07-01"))[0])):
        a1.axvline(x - 0.5, color=C["text2"], lw=0.8, ls="--")
    tk = [i for i, s in enumerate(days) if str(s).endswith("-01 00:00") or (i == 0)]
    tk = [i for i in range(len(days)) if str(days[i])[8:10] == "01"]
    a1.set_xticks(tk)
    a1.set_xticklabels([str(days[i])[:7] for i in tk], rotation=45, ha="right")
    a1.set_xlabel("UTC day (dashed: end of warm-up, start of July validation)")
    cb = fig.colorbar(im, ax=a1, fraction=0.02, pad=0.01)
    cb.set_label("share of minutes NaN")
    a1.set_title("The 24 RP *_center_dist columns: the only columns with NaN after the warm-up", loc="left",
                 color=C["text"])
    fig.tight_layout()
    fig.savefig(OUT / "fig_missing_by_day.png", dpi=150)
    plt.close(fig)


def fig_distributions(names: list[str]):
    s = json.loads(SCALER.read_text(encoding="utf-8"))
    X, minute, idx = load_cols(names)
    med, mu, sc = (np.asarray(s[k])[idx] for k in ("median", "mean", "scale"))
    tr = slice(43200, 670391)
    ju = slice(670391, 715031)
    fig, axs = plt.subplots(len(names), 2, figsize=(11, 2.15 * len(names)))
    for k, name in enumerate(names):
        x = X[:, k]
        xf = np.where(np.isfinite(x), x, np.nan)
        z = ((np.where(np.isnan(xf), med[k], xf) - mu[k]) / sc[k]).astype(np.float32)
        for ax, v, lab in ((axs[k, 0], xf, "raw"), (axs[k, 1], z, "z (stored scaler)")):
            a, b = v[tr], v[ju]
            a, b = a[np.isfinite(a)], b[np.isfinite(b)]
            lo, hi = np.nanmin(np.r_[a, b]), np.nanmax(np.r_[a, b])
            bins = np.linspace(lo, hi, 120) if hi > lo else 10
            ax.hist(a, bins=bins, density=True, color=C["blue"], alpha=0.55, label="training (to 2026-06-30)")
            ax.hist(b, bins=bins, density=True, histtype="step", color=C["orange"], lw=1.4, label="July 2026")
            ax.set_yscale("log")
            _style(ax)
            if lab.startswith("z"):
                for th in (-10, -5, 5, 10):
                    if lo <= th <= hi:
                        ax.axvline(th, color=C["text2"], lw=0.7, ls=":")
                imp = (~np.isfinite(x[tr])).mean()
                ax.set_title(f"{lab}   |z|>5 train {int((np.abs(z[tr]) > 5).sum())}, |z|>10 train "
                             f"{int((np.abs(z[tr]) > 10).sum())}, imputed {imp:.3%}", loc="left", fontsize=7)
            else:
                ax.set_title(f"{name}  ({lab})", loc="left", fontsize=7, color=C["text"])
        if k == 0:
            axs[k, 0].legend(fontsize=7, frameon=False)
    fig.suptitle("Before / after the production scaler (density, log scale): the most suspicious features",
                 x=0.01, ha="left", color=C["text"])
    fig.tight_layout()
    fig.savefig(OUT / "fig_distributions_before_after.png", dpi=150)
    plt.close(fig)


def fig_corr():
    d = np.load(OUT / "corr_train_sample.npz")
    r = d["spearman_raw"]
    names = list(d["names"])
    inv = pl.read_csv(OUT / "inventory.csv")
    fam = dict(zip(inv["feature"], inv["family"]))
    gen = dict(zip(inv["feature"], inv["generator"]))
    order_f = {"BASE25": 0, "t221": 1, "t68": 2}
    order = sorted(range(len(names)), key=lambda i: (order_f[fam[names[i]]], i))
    rr = r[np.ix_(order, order)]
    fig, ax = plt.subplots(figsize=(9.5, 8.6))
    im = ax.imshow(rr, cmap=DIV, vmin=-1, vmax=1, interpolation="nearest")
    ax.grid(False)
    fs = [fam[names[i]] for i in order]
    gs = [gen[names[i]] for i in order]
    edges, labs = [0], []
    for i in range(1, len(order) + 1):
        if i == len(order) or (fs[i], gs[i]) != (fs[i - 1], gs[i - 1]):
            labs.append((edges[-1], i, fs[i - 1], gs[i - 1]))
            edges.append(i)
    for a, b, f, g in labs:
        ax.axhline(b - 0.5, color="white", lw=0.4)
        ax.axvline(b - 0.5, color="white", lw=0.4)
    for i in range(1, len(order)):
        if fs[i] != fs[i - 1]:
            ax.axhline(i - 0.5, color=C["text"], lw=1.2)
            ax.axvline(i - 0.5, color=C["text"], lw=1.2)
    ax.set_yticks([(a + b - 1) / 2 for a, b, _, _ in labs])
    ax.set_yticklabels([(g if g == "BASE25" else f"{f} {g}") if b - a >= 8 else "" for a, b, f, g in labs], fontsize=6)
    ax.set_xticks([(a + b - 1) / 2 for a, b, _, _ in labs])
    ax.set_xticklabels([g if b - a >= 8 else "" for a, b, _, g in labs], fontsize=6, rotation=90)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.01)
    cb.set_label("Spearman (raw, pairwise complete)")
    ax.set_title("Correlation of the 354 inputs on 200 000 training rows (seed 37), ordered BASE25 | t221 | t68,\n"
                 "then generator block (white lines; blocks < 8 columns unlabelled: ADX, MACD, CHAIKIN, KC, BB, STOCH, MA)", loc="left", color=C["text"], fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig_corr_by_family.png", dpi=150)
    plt.close(fig)


def fig_drift(names: list[str]):
    t = pl.read_parquet(OUT / "feature_period_stats.parquet")
    s = json.loads(SCALER.read_text(encoding="utf-8"))
    cols = s["columns"]
    per = sorted(p for p in t["period"].unique().to_list() if p.startswith("train_")) + ["july"]
    lab = [p.replace("train_", "") for p in per[:-1]] + ["2026-07\n(July)"]
    n = len(names)
    ncol = 2
    nrow = (n + 1) // 2
    fig, axs = plt.subplots(nrow, ncol, figsize=(11, 2.0 * nrow), sharex=True)
    for k, name in enumerate(names):
        ax = axs.flat[k]
        j = cols.index(name)
        mu, sc = s["mean"][j], s["scale"][j]
        d = t.filter(pl.col("feature") == name).select("period", "p25", "median", "p75", "p1", "p99")
        d = {r["period"]: r for r in d.iter_rows(named=True)}
        z = lambda v: (v - mu) / sc  # noqa: E731
        x = np.arange(len(per))
        m = np.array([z(d[p]["median"]) for p in per])
        q1 = np.array([z(d[p]["p25"]) for p in per])
        q3 = np.array([z(d[p]["p75"]) for p in per])
        p1 = np.array([z(d[p]["p1"]) for p in per])
        p99 = np.array([z(d[p]["p99"]) for p in per])
        ax.fill_between(x, p1, p99, color=C["blue"], alpha=0.12, lw=0, label="p1..p99")
        ax.fill_between(x, q1, q3, color=C["blue"], alpha=0.35, lw=0, label="IQR")
        ax.plot(x, m, color=C["blue"], lw=2, marker="o", ms=3.5, label="median")
        ax.axvspan(len(per) - 1.5, len(per) - 0.5, color=C["orange"], alpha=0.12, lw=0)
        ax.axhline(0, color=C["text2"], lw=0.6)
        ax.set_title(name, loc="left", fontsize=7, color=C["text"])
        ax.set_ylabel("z (train scaler)")
        _style(ax)
        if k == 0:
            ax.legend(fontsize=6, frameon=False, ncol=3)
    for ax in axs.flat[n:]:
        ax.axis("off")
    for ax in axs[-1]:
        ax.set_xticks(np.arange(len(per)))
        ax.set_xticklabels(lab, rotation=60, fontsize=6)
    fig.suptitle("Monthly distribution by month of the target minute (training months, July shaded) in units of the "
                 "stored training scaler", x=0.01, ha="left", color=C["text"])
    fig.tight_layout()
    fig.savefig(OUT / "fig_drift_monthly.png", dpi=150)
    plt.close(fig)


def main() -> int:
    s = summary()
    print({k: int(s[k].sum()) for k in s.columns if k.startswith("flag_")})
    dist = ["adx_9adb17f5e72c56e1_d_plus_di", "vp_907cdc89d5e32f5a_short_log_density_ratio_to_current_bin_plus_8",
            "chaikin_6e76e1e57de21647_osc_rel_diff", "rp_c39589c79ba53959_short_resistance_center_dist",
            "rp_8f03d00b50218ed0_all_support_above", "last_known_funding_rate"]
    drift = ["rp_8f03d00b50218ed0_all_support_above", "rp_8f03d00b50218ed0_all_imbalance",
             "rp_c39589c79ba53959_all_support_below", "rp_abacf59cf9a68ab8_long_resistance_below",
             "vp_907cdc89d5e32f5a_long_log_density_ratio_to_current_bin_plus_8", "last_known_funding_rate",
             "rp_8f03d00b50218ed0_short_support_above", "log_return_1m"]
    fig_missing(dist)
    fig_distributions(dist)
    fig_corr()
    fig_drift(drift)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
