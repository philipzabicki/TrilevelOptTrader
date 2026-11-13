"""Figures + small tables of the raw shift profiles (reports/target_engineering_soft_position_20261113.md).

Reads the newest complete raw-profile directory of every configured source; no tau, no labels. Writes PNGs and a
small JSON summary next to the report (no large data in git)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

from ..students import common as C
from . import shift_profiles as SP
from .run import load_config

OUT = C.ROOT / "reports" / "target_engineering_soft_position_20261113_figs"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
BLUE, BLUE_250, BLUE_150, ORANGE = "#2a78d6", "#86b6ef", "#b7d3f6", "#eb6834"


def latest(cfg: dict, o: str) -> Path:
    root = C.ROOT / cfg["run"]["root"] / "raw_profiles"
    ds = [d for d in root.glob(f"{o}__development__*") if (d / "manifest.json").exists()]
    ds = [d for d in ds if json.loads((d / "manifest.json").read_text()).get("complete")]
    if not ds:
        raise FileNotFoundError(f"no raw profiles of {o}")
    return max(ds, key=lambda d: json.loads((d / "manifest.json").read_text())["t"])


def _style(ax):
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.axhline(0, color=INK2, lw=0.8)


def fig_curves(o: str, d: Path):
    import matplotlib.pyplot as plt
    cv = pl.read_parquet(d / "shift_curves.parquet")
    kinds = ["OPEN", "CLOSE", "REVERSAL"]
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.2), sharey=True, facecolor=SURF)
    for ax, k in zip(axs, kinds):
        c = cv.filter(pl.col("kind") == k).sort("delta")
        x = c["delta"].to_numpy()
        ax.fill_between(x, c["q10"].to_numpy() * 1e3, c["q90"].to_numpy() * 1e3, color=BLUE_150, lw=0)
        ax.fill_between(x, c["q25"].to_numpy() * 1e3, c["q75"].to_numpy() * 1e3, color=BLUE_250, lw=0)
        ax.plot(x, c["median"].to_numpy() * 1e3, color=BLUE, lw=2)
        _style(ax)
        ne = int(c["n_events"][0])
        ax.set_title(f"{k} (zdarzeń {ne})", color=INK, fontsize=9)
        ax.set_xlabel("przesunięcie δ [min]", color=INK2, fontsize=8)
    axs[0].set_ylabel("ΔG [10⁻³ log]  (mediana, IQR, q10–q90)", color=INK2, fontsize=8)
    fig.suptitle(f"{o}: surowe ΔG(δ) względem źródła, kandydaci OK", color=INK, fontsize=10)
    fig.tight_layout()
    p = OUT / f"dG_by_shift_{o}.png"
    fig.savefig(p, dpi=130, facecolor=SURF)
    plt.close(fig)
    return p


def fig_examples(o: str, d: Path, n: int = 6):
    import matplotlib.pyplot as plt
    pf = pl.read_parquet(d / "profiles.parquet", columns=["event_id", "kind", "from_side", "to_side", "delta",
                                                           "status", "dG", "u_ns"])
    ids = pf.select("event_id").unique().sort("event_id")["event_id"].to_numpy()
    pick = ids[np.linspace(0, len(ids) - 1, n).astype(int)]
    fig, axs = plt.subplots(2, n // 2, figsize=(11, 5), facecolor=SURF)
    nm = {0: "FLAT", 1: "LONG", -1: "SHORT"}
    for ax, k in zip(axs.ravel(), pick):
        e = pf.filter(pl.col("event_id") == int(k)).sort("delta")
        x, y, st = e["delta"].to_numpy(), e["dG"].to_numpy() * 1e3, e["status"].to_numpy()
        ok = st == SP.OK
        ax.plot(x, np.where(ok, y, np.nan), color=BLUE, lw=2, marker="o", ms=3)   # gaps = no score
        pend = st == SP.PENDING_FUNDING
        for xx in x[pend]:
            ax.axvline(xx, color=ORANGE, lw=1, ls="--")
        _style(ax)
        r = e.row(0, named=True)
        ax.set_title(f"#{k} {SP.KIND_NAMES[r['kind']]} {nm[r['from_side']]}→{nm[r['to_side']]}\n"
                     f"{C.ns_iso(int(r['u_ns']))}", color=INK, fontsize=8)
    fig.suptitle(f"{o}: przykładowe profile zdarzeń (ΔG [10⁻³ log]; przerywana = kandydat PENDING fundingu; przerwa linii = brak wyniku)",
                 color=INK, fontsize=10)
    fig.tight_layout()
    p = OUT / f"examples_{o}.png"
    fig.savefig(p, dpi=130, facecolor=SURF)
    plt.close(fig)
    return p


def fig_asym(cfg: dict, mans: dict):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.5, 3.2), facecolor=SURF)
    for col, (o, m) in zip((BLUE, ORANGE), mans.items()):
        a = m["diagnostics"]["asymmetry_plus_minus"]
        x = np.array(sorted(int(k) for k in a))
        y = np.array([a[str(k)]["median"] for k in x]) * 1e3
        ax.plot(x, y, color=col, lw=2, marker="o", ms=4, label=o)
        ax.annotate(o, (x[-1], y[-1]), xytext=(4, 0), textcoords="offset points", color=INK2, fontsize=8, va="center")
    _style(ax)
    ax.set_xlabel("k [min]", color=INK2, fontsize=8)
    ax.set_ylabel("mediana ΔG(+k) − ΔG(−k) [10⁻³ log]", color=INK2, fontsize=8)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2)
    ax.set_title("Asymetria profili: późniejsze vs wcześniejsze wykonanie", color=INK, fontsize=10)
    fig.tight_layout()
    p = OUT / "asymmetry.png"
    fig.savefig(p, dpi=130, facecolor=SURF)
    plt.close(fig)
    return p


def main(argv=None) -> int:
    import matplotlib
    matplotlib.use("Agg")
    cfg = load_config()
    OUT.mkdir(parents=True, exist_ok=True)
    mans, figs = {}, []
    for o in cfg["benchmark"]["sources"]:
        d = latest(cfg, o)
        mans[o] = json.loads((d / "manifest.json").read_text())
        figs += [fig_curves(o, d), fig_examples(o, d)]
        pl.read_parquet(d / "shift_curves.parquet").write_csv(OUT / f"shift_curves_{o}.csv")
    figs.append(fig_asym(cfg, mans))
    summ = {o: {"dir": str(latest(cfg, o).relative_to(C.ROOT)).replace("\\", "/"), "key": m["key"],
                "n_trades": m["n_trades"], "n_events": m["n_events"], "source": m["source"],
                "source_G_new_policy": m["source_G_new_policy"], "diagnostics": m["diagnostics"],
                "examples": m["examples"], "timing": m["timing"], "peak_rss_gb": m["peak_rss_gb"]}
            for o, m in mans.items()}
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print("\n".join(str(p.relative_to(C.ROOT)) for p in figs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
