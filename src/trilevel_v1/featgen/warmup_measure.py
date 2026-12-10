"""Empirical warm-up of the feature generators on real data (user decisions 2026-12-07).

One common warm-up for all feature columns = the measured minimum after which a run started cold (empty state) agrees
with the run accumulated from the first minute of the data, within a tolerance relative to the column's standard
deviation. Tolerances 1% and 0.1% (both reported). Configurations: the worst case of the search domain (user decision):
every period at its domain maximum and, per smoothing stage, the slowest-forgetting MA kind measured on the data.
VP / RP are not measured (user decision 2026-12-07: their bins are relative to the current bin; the never-decaying
`all` horizon is accepted and its live state is read from the saved state).

Procedure (fixed before the run):
  * input: the repaired 1m candles (MC repair v2, range 2026-12-01), pre-holdout rows only (< 2026-11-01);
  * reference run A from the first minute; cold runs B_k started at A + 120 / 240 / 360 days (three regimes);
  * per column: d(t) = |B_k(t) - A(t)| / std(A over the pre-holdout rows); W_k = minutes from the cold start to
    the last minute where d > tol (or NaN in B but not in A) within a 120-day window, + 1;
  * warm-up of a configuration = max over cold starts and columns; common warm-up = max over configurations.
Stage 1 measures every MA kind of the domain at period 2000 (price input `close`) to rank the kinds; stage 2 runs the
composite families with the slowest admissible kind per stage (and, as a check, the three slowest kinds used for all
stages of the family).

    python -m trilevel_v1.featgen.warmup_measure [--out data/results/featgen/warmup_measure_20261207]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from . import gen3, indicators

UTC = dt.timezone.utc
REPO = Path(__file__).resolve().parents[3]
HOLDOUT_START = dt.datetime(2026, 11, 1, tzinfo=UTC)
COLD_OFFSETS_DAYS = (120, 240, 360)
WINDOW_DAYS = 120
TOLS = (1e-2, 1e-3)
PMAX = 2000


def load_cols() -> dict:
    from trilevel_v1 import repair_mc2r
    cfg = repair_mc2r.load_config(REPO / "configs" / "market_feature_repair_mc_v2_20261201.json")
    v, man = repair_mc2r.load_view(cfg, end=HOLDOUT_START.isoformat())
    cols = {"minute_start": v["minute_start"]}
    for src, dst in (("open", "open"), ("high", "high"), ("low", "low"), ("close", "close"), ("volume_btc", "volume")):
        cols[dst] = v[src].cast(pl.Float64).to_numpy().copy()
    if any(np.isnan(cols[k]).any() for k in ("open", "high", "low", "close", "volume")):
        raise RuntimeError("NaN in the repaired input")
    cols["_repair_view_sha256"] = man["view_sha256"]
    return cols


def _slice(cols: dict, i0: int) -> dict:
    return {k: cols[k][i0:] for k in ("open", "high", "low", "close", "volume")}


def measure(family: str, params: dict, cols: dict) -> dict:
    a, _ = indicators.run_batch(family, params, _slice(cols, 0))
    a = np.asarray(a, dtype=np.float64)
    if a.ndim == 1:
        a = a[:, None]
    sd = np.nanstd(a, axis=0)
    out = {"columns": a.shape[1], "std": sd.tolist(), "starts": []}
    worst = {t: 0 for t in TOLS}
    for off in COLD_OFFSETS_DAYS:
        i0, n = off * 1440, WINDOW_DAYS * 1440
        b, _ = indicators.run_batch(family, params, _slice(cols, i0))
        b = np.asarray(b, dtype=np.float64)
        if b.ndim == 1:
            b = b[:, None]
        ra, rb = a[i0:i0 + n], b[:n]
        d = np.abs(rb - ra) / np.where(sd > 0, sd, np.inf)
        bad_nan = np.isnan(rb) & ~np.isnan(ra)
        rec = {"cold_start": str(cols["minute_start"][i0]), "W_minutes": {}}
        for t in TOLS:
            bad = (np.nan_to_num(d, nan=0.0) > t) | bad_nan
            anyb = bad.any(axis=1)
            w = int(np.flatnonzero(anyb).max() + 1) if anyb.any() else 0
            if w >= n:
                w = -1                                   # did not converge within the window
            rec["W_minutes"][f"{t:g}"] = w
            worst[t] = -1 if (w == -1 or worst[t] == -1) else max(worst[t], w)
        out["starts"].append(rec)
    out["W_minutes"] = {f"{t:g}": worst[t] for t in TOLS}
    out["W_days"] = {f"{t:g}": (None if worst[t] == -1 else round(worst[t] / 1440, 2)) for t in TOLS}
    return out


def _kinds(dom, name):
    return list(dom[name])


def run(out: Path, log=print) -> dict:
    from hlhist.io import atomic_write_json
    cfg = gen3.config()
    dom = cfg["domains"]
    cols = load_cols()
    res = {"version": "warmup_measure_v1", "built_at": dt.datetime.now(UTC).isoformat(),
           "input": {"repair_view_sha256": cols["_repair_view_sha256"], "rows": int(cols["close"].shape[0]),
                     "end_exclusive": HOLDOUT_START.isoformat()},
           "procedure": {"cold_offsets_days": COLD_OFFSETS_DAYS, "window_days": WINDOW_DAYS, "tolerances": TOLS,
                         "relative_to": "std of the reference column over the pre-holdout rows", "period": PMAX},
           "ma_kinds": {}, "families": {}}
    t0 = time.perf_counter()
    for k in _kinds(dom, "ma_kinds_price"):
        p = {"ma_type": k, "ma_period": PMAX, "source": "close"}
        try:
            res["ma_kinds"][k] = measure("MA", p, cols)
        except Exception as e:  # noqa: BLE001 - recorded, never silently dropped
            res["ma_kinds"][k] = {"error": repr(e)[:300]}
        log(f"MA {k}: {res['ma_kinds'][k].get('W_days')}  ({time.perf_counter() - t0:.0f}s)")

    def wkey(k):
        r = res["ma_kinds"].get(k, {})
        w = r.get("W_minutes", {}).get("0.001")
        return float("inf") if w == -1 else (w if w is not None else -1)

    def slowest(cls, n=1):
        ks = sorted(_kinds(dom, cls), key=wkey, reverse=True)
        return ks[:n]
    fams = {
        "MACD": lambda kp, ks, kn: {"fast_source": "close", "slow_source": "close", "fast_period": 1000,
                                    "slow_period": PMAX, "signal_period": PMAX, "fast_ma_type": kp,
                                    "slow_ma_type": kp, "signal_ma_type": ks},
        "BB": lambda kp, ks, kn: {"ma_type": kp, "ma_period": PMAX, "ma_source": "close", "std_ma_type": kn,
                                  "std_ma_period": PMAX, "std_source": "close"},
        "KC": lambda kp, ks, kn: {"ma_type": kp, "ma_period": PMAX, "atr_ma_type": kn, "atr_period": PMAX,
                                  "source": "close"},
        "ADX": lambda kp, ks, kn: {"atr_period": PMAX, "posDM_period": PMAX, "negDM_period": PMAX,
                                   "adx_period": PMAX, "ma_type_atr": kn, "ma_type_posDM": kn,
                                   "ma_type_negDM": kn, "ma_type_adx": kn},
        "STOCH": lambda kp, ks, kn: {"fastK_period": 1000, "slowK_period": PMAX, "slowD_period": PMAX,
                                     "slowK_ma_type": kn, "slowD_ma_type": ks},
        "CHAIKIN": lambda kp, ks, kn: {"fast_period": 1000, "slow_period": PMAX, "fast_ma_type": kp,
                                       "slow_ma_type": kp},
    }
    for fam, mk in fams.items():
        pcls = "ma_kinds_shift_equivariant" if fam == "CHAIKIN" else "ma_kinds_price"
        variants = {"slowest_per_stage": (slowest(pcls)[0], slowest("ma_kinds_signed")[0],
                                          slowest("ma_kinds_nonneg")[0])}
        # check: the three slowest kinds admissible in every stage of the family, used for all its stages
        common = [k for k in sorted(_kinds(dom, pcls), key=wkey, reverse=True)
                  if k in dom["ma_kinds_signed"] and k in dom["ma_kinds_nonneg"]][:3]
        for k in common:
            variants[f"all_{k}"] = (k, k, k)
        res["families"][fam] = {}
        for name, (kp, ks, kn) in variants.items():
            p = mk(kp, ks, kn)
            try:
                r = measure(fam, p, cols)
            except Exception as e:  # noqa: BLE001
                r = {"error": repr(e)[:300]}
            r["params"] = p
            res["families"][fam][name] = r
            log(f"{fam} {name}: {r.get('W_days')}  ({time.perf_counter() - t0:.0f}s)")
    summ = {}
    for t in TOLS:
        ws = [r["W_minutes"][f"{t:g}"] for grp in (res["ma_kinds"], *res["families"].values())
              for r in grp.values() if "W_minutes" in r]
        summ[f"{t:g}"] = {"W_minutes": -1 if -1 in ws else max(ws),
                          "W_days": None if -1 in ws else round(max(ws) / 1440, 2)}
    res["common_warmup"] = summ
    res["elapsed_s"] = round(time.perf_counter() - t0, 1)
    out.mkdir(parents=True, exist_ok=True)
    atomic_write_json(res, out / "warmup.json")
    log(json.dumps(summ))
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m trilevel_v1.featgen.warmup_measure")
    ap.add_argument("--out", default=str(REPO / "data" / "results" / "featgen" / "warmup_measure_20261207"))
    a = ap.parse_args(argv)
    run(Path(a.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
