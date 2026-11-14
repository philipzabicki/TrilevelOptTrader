"""Checks of the gap repair (market_feature_repair_mc_v1) and of BASE25 on the repaired input (base-2.1-mc)
(instruction 2026-11-14 NAPRAWA_LUK section 6):

  stream_check   step-by-step RepairStream (one minute at a time, restarts from npz in the middle of gaps) = batch,
                 emission time = row_available_at; prefix invariance of the repair (cut inside a gap and elsewhere)
  check_base     stored = batch; random chunkings with JSON state round trips (cuts inside gaps); per-row path
                 (stream emission -> BaseState / HTFState per minute) = batch; prefix invariance; HTF = independent
                 Polars reference (synthetic minutes as candles); every difference to base-2.0 classified (explained /
                 unexplained); null table per column with reasons; 1D availability before / after
  hidden_check   100 masked real fragments (20 x 1/2/5/15/42 min, drawn before any result), removed from the donor /
                 calibration sets, repaired; errors of OHLC / volume / count / imbalance and of the 4h / 1D candle
                 features; constant-price and linear-bridge baselines (diagnostics only)"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl

from . import base25 as b25
from . import base25mc as bm
from . import base_features as bf
from . import repair_mc as rm

UTC = timezone.utc
NS_MIN = bf.NS_MIN


def _now():
    return datetime.now(UTC).isoformat()


def _cmp(a, b, cols, atol=0.0, rtol=0.0):
    from .base_pipeline import _cmp as c
    return c(a, b, cols, atol, rtol)


# ------------------------------------------------------------------------------------------------ stream
def stream_check(seed: int = 37, cfg: dict | None = None, log=print) -> dict:
    cfg = cfg or rm.load_config()
    df, ident = rm.load_source(cfg)
    a = rm.arrays(df)
    r, recs = rm.repair(a, cfg, seed)
    n = a["ms"].size
    res = {"checked_at": _now(), "seed": seed, "rows": int(n)}
    t = time.perf_counter()
    gaps = rm.gap_runs(~a["obs"])
    # restarts: two in the middle of gaps (one of them the 42-minute gap), three elsewhere
    longest = max(gaps, key=lambda g: g[1] - g[0])
    restart = {longest[0] + 20, gaps[len(gaps) // 2][0], 100_000, 400_000, 800_000}
    tmp = rm.out_root(cfg) / "_stream_state.npz"
    st = rm.RepairStream(cfg, seed, n)
    for i in range(n):
        if i in restart:
            st.to_npz(tmp)
            st = rm.RepairStream.from_npz(tmp, cfg, seed)
        st.feed({k: a[k][i] for k in rm.RepairStream.FIELDS})
    tmp.unlink(missing_ok=True)
    res["stream_s"] = round(time.perf_counter() - t, 1)
    res["stream_emitted_all"] = bool(st.emitted == n)
    eq = {}
    for k in rm.RepairStream.FIELDS:
        if k == "obs":
            continue
        x, y = st.out[k], r[k]
        eq[k] = bool(np.array_equal(x, y, equal_nan=True))
    res["stream_fields_equal"] = eq
    res["stream_synthetic_equal"] = bool(np.array_equal(st.syn, r["synthetic"]))
    res["stream_emission_eq_row_available"] = bool(np.array_equal(st.emit_ns, r["row_available_ns"]))
    res["restarts"] = sorted(int(x) for x in restart)
    # prefix invariance of the repair: rows before the trailing (unresolved) gap of the prefix are unchanged
    pre = []
    for p in (longest[0] + 10, gaps[3][0] + 1, [g for g in gaps if g[0] > 50_000][0][0] + 1, 300_000, n // 2):
        ap = {k: (v[:p] if isinstance(v, np.ndarray) else v) for k, v in a.items()}
        rp, _ = rm.repair(ap, cfg, seed, end_ns=int(a["ms"][p - 1] + NS_MIN))
        last_obs = int(np.flatnonzero(ap["obs"])[-1])
        # rows available at the prefix end (an unresolved initial gap keeps the warm-up pending; a trailing gap of
        # the prefix is excluded: its one-sided repair exists only at the end of a processed range)
        cut = int(np.sum(rp["row_available_ns"][:last_obs + 1] <= int(a["ms"][p - 1] + NS_MIN)))
        ok = bool(np.all(rp["row_available_ns"][:cut] <= int(a["ms"][p - 1] + NS_MIN))) and all(
            np.array_equal(rp[k][:cut], r[k][:cut], equal_nan=True)
                 for k in (*rm.PRICE, "volume_btc", "volume_quote", "trade_count", "taker_buy_volume_btc_e8",
                           "row_available_ns"))
        pre.append({"prefix_rows": int(p), "compared_rows": cut, "trailing_gap_rows": int(p - cut), "ok": bool(ok)})
    res["prefix_invariance"] = pre
    res["ok"] = bool(res["stream_emitted_all"] and all(eq.values()) and res["stream_synthetic_equal"]
                     and res["stream_emission_eq_row_available"] and all(x["ok"] for x in pre))
    log(f"repair stream check ok={res['ok']} ({res['stream_s']}s)")
    return res


# ------------------------------------------------------------------------------------------------ base
def _diff_explained(new: pl.DataFrame, old: pl.DataFrame, syn: np.ndarray, minute: np.ndarray) -> dict:
    """Classify every cell where base-2.1-mc differs from base-2.0 (value or null status)."""
    n = new.height
    prev_syn = np.r_[False, syn[:-1]]
    out = {}
    for c in FEAT:
        x = new[c].cast(pl.Float64).to_numpy()
        y = old[c].cast(pl.Float64).to_numpy()
        xn, yn = np.isnan(x), np.isnan(y)
        diff = (xn != yn) | (~xn & ~yn & (x != y))
        idx = np.flatnonzero(diff)
        expl = np.zeros(idx.size, bool)
        reason = {}
        on_syn = syn[idx]
        expl |= on_syn
        reason["synthetic_row"] = int(on_syn.sum())
        if c in ("log_return_1m", "log_volume_change_1m"):
            m = ~expl & prev_syn[idx]
            expl |= m
            reason["first_row_after_gap"] = int(m.sum())
        if c == "signed_candle_streak":
            s = np.abs(np.nan_to_num(x[idx])).astype(np.int64)
            cs = np.r_[0, np.cumsum(syn)]
            lo = np.maximum(idx - s, 0)
            m = ~expl & ((cs[idx + 1] - cs[lo]) > 0)
            expl |= m
            reason["streak_run_through_gap"] = int(m.sum())
            m2 = ~expl & prev_syn[idx]
            expl |= m2
            reason["first_row_after_gap"] = int(m2.sum())
        if c.startswith("htf_"):
            I = dict(b25.HTF)[c.rsplit("_", 1)[1]]
            bk = (minute + 1) // I - 1                   # last closed bucket at the end of the row's minute
            cs = np.r_[0, np.cumsum(syn)]
            # synthetic minutes of bucket bk relative to the grid start (minute index g)
            g0 = minute[0]
            lo = np.clip(bk[idx] * I - g0, 0, n)
            hi = np.clip((bk[idx] + 1) * I - g0, 0, n)
            m = ~expl & ((cs[hi] - cs[lo]) > 0)
            expl |= m
            reason["closed_bucket_with_repaired_minute"] = int(m.sum())
        out[c] = {"differing": int(idx.size), "explained": int(expl.sum()), "unexplained": int((~expl).sum()),
                  "reasons": reason, "null_to_value": int(np.sum(yn[idx] & ~xn[idx])),
                  "value_to_null": int(np.sum(~yn[idx] & xn[idx])),
                  "first_unexplained_rows": idx[~expl][:5].tolist()}
    return out


FEAT = list(b25.FEATURES)


def null_table(df: pl.DataFrame) -> dict:
    """Null counts per column with reasons (initial history / HTF initial partial / gap / other) + rows waiting for
    the repair (features_available false)."""
    n = df.height
    avail = df["features_available"].to_numpy()
    tab = {}
    first = np.zeros(n, bool)
    first[0] = True
    for c in FEAT:
        nul = df[c].is_null().to_numpy()
        r = {"null": int(nul.sum())}
        if c.startswith("htf_"):
            st = df[f"htf_status_{c.rsplit('_', 1)[1]}"].to_numpy()
            r["initial_partial_bucket"] = int(np.sum(nul & (st == 1)))
            r["gap_bucket"] = int(np.sum(nul & (st == 2)))
            r["no_trade_bucket"] = int(np.sum(nul & (st == 3)))
        elif c in ("log_return_1m", "log_volume_change_1m"):
            r["first_row_no_previous_minute"] = int(np.sum(nul & first))
        r["other"] = r["null"] - sum(v for k, v in r.items() if k != "null")
        r["null_in_available_rows"] = int(np.sum(nul & avail))
        tab[c] = r
    return {"rows": n, "features_unavailable_rows": int((~avail).sum()), "columns": tab}


def check_base(seed: int = 37, full: bool = True, log=print) -> dict:
    from hlhist.io import atomic_write_json
    cfg = bm.load_config()
    rcfg = rm.load_config()
    cfg1 = bf.load_config()
    d = bm.out_dir(seed, cfg)
    man = json.loads((d / "manifest.json").read_text())
    view, rman = bm.dev_view(seed, cfg)
    fund = b25.funding_dev(b25.load_config())
    res = {"checked_at": _now(), "seed": seed, "base_key": man["base_key"], "code_id": bm.code_id()}
    cols = [*bf.KEY, *FEAT, *bm.TECH]
    stored = pl.read_parquet(d / "base25.parquet")
    bs, hs = bf.BaseState(code_id=bf.code_id()), b25.HTFState()
    t = time.perf_counter()
    batch = bm.frame_mc(view, bs, hs, fund, cfg1, rcfg)
    res["batch_s"] = round(time.perf_counter() - t, 2)
    res["stored_vs_batch"] = _cmp(stored, batch, cols)
    res["feature_list_equal_base_2_0"] = list(bm.FEATURES) == b25.load_config()["feature_columns"] == \
        cfg["feature_columns"]
    syn = batch["synthetic"].to_numpy()
    res["repaired_rows"] = int(syn.sum())
    res["null_table"] = null_table(batch)
    if not full:
        res["ok"] = bool(res["stored_vs_batch"]["ok"] and res["feature_list_equal_base_2_0"])
        atomic_write_json(res, d / "checks.json")
        return res
    # chunkings with JSON round trips of both states; some cuts inside gaps
    rng = np.random.default_rng(20261114)
    gap_rows = np.flatnonzero(syn)
    res["chunkings"] = []
    for k in (2, 7, 50, 497):
        cuts = set(rng.choice(np.arange(1, view.height), size=k - 1, replace=False).tolist())
        cuts |= set(rng.choice(gap_rows[gap_rows > 0], size=min(3, k - 1), replace=False).tolist())
        cuts = np.sort(np.array(sorted(cuts)))
        parts, b_, h_ = [], bf.BaseState(code_id=bf.code_id()), b25.HTFState()
        for lo, hi in zip(np.r_[0, cuts], np.r_[cuts, view.height]):
            parts.append(bm.frame_mc(view.slice(int(lo), int(hi - lo)), b_, h_, fund, cfg1, rcfg))
            b_ = bf.BaseState.from_json(json.loads(json.dumps(b_.to_json())))
            h_ = b25.HTFState.from_json(json.loads(json.dumps(h_.to_json())))
        r = _cmp(pl.concat(parts), batch, cols)
        res["chunkings"].append({"chunks": int(len(cuts) + 1), "ok": r["ok"], "end_state_equal": h_.key() == hs.key()})
    # per-row path: stream emission of the source minutes -> BaseState / HTFState one minute at a time
    t = time.perf_counter()
    df, _ = rm.load_source(rcfg)
    a = rm.arrays(df)
    ndev = view.height
    st = rm.RepairStream(rcfg, seed, a["ms"].size)
    B, H = bf.BaseState(code_id=bf.code_id()), b25.HTFState()
    F = np.full((ndev, 7), np.nan)
    SK = np.full(ndev, np.nan)
    HF = np.full((ndev, 10), np.nan)
    HS = np.zeros((ndev, 5), np.int8)
    EMIT = np.zeros(ndev, np.int64)
    done = 0
    restarts = {int(gap_rows[len(gap_rows) // 2]) + 1, 250_000, 600_000}
    for i in range(ndev):
        st.feed({k: a[k][i] for k in rm.RepairStream.FIELDS})
        while done < st.emitted:
            j = done
            o, h_, l_, c_ = (st.out[k][j] for k in rm.PRICE)
            v = st.out["volume_btc"][j]
            row = B.update_closed_candle(int(st.out["ms"][j]), o, h_, l_, c_, v)
            code = {"candle": 1, "no_trade_minute": 2, "missing": 0, "invalid": 3}[row["input_state"]]
            hr = H.update(int(st.out["ms"][j]), code, o, h_, l_, c_)
            for q, kname in enumerate(bf.CANDLE_FLOAT):
                if row[kname] is not None:
                    F[j, q] = row[kname]
            if row["signed_candle_streak"] is not None:
                SK[j] = row["signed_candle_streak"]
            for q, kname in enumerate(b25.HTF_COLUMNS):
                if hr[kname] is not None:
                    HF[j, q] = hr[kname]
            for q, kname in enumerate(b25.HTF_STATUS_COLUMNS):
                HS[j, q] = hr[kname]
            EMIT[j] = st.emit_ns[j]
            done += 1
            if j in restarts:
                B = bf.BaseState.from_json(json.loads(json.dumps(B.to_json())))
                H = b25.HTFState.from_json(json.loads(json.dumps(H.to_json())))
    ext_ltc, ext_imb = bf.trade_extensions(np.ones(ndev, np.int8), st.out["trade_count"][:ndev],
                                           st.out["volume_btc_e8"][:ndev], st.out["taker_buy_volume_btc_e8"][:ndev])
    bnp = {c: batch[c].cast(pl.Float64).fill_null(np.nan).to_numpy() for c in FEAT}
    per = {k: bool(np.array_equal(F[:, q], bnp[k], equal_nan=True)) for q, k in enumerate(bf.CANDLE_FLOAT)}
    per["signed_candle_streak"] = bool(np.array_equal(SK, bnp["signed_candle_streak"], equal_nan=True))
    per.update({k: bool(np.array_equal(HF[:, q], bnp[k], equal_nan=True)) for q, k in enumerate(b25.HTF_COLUMNS)})
    per["htf_status"] = bool(np.array_equal(HS, batch.select(b25.HTF_STATUS_COLUMNS).to_numpy()))
    per["log_trade_count_1m"] = bool(np.array_equal(ext_ltc, bnp["log_trade_count_1m"], equal_nan=True))
    per["taker_imbalance_1m"] = bool(np.array_equal(ext_imb, bnp["taker_imbalance_1m"], equal_nan=True))
    ra = batch["row_available_at"].dt.epoch("ns").to_numpy()
    per["emission_time_eq_row_available_at"] = bool(np.array_equal(EMIT, ra))
    res["per_row_stream"] = {"equal": per, "seconds": round(time.perf_counter() - t, 1), "rows": ndev,
                             "restarts": sorted(restarts), "ok": all(per.values())}
    # prefix invariance (BASE on the repair of a prefix; rows before the prefix's trailing gap)
    res["prefix_invariance"] = []
    for p in (int(gap_rows[10]) + 1, int(gap_rows[np.searchsorted(gap_rows, 60_000)]) + 1, 200_000, 500_000):
        ap = {k: (v[:p] if isinstance(v, np.ndarray) else v) for k, v in a.items()}
        rp, recp = rm.repair(ap, rcfg, seed, end_ns=int(a["ms"][p - 1] + NS_MIN))
        vp = rm.to_frame(df.head(p), rp, recp, rcfg)
        fp = bm.frame_mc(vp, bf.BaseState(code_id=bf.code_id()), b25.HTFState(), fund, cfg1, rcfg)
        last = int(np.flatnonzero(ap["obs"])[-1]) + 1
        cut = int(np.sum(rp["row_available_ns"][:last] <= int(a["ms"][p - 1] + NS_MIN)))
        res["prefix_invariance"].append({"rows": p, "compared_available_rows": cut,
                                         "ok": _cmp(fp.head(cut), batch.head(cut), cols)["ok"]})
    # independent Polars reference of the HTF columns (synthetic minutes relabelled as candles)
    t = time.perf_counter()
    rv = view.with_columns(status=pl.when(pl.col("origin") == "synthetic").then(pl.lit("trades"))
                           .otherwise(pl.col("status")),
                           quality=pl.when(pl.col("origin") == "synthetic").then(pl.lit("valid"))
                           .otherwise(pl.col("quality")))
    ref = b25.reference_htf(rv)
    tol = cfg["comparison_tolerance"]
    res["htf_vs_independent_reference"] = _cmp(batch.select("minute_start", *b25.HTF_COLUMNS, *b25.HTF_STATUS_COLUMNS),
                                               ref, [*b25.HTF_COLUMNS, *b25.HTF_STATUS_COLUMNS], tol["atol"],
                                               tol["rtol"]) | {"seconds": round(time.perf_counter() - t, 1)}
    # differences to base-2.0 (classified)
    old = b25.scan().filter(pl.col("minute_start") < bf.utc(cfg["range"]["end"])).sort("minute_start").collect()
    minute = batch["minute_start"].dt.epoch("ns").to_numpy() // NS_MIN
    dif = _diff_explained(batch, old, syn, minute)
    res["vs_base_2_0"] = {"columns": dif, "unexplained_total": int(sum(v["unexplained"] for v in dif.values())),
                          "unchanged_columns": [c for c, v in dif.items() if v["differing"] == 0],
                          "keys_equal": bool(batch.select(bf.KEY).equals(old.select(bf.KEY))),
                          "old_null_table": {c: int(old[c].null_count()) for c in FEAT}}
    # 1D / 4h availability per day before / after
    day = batch.select(pl.col("minute_start").dt.date().alias("day"),
                       new1d=pl.col("htf_body_log_return_1d").is_not_null(),
                       new4h=pl.col("htf_body_log_return_4h").is_not_null()) \
        .with_columns(old1d=old["htf_body_log_return_1d"].is_not_null(),
                      old4h=old["htf_body_log_return_4h"].is_not_null()) \
        .group_by("day").agg(pl.all().mean()).sort("day")
    res["availability_by_day"] = {"day": [str(x) for x in day["day"].to_list()],
                                  **{k: day[k].to_list() for k in ("new1d", "old1d", "new4h", "old4h")}}
    res["ok"] = bool(res["stored_vs_batch"]["ok"] and res["feature_list_equal_base_2_0"]
                     and all(c["ok"] and c["end_state_equal"] for c in res["chunkings"])
                     and res["per_row_stream"]["ok"] and all(p["ok"] for p in res["prefix_invariance"])
                     and res["htf_vs_independent_reference"]["ok"] and res["vs_base_2_0"]["unexplained_total"] == 0
                     and res["vs_base_2_0"]["keys_equal"])
    atomic_write_json(res, d / "checks.json")
    log(f"BASE25-mc checks seed {seed} ok={res['ok']}")
    return res


# ------------------------------------------------------------------------------------------------ hidden check
def hidden_plan(a: dict, cfg: dict) -> dict:
    """100 fragments drawn before any result (seed of the config); admissible: development, after the first 30 days,
    real anchors both sides, >= min_distance from any real gap and from the other fragments."""
    hc = cfg["hidden_check"]
    W = int(cfg["calibration"]["window_minutes"])
    dev_n = int((bf.utc(cfg["source"]["development_end"]) - bf.utc(cfg["source"]["range"][0])).total_seconds() // 60)
    md = int(hc["min_distance_minutes"])
    rng = np.random.default_rng(np.random.SeedSequence([int(hc["selection_seed"]), 20261114, 100]))
    busy = ~a["obs"][:dev_n].copy()
    cs = np.r_[0, np.cumsum(busy)]
    frags = []
    for L in hc["lengths"]:
        got = 0
        tries = 0
        while got < int(hc["per_length"]):
            tries += 1
            if tries > 100_000:
                raise RuntimeError("cannot place the hidden fragments")
            s = int(rng.integers(W + md, dev_n - L - md))
            lo, hi = s - md, s + L + md
            if cs[hi] - cs[lo] > 0:
                continue
            frags.append({"length": int(L), "start_row": s, "end_row": s + L,
                          "start": rm.gap_iso(int(a["ms"][s]))})
            busy[lo:hi] = True
            cs = np.r_[0, np.cumsum(busy)]
            got += 1
    return {"fragments": frags, "rule": hc["rule"], "seed": hc["selection_seed"], "created_at": _now()}


def _bucket_feats(o, h, l, c, s, e, I, ms0_min):
    """ln(C/O), ln(H/L) of the I-minute UTC bucket containing rows [s, e) (rows of the full grid arrays)."""
    m = ms0_min + s
    b0 = (m // I) * I - ms0_min
    b1 = b0 + I
    b0, b1 = max(b0, 0), min(b1, o.size)
    return np.log(c[b1 - 1] / o[b0]), np.log(h[b0:b1].max() / l[b0:b1].min()), int(b1 - b0)


def hidden_check(seed: int = 37, log=print) -> dict:
    from hlhist.io import atomic_write_json
    cfg = rm.load_config()
    df, _ = rm.load_source(cfg)
    a = rm.arrays(df)
    d = rm.out_root(cfg) / "hidden_check"
    d.mkdir(parents=True, exist_ok=True)
    pf = d / "plan.json"
    if pf.exists():
        plan = json.loads(pf.read_text())
    else:
        plan = hidden_plan(a, cfg)
        atomic_write_json(plan, pf)                    # frozen before the repair of the masked fragments
    n = a["ms"].size
    hid = np.zeros(n, bool)
    only = []
    for f in plan["fragments"]:
        hid[f["start_row"]:f["end_row"]] = True
        only.append((f["start_row"], f["end_row"]))
    r, recs = rm.repair(a, cfg, seed, hidden=hid, only=only)
    bg, _ = rm.repair(a, cfg, seed)                  # background: real gaps repaired (only for the 4h / 1D buckets)
    ms0 = int(a["ms"][0] // NS_MIN)
    rows = []
    for f, g in zip(sorted(plan["fragments"], key=lambda x: x["start_row"]), recs):
        s, e = f["start_row"], f["end_row"]
        assert (g["start_row"], g["end_row"]) == (s, e)
        sl = slice(s, e)
        tru = {k: a[k][sl] for k in (*rm.PRICE, "volume_btc", "trade_count", "taker_buy_volume_btc_e8", "volume_btc_e8")}
        L = e - s
        left, right = a["close"][s - 1], a["open"][e]
        idx, kind, _ = rm.calib_index(a["obs"] & ~hid, s, cfg)
        cal = rm.Calib(a, idx, cfg)
        # baselines
        const = {k: np.full(L, left) for k in rm.PRICE}
        lc = np.log(left) + np.log(right / left) * np.arange(1, L + 1) / L
        Cb = np.exp(lc)
        Ob = np.r_[left, Cb[:-1]]
        lin = {"open": Ob, "close": Cb, "high": np.maximum(Ob, Cb), "low": np.minimum(Ob, Cb)}
        lin_v, _ = cal.vmap.estimate((lin["high"] - lin["low"]) / lin["close"])
        variants = {"mc": {k: r[k][sl] for k in rm.PRICE}, "constant": const, "linear": lin}
        rec = {"length": L, "start": f["start"], "calibration_kind": kind}
        for vn, pv in variants.items():
            for k in rm.PRICE:
                rec[f"{vn}_abs_log_err_{k}"] = float(np.mean(np.abs(np.log(pv[k] / tru[k]))))
            rec[f"{vn}_abs_log_err_range"] = float(np.mean(np.abs(np.log1p((pv["high"] - pv["low"]) / pv["close"])
                                                                   - np.log1p((tru["high"] - tru["low"]) / tru["close"]))))
        imb_t = (2 * tru["taker_buy_volume_btc_e8"] - tru["volume_btc_e8"]) / tru["volume_btc_e8"]
        imb_m = (2 * r["taker_buy_volume_btc_e8"][sl] - r["volume_btc_e8"][sl]) / r["volume_btc_e8"][sl]
        rec["mc_abs_log_err_volume"] = float(np.mean(np.abs(np.log(r["volume_btc"][sl] / tru["volume_btc"]))))
        rec["constant_abs_log_err_volume"] = float(np.mean(np.abs(np.log(cal.vol_median / tru["volume_btc"]))))
        rec["linear_abs_log_err_volume"] = float(np.mean(np.abs(np.log(np.maximum(lin_v, 1e-5) / tru["volume_btc"]))))
        rec["mc_abs_log_err_trade_count"] = float(np.mean(np.abs(np.log(r["trade_count"][sl] / tru["trade_count"]))))
        rec["constant_abs_log_err_trade_count"] = float(np.mean(np.abs(np.log(cal.tc_median / tru["trade_count"]))))
        rec["mc_abs_err_imbalance"] = float(np.mean(np.abs(imb_m - imb_t)))
        rec["constant_abs_err_imbalance"] = float(np.mean(np.abs(imb_t)))
        # signed errors (bias) of the log volume and of the log range for the distribution plots
        rec["mc_log_err_volume_signed"] = float(np.mean(np.log(r["volume_btc"][sl] / tru["volume_btc"])))
        # 4h / 1D candle features of the bucket containing the fragment
        for I, nm in ((240, "4h"), (1440, "1d")):
            full = {k: bg[k] for k in rm.PRICE}
            bt, rt, nb = _bucket_feats(full["open"], full["high"], full["low"], full["close"], s, e, I, ms0)
            for vn, pv in variants.items():
                arr = {k: full[k].copy() for k in rm.PRICE}
                for k in rm.PRICE:
                    arr[k][sl] = pv[k]
                bb, rr, _ = _bucket_feats(arr["open"], arr["high"], arr["low"], arr["close"], s, e, I, ms0)
                rec[f"{vn}_err_body_{nm}"] = float(bb - bt)
                rec[f"{vn}_err_range_{nm}"] = float(rr - rt)
            rec[f"bucket_rows_{nm}"] = nb
        # anchors / physics (separately from the inner-path accuracy)
        rec["anchor_closure"] = bool(r["open"][s] == left and r["close"][e - 1] == right)
        rows.append(rec)
    phys = rm.check_physics(r, np.flatnonzero(hid))
    tab = pl.DataFrame(rows)
    tab.write_csv(d / "fragments.csv")
    summ = {}
    for L, g in tab.group_by("length", maintain_order=True):
        L = int(L[0])
        summ[str(L)] = {c: {"median": float(g[c].median()), "mean": float(g[c].mean())}
                        for c in g.columns if c not in ("length", "start", "calibration_kind", "anchor_closure")}
        summ[str(L)]["anchor_closure_all"] = bool(g["anchor_closure"].all())
    out = {"checked_at": _now(), "seed": seed, "fragments": len(rows), "physics": phys, "by_length": summ,
           "masked_minutes": int(hid.sum()), "plan_created_at": plan["created_at"]}
    atomic_write_json(out, d / f"hidden_seed{seed}.json")
    log(f"hidden check: {len(rows)} fragments, physics ok={phys['ok']}")
    return out
