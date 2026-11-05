"""Cheap checks of every written target row (docs/oracle_action_targets_contract.md §9).

    python -m hlhist oracle-targets --stage check

Per (period, oracle) partition: schema, key uniqueness and completeness against the source calendar, masks
(legality vs value status vs nulls), applicability of the actions to the state, boundary rows, KEEP = 0,
finiteness, maximum = G* and the reference action at the maximum, state consistency, time columns and the
period cutoff. Results: <out>/checks.json per period (small, outside git; summarised in the report)."""
from __future__ import annotations

import json

import numpy as np
import polars as pl

from . import oracle_action_targets as oat

ACT = ("keep", "close", "to_long", "to_short")
SCHEMA = {"period_id": pl.Categorical, "oracle_id": pl.Categorical, "decision_idx": pl.Int32,
          "minute_start": pl.Datetime("ns", "UTC"), "decision_time": pl.Datetime("ns", "UTC"),
          "execution_time": pl.Datetime("ns", "UTC"), "row_status": pl.UInt8, "terminal_close_after": pl.Boolean,
          "state_side": pl.Int8, "state_q": pl.Float64, "state_entry_idx": pl.Int32, "state_entry_price": pl.Float64,
          "state_cash": pl.Float64, "state_equity_mark": pl.Float64, "state_hold_left_min": pl.Int32,
          "state_used": pl.Int32, "state_left": pl.Int32, "ref_action": pl.Int8, "row_complete": pl.Boolean}
for _a in ACT:
    SCHEMA.update({f"{_a}_reason": pl.UInt8, f"{_a}_qstat": pl.UInt8, f"{_a}_q_log": pl.Float64,
                   f"{_a}_target": pl.Float64, f"{_a}_eps_req": pl.Float64})


def check_partition(df: pl.DataFrame, part: dict, n: int, L: int, period_end_ns: int, tol: float) -> dict:
    out = {}
    bad = {}
    out["schema_ok"] = list(df.schema.keys()) == list(SCHEMA) and all(df.schema[k] == v for k, v in SCHEMA.items())
    idx = df["decision_idx"].to_numpy()
    out["rows"] = int(df.height)
    out["rows_match_calendar"] = bool(df.height == n and np.array_equal(idx, np.arange(n)))
    out["keys_unique"] = bool(len(np.unique(idx)) == len(idx))
    rs = df["row_status"].to_numpy()
    side = df["state_side"].to_numpy().astype(int)
    bnd = rs == 2
    out["boundary_rows_ok"] = bool(np.array_equal(bnd, idx >= L))
    R = np.column_stack([df[f"{a}_reason"].to_numpy() for a in ACT]).astype(int)
    S = np.column_stack([df[f"{a}_qstat"].to_numpy() for a in ACT]).astype(int)
    Qv = np.column_stack([df[f"{a}_q_log"].fill_null(np.nan).to_numpy() for a in ACT])
    T = np.column_stack([df[f"{a}_target"].fill_null(np.nan).to_numpy() for a in ACT])
    legal = R == oat.R_LEGAL
    valued = np.isin(S, [oat.Q_EXACT_REF, oat.Q_EXACT, oat.Q_INTERVAL, oat.Q_ERROR, oat.Q_PENDING,
                         oat.Q_BASELINE_INFEASIBLE])
    bad["mask_legal_vs_status"] = int((legal != valued).sum())
    bad["illegal_with_value"] = int((~legal & (np.isfinite(Qv) | np.isfinite(T))).sum())
    bad["illegal_status_not_none"] = int((~legal & (S != oat.Q_NONE)).sum())
    bad["boundary_reason"] = int((R[bnd] != oat.R_BOUNDARY).sum())
    # applicability
    nb = ~bnd
    bad["close_applicability"] = int(((R[:, 1] == oat.R_NOT_APPLICABLE) != (side == 0))[nb].sum())
    bad["to_long_applicability"] = int(((R[:, 2] == oat.R_NOT_APPLICABLE) != (side > 0))[nb].sum())
    bad["to_short_applicability"] = int(((R[:, 3] == oat.R_NOT_APPLICABLE) != (side < 0))[nb].sum())
    bad["keep_not_legal"] = int((R[nb, 0] != oat.R_LEGAL).sum())
    no_fill = rs == 1
    bad["no_fill_rows_with_other_legal_actions"] = int(legal[no_fill][:, 1:].sum())
    # values and targets
    ex = (S == oat.Q_EXACT) | (S == oat.Q_EXACT_REF)
    bad["exact_without_finite_q"] = int((ex & ~np.isfinite(Qv)).sum())
    tgt_should = ex & ex[:, [0]]
    bad["target_presence"] = int((np.isfinite(T) != tgt_should).sum())
    bad["keep_target_not_zero"] = int((np.isfinite(T[:, 0]) & (T[:, 0] != 0.0)).sum())
    G = part["G_star_log"]
    bad["q_above_G_star"] = int((np.nan_to_num(Qv, nan=-np.inf) > G + tol).sum())
    ref = df["ref_action"].to_numpy().astype(int)
    rq = Qv[np.arange(len(ref)), ref]
    bad["reference_action_not_G_star"] = int((nb & (rq != G)).sum())
    rt = T[np.arange(len(ref)), ref]
    bad["reference_action_below_an_alternative"] = int((nb & np.isfinite(rt) &
                                                        (np.nanmax(np.where(np.isfinite(T), T, -np.inf), axis=1)
                                                         > rt + tol)).sum())
    bad["nonfinite_valid_targets"] = int((tgt_should & ~np.isfinite(T)).sum())
    # state
    q = df["state_q"].to_numpy()
    bad["q_vs_side"] = int(((q > 0) != (side != 0)).sum())
    used = df["state_used"].to_numpy()
    bad["used_decreasing"] = int((np.diff(used) < 0).sum())
    left = df["state_left"].to_numpy()
    K = part["K"]
    bad["left_inconsistent"] = int((left != -1).sum()) if K is None else int(((left < 0) | (left != K - used)).sum())
    ent = df["state_entry_idx"].to_numpy()
    bad["entry_after_decision"] = int(((side != 0) & (ent > idx)).sum())
    # time columns and the cutoff
    ms = df["minute_start"].cast(pl.Int64).to_numpy()
    dt = df["decision_time"].cast(pl.Int64).to_numpy()
    et = df["execution_time"].cast(pl.Int64).to_numpy()
    bad["minute_grid"] = int((np.diff(ms) != 60_000_000_000).sum())
    bad["decision_time"] = int((dt != ms + 60_000_000_000).sum())
    has_et = df["execution_time"].is_not_null().to_numpy()
    bad["execution_time"] = int((has_et != nb).sum() + (has_et[:-1] & (et[:-1] != ms[1:])).sum())
    bad["after_period_end"] = int((dt > period_end_ns).sum())
    gaps = {k: int((S == v).sum()) for k, v in (("ERROR", oat.Q_ERROR), ("PENDING", oat.Q_PENDING),
                                                ("INTERVAL", oat.Q_INTERVAL),
                                                ("BASELINE_INFEASIBLE", oat.Q_BASELINE_INFEASIBLE))}
    out["violations"] = bad
    out["computation_gaps"] = gaps
    out["ok"] = bool(out["schema_ok"] and out["rows_match_calendar"] and out["keys_unique"] and
                     out["boundary_rows_ok"] and all(v == 0 for v in bad.values()))
    out["complete"] = bool(out["ok"] and all(v == 0 for v in gaps.values()))
    tv = T[np.isfinite(T)]
    out["valid_targets"] = int(tv.size)
    return out


def run(cfg: dict, fam: dict, reg: dict, m, periods, threads: int) -> dict:
    from hlhist.io import atomic_write_json

    res = {}
    for pname in periods:
        pr = oat.PeriodRun(m, pname, fam, cfg, reg)
        man = pr.manifest()
        n, L = pr.g.n, pr.g.L
        end_ns = int(np.datetime64(man["period_end"].replace("Z", "")).astype("datetime64[ns]").astype(np.int64))
        rows = {}
        for o in oat.oracle_list(reg):
            oid = o["oracle_id"]
            fp, fj = pr.out / f"targets_{oid}.parquet", pr.out / f"partition_{oid}.json"
            if not (fp.exists() and fj.exists()):
                rows[oid] = {"ok": False, "complete": False, "missing": True}
                continue
            part = json.loads(fj.read_text(encoding="utf-8"))
            df = pl.read_parquet(fp)
            rows[oid] = check_partition(df, part, n, L, end_ns, cfg["tolerance"]["q_log_exact"])
            oat._log(f"check {pname}/{oid}: ok={rows[oid]['ok']} complete={rows[oid]['complete']}")
        summ = {"period": pname, "partitions": rows, "all_ok": all(r.get("ok") for r in rows.values()),
                "all_complete": all(r.get("complete") for r in rows.values()), "minutes": n, "terminal_minute": L}
        atomic_write_json(summ, pr.out / "checks.json")
        res[pname] = summ
    return res

