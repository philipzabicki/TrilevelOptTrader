"""Completion of the Oracle action-value targets (instruction 2026-11-05): only the missing values.

    python -m hlhist oracle-targets-fill --stage refs|queue|fill|merge|check|report|all [--threads 20]

The generator (oracle_action_targets) left 42 complete partitions, four partitions with search overflows
(f16_h0 / f32_h0 of both periods: status ERROR, null values) and four missing partitions (f64_h0 / f97.4_h0:
no exact reference). This stage never recomputes a stored EXACT value:

  refs   exact references of f64_h0 / f97.4_h0 (oracle_targets_ref: the family solver, resumable), replayed;
  queue  the durable queue of the missing queries: every ERROR query of the partial partitions (with the
         query state, the reference, the failure cause and the attempt history) and the full query sets of
         the two new partitions;
  fill   the queued queries with the search (oracle_bnb), checkpointed chunks, progress log, one attempt
         record per run (parameters, limits, code hash, outcome per query);
  merge  new versions of the partial partitions (base table + filled values; the stored values carried
         over bit for bit, only the filled cells and their dependent fields change) and the new partitions;
         the final manifest lists the files of the finished set with their sha256;
  check  all-row checks of the final set (oracle_targets_check) plus the preservation checks.

Base results stay where they are (data/results/oracle_targets/v1/<period>/<data>_a66f781559cda44d, see
inventory_before_fill.json); new files go to <period>/<data>_fill/."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from . import oracle_action_targets as oat

BASE_CODE = "a66f781559cda44d"          # targets code hash of the base results (commit fbfe3b8)
NEW_REF = ("f64_h0", "f97.4_h0")        # former BOUNDS_ONLY points: exact reference computed here
PARTIAL = ("f16_h0", "f32_h0")          # partitions with ERROR queries in the base results


def _log(msg: str) -> None:
    oat._log(msg)


class Ctx:
    """One period: the period run of the generator (grid, reference dir) and the base / fill directories."""

    def __init__(self, m, pname: str, cfg: dict, fam: dict, reg: dict):
        from hlhist import config as hcfg
        self.pr = oat.PeriodRun.__new__(oat.PeriodRun)
        _init_period(self.pr, m, pname, fam, cfg, reg)
        root = hcfg.REPO_ROOT / cfg["run"]["out_root"] / pname
        self.base = root / f"{self.pr.data_hash}_{BASE_CODE}"
        self.fill = root / f"{self.pr.data_hash}_fill"
        self.fill.mkdir(parents=True, exist_ok=True)
        self.name = pname


def _init_period(pr, m, name: str, fam_cfg: dict, cfg: dict, reg: dict) -> None:
    """oat.PeriodRun.__init__ without creating an output directory of the current code hash."""
    from . import oracle_common as oc
    from . import oracle_family as of
    pr.name = name
    pr.per = of.Period(m, name, fam_cfg["periods"][name])
    pr.g = pr.per.g
    pr.hz = pr.per.hz
    pr.data_hash = oc.data_hash(pr.per.m)
    code = reg["period"]["code_hash"] if name == "calibration" else of.code_hash()
    if name == "calibration" and reg["period"]["data_hash"] != pr.data_hash:
        raise RuntimeError("calibration data hash differs from the registry")
    pr.ref_dir = oc.results_root() / "family" / name / f"{pr.data_hash}_{code}"
    if not pr.ref_dir.exists():
        raise FileNotFoundError(pr.ref_dir)
    pr.ref_code = code
    pr.out = None


def oracle_K(ctx: Ctx, o: dict):
    from . import oracle_family as of
    return 0 if o["f"] == 0 else of.K_of(o["f"], ctx.pr.per.D)


# ======================================================================== refs
def _lock(d: Path) -> Path:
    """<d>/owner.lock with this PID; a lock of a live other process stops the call (two processes on one
    checkpoint directory would race), a stale lock (process gone) is taken over."""
    import os

    import psutil
    d.mkdir(parents=True, exist_ok=True)
    f = d / "owner.lock"
    if f.exists():
        try:
            pid = int(f.read_text().strip())
        except ValueError:
            pid = -1
        if pid != os.getpid() and pid > 0 and psutil.pid_exists(pid):
            raise RuntimeError(f"{d} is in use by process {pid}")
    f.write_text(str(os.getpid()))
    return f


def compute_reference(ctx: Ctx, o: dict, cfg: dict, threads: int) -> dict:
    """Exact reference of a former BOUNDS_ONLY Oracle (resumable family solver), replayed in the shared
    accounting; written to <fill>/reference_<oid>.parquet / .json."""
    import polars as pl

    from hlhist.io import atomic_write_json, atomic_write_parquet

    from . import oracle_budget as ob
    from . import oracle_targets_ref as otr
    from .replay import replay
    oid = o["oracle_id"]
    fn, fj = ctx.fill / f"reference_{oid}.parquet", ctx.fill / f"reference_{oid}.json"
    if fn.exists() and fj.exists():
        return json.loads(fj.read_text(encoding="utf-8"))
    pr, g = ctx.pr, ctx.pr.g
    K = oracle_K(ctx, o)
    pk = f"K{K}_h{o['h_eff']}"
    pj = json.loads((pr.ref_dir / f"point_{pk}.json").read_text(encoding="utf-8"))
    _log(f"  reference {ctx.name}/{oid}: K={K} h_eff={o['h_eff']} (family status {pj['status']})")
    t0 = time.perf_counter()
    ck = ctx.fill / "_ckpt_ref" / oid
    lock = _lock(ck)                       # one process per checkpoint directory
    try:
        sol = otr.solve_resumable(g, K, o["h_min"], ck, threads=threads, log=_log)
    finally:
        lock.unlink(missing_ok=True)
    if sol.status != "EXACT":
        raise RuntimeError(f"reference {oid}: status {sol.status}")
    tr = sol.trades
    rep = replay(pr.hz, tr, g.equity0, run_id=f"{ctx.name}_{oid}_exact")
    val = float(sol.objective)
    rel = abs(rep.summary["equity_final"] / val - 1)
    hold_ok = len(tr) == 0 or int((tr["exit"] - tr["entry"]).min()) >= o["h_eff"]
    b = pj.get("bounds", {})
    lo_ok = val >= float(b.get("lower_objective", 0.0)) * (1 - 1e-12)
    hi_ok = val <= float(b.get("upper_objective", math.inf)) * (1 + 1e-12)
    ok = len(tr) <= K and hold_ok and rel <= cfg["tolerance"]["replay_rel"] and lo_ok and hi_ok
    info = {"pair_key": pk, "family_status": pj["status"], "family_objective": pj["objective"],
            "family_point_file": str(pr.ref_dir / f"point_{pk}.json"), "source": "exact_family_solver_resumable",
            "status": "EXACT" if ok else "FAILED_CHECKS", "objective": val, "n_trades": int(len(tr)), "K": int(K),
            "log_opt": math.log(val / g.equity0), "replay_equity_final": float(rep.summary["equity_final"]),
            "replay_rel_diff": rel, "hold_ok": bool(hold_ok), "within_family_bounds": bool(lo_ok and hi_ok),
            "former_bounds": b, "former_lower_log": pj.get("log_opt"), "solver": sol.stats,
            "seconds_this_run": time.perf_counter() - t0, "git_commit": oat._git(),
            "fill_code_hash": fill_code_hash(), "threads": threads, "code": "oracle_targets_ref.solve_resumable "
            "(oracle_budget kernels, identical arithmetic and ties to the stored family references)",
            "note": "replaces the BOUNDS_ONLY lower-bound path for the targets; the family point file stays "
                    "unchanged (historical)"}
    if not ok:
        atomic_write_json(info, ctx.fill / f"reference_{oid}.failed.json")
        raise RuntimeError(f"exact reference of {oid} failed its checks: {info}")
    df = pl.DataFrame({"entry_idx": tr["entry"].astype(np.int64), "exit_idx": tr["exit"].astype(np.int64),
                       "side": tr["side"].astype(np.int8), "terminal": tr["terminal"].astype(bool)})
    atomic_write_parquet(df, fn)
    atomic_write_json(info, fj)
    otr.clear(ck)
    _log(f"  reference {ctx.name}/{oid}: EXACT log {info['log_opt']:.6f}, N={len(tr)}, replay rel {rel:.1e}")
    return info


def load_new_reference(ctx: Ctx, oid: str) -> dict:
    import polars as pl

    from . import oracle_budget as ob
    d = pl.read_parquet(ctx.fill / f"reference_{oid}.parquet")
    tr = ob._trades(list(zip(d["entry_idx"].to_list(), d["exit_idx"].to_list(), d["side"].to_list(),
                             d["terminal"].to_list())))
    return {"trades": tr, "info": json.loads((ctx.fill / f"reference_{oid}.json").read_text(encoding="utf-8"))}


# ======================================================================== queue
def _sha256(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def _base_attempts(pname: str, oid: str) -> list[dict]:
    """Search limits of the base runs that produced the stored ERROR queries (run_notes.json, from the logs
    of the generator runs; the retry at 32768 of full/f16_h0 was stopped after 7 h without a result)."""
    if oid == "f16_h0" and pname == "full":
        return [{"run": "base logs/run_full_calibration_part1.log", "max_live_positions": 4096,
                 "outcome": "live_positions_capacity"},
                {"run": "base retry logs/run_full_calibration_part1.log", "max_live_positions": 32768,
                 "outcome": "stopped_after_7h_no_checkpoint"},
                {"run": "base retry logs/run_full_calibration.log (part2)", "max_live_positions": 4096,
                 "outcome": "live_positions_capacity"}]
    if oid == "f16_h0":
        return [{"run": "base logs/run_f16_calibration.log", "max_live_positions": 4096,
                 "outcome": "live_positions_capacity"},
                {"run": "base retry (same cap)", "max_live_positions": 4096, "outcome": "live_positions_capacity"}]
    log = "logs/run_f32.log" if pname == "full" else "logs/run_f32_calibration.log"
    return [{"run": f"base {log}", "max_live_positions": 32, "outcome": "live_positions_capacity"},
            {"run": "base retry (same cap)", "max_live_positions": 32, "outcome": "live_positions_capacity"}]


def partition_queries(ctx: Ctx, o: dict, tr, cfg: dict) -> tuple[dict, dict, np.ndarray, np.ndarray]:
    """States, legality and the full query set of one partition (as the generator)."""
    g = ctx.pr.g
    K = oracle_K(ctx, o)
    st = oat.reference_states(g, tr)
    reasons, c_after = oat.legality(g, st, K, o["h_eff"])
    Q = oat.build_queries(g, st, reasons, c_after, K)
    return st, Q, reasons, c_after


def build_queue(ctx: Ctx, o: dict, cfg: dict) -> dict:
    """Durable queue of the missing queries of one partition: <fill>/queue_<oid>.parquet + .json."""
    import polars as pl

    from hlhist.io import atomic_write_json, atomic_write_parquet

    from . import oracle_budget as ob
    oid = o["oracle_id"]
    fq, fj = ctx.fill / f"queue_{oid}.parquet", ctx.fill / f"queue_{oid}.json"
    if fq.exists() and fj.exists():
        return json.loads(fj.read_text(encoding="utf-8"))
    if oid in NEW_REF:
        ref = load_new_reference(ctx, oid)
        ref_file = ctx.fill / f"reference_{oid}.parquet"
        tr = ref["trades"]
    else:
        part = json.loads((ctx.base / f"partition_{oid}.json").read_text(encoding="utf-8"))
        ref_file = Path(part["reference"]["trades_file"])
        d = pl.read_parquet(ref_file)
        tr = ob._trades(list(zip(d["entry_idx"].to_list(), d["exit_idx"].to_list(), d["side"].to_list(),
                                 d["terminal"].to_list())))
    st, Q, reasons, c_after = partition_queries(ctx, o, tr, cfg)
    n = len(Q["row"])
    if oid in NEW_REF:
        sel = np.arange(n)
        cause = np.full(n, "new_partition", dtype=object)
        base_cap = None
        attempts = []
    else:
        bq = pl.read_parquet(ctx.base / f"queries_{oid}.parquet", columns=["decision_idx", "action", "status",
                                                                           "max_live", "minutes"])
        if bq.height != n or not (np.array_equal(bq["decision_idx"].to_numpy(), Q["row"]) and
                                  np.array_equal(bq["action"].to_numpy(), Q["action"])):
            raise RuntimeError(f"{ctx.name}/{oid}: rebuilt query set differs from the stored one")
        stt = bq["status"].to_numpy()
        sel = np.flatnonzero(stt == 1)
        ml = bq["max_live"].to_numpy()[sel]
        attempts = _base_attempts(ctx.name, oid)
        base_cap = attempts[-1]["max_live_positions"]
        # the base kernel had one overflow code: max_live = the cap (positive) means the live-position list,
        # a negative value the flat-layer list (none in the base results)
        cause = np.where(ml >= base_cap, "live_positions_capacity",
                         np.where(ml < 0, "flat_layers_capacity", "unknown")).astype(object)
    tbl = pl.DataFrame({
        "qid": sel.astype(np.int64), "period_id": [ctx.name] * len(sel), "oracle_id": [oid] * len(sel),
        "decision_idx": Q["row"][sel].astype(np.int32), "action": Q["action"][sel].astype(np.int8),
        "kind": Q["kind"][sel].astype(np.int8), "s0": Q["s0"][sel].astype(np.int8),
        "j0": Q["j0"][sel].astype(np.int64), "q0": Q["q0"][sel], "cb0": Q["cb0"][sel],
        "r0": Q["r0"][sel].astype(np.int64), "t0": Q["t0"][sel].astype(np.int64),
        "cause_before": pl.Series(cause.tolist(), dtype=pl.Utf8),
        "cap_before": pl.Series([base_cap] * len(sel), dtype=pl.Int64)})
    atomic_write_parquet(tbl, fq)
    info = {"period": ctx.name, "oracle_id": oid, "queries_partition": int(n), "queued": int(len(sel)),
            "reference_file": str(ref_file), "reference_sha256": _sha256(ref_file),
            "query_set_hash": oat._qhash(Q), "attempts_before": attempts,
            "causes_before": {str(k): int(v) for k, v in zip(*np.unique(cause.astype(str), return_counts=True))},
            "by_action": {oat.ACTIONS[a]: int((Q["action"][sel] == a).sum()) for a in range(4)},
            "state": "replayable: the query is the account state after the action at the open of t + 1 on the "
                     "reference (kind 0 flat cash cb0 / 1 opening side s0 at j0 from cash cb0 / 2 held position "
                     "s0 entered at j0 with q0 from cash cb0; r0 openings left; first fill t0)"}
    atomic_write_json(info, fj)
    _log(f"  queue {ctx.name}/{oid}: {len(sel)} of {n} queries")
    return info


# ======================================================================== reproducers
REPRO_COLS = ("kind", "s0", "j0", "q0", "cb0", "r0", "t0")


def _pick(df, per_group: int = 3):
    """Deterministic spread: per (kind, action) group sorted by (decision_idx, qid), the first, median and
    last query (fewer when the group is smaller)."""
    import polars as pl
    out = []
    for key, gdf in sorted(df.group_by(["kind", "action"]), key=lambda x: x[0]):
        gdf = gdf.sort(["decision_idx", "qid"])
        n = gdf.height
        idx = sorted({0, n // 2, n - 1})[:per_group]
        out.append(gdf[idx])
    return pl.concat(out) if out else df.head(0)


def build_reproducers(ctxs: dict, cfg: dict, orcs: dict) -> dict:
    """data/results/oracle_targets/v1/reproducers.parquet + .json: a small deterministic set of hard cases
    (written once, never changed):
      f16_failed          failed queries of f16_h0 (both periods): per (kind, action) first / median / last;
      f32_failed_band256  f32_h0 queries that still failed with the band of attempt a1 (band_up 256);
      f32_early           the earliest queued f32_h0 query per (kind, action) (base ERROR, start of the period);
    plus, in the json, the reference starts of f64_h0 / f97.4_h0 (the exact family DP from the period start,
    whose base form - the pruned search from the period start - overflowed)."""
    import polars as pl

    from hlhist import config as hcfg
    from hlhist.io import atomic_write_json, atomic_write_parquet
    root = hcfg.REPO_ROOT / cfg["run"]["out_root"]
    fp, fj = root / "reproducers.parquet", root / "reproducers.json"
    if fp.exists() and fj.exists():
        return json.loads(fj.read_text(encoding="utf-8"))
    parts = []
    for pname in ("full", "calibration"):
        ctx = ctxs[pname]
        for oid in PARTIAL:
            q = pl.read_parquet(ctx.fill / f"queue_{oid}.parquet")
            sets = []
            if oid == "f16_h0":
                sets.append(("f16_failed", _pick(q)))
            else:
                res = _results(ctx, oid)
                a1 = _attempts(ctx, oid)[0]
                if res is None or a1["params"]["band_up"] != 256:
                    raise RuntimeError(f"{pname}/{oid}: attempt a1 (band_up 256) results needed")
                # qids that did not end OK in a1: still failed (a1 rows) or replaced by a later attempt
                bad = res.filter(~((pl.col("attempt") == "a1") & (pl.col("status") == 0)))["qid"]
                sets.append(("f32_failed_band256", _pick(q.filter(pl.col("qid").is_in(bad.implode())))))
                early = q.sort(["decision_idx", "qid"]).group_by(["kind", "action"], maintain_order=True).first()
                sets.append(("f32_early", early.select(q.columns)))
            for role, d in sets:
                parts.append(d.with_columns(pl.lit(role).alias("role")))
    rp = pl.concat(parts).sort(["period_id", "oracle_id", "role", "decision_idx", "action"])
    rp = rp.with_columns(pl.int_range(pl.len()).cast(pl.Int32).alias("repro_id"))
    atomic_write_parquet(rp, fp)
    info = {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "file": str(fp), "rows": rp.height,
            "by": dict(zip(*(lambda d: ((d["period_id"] + "/" + d["oracle_id"] + "/" + d["role"]).to_list(),
                                        d["len"].cast(pl.Int64).to_list()))(
                rp.group_by(["period_id", "oracle_id", "role"]).len().sort(["period_id", "oracle_id", "role"])))),
            "selection": build_reproducers.__doc__,
            "reference_starts": [{"period": p, "oracle_id": o, "K": int(oracle_K(ctxs[p], orcs[o])),
                                  "start": "flat, equity0, first executable open",
                                  "base_failure": "oracle_bnb.run_path from the period start: live_positions_capacity "
                                                  "(cap 8192, retry 4096), see run_notes.json",
                                  "repair": "oracle_targets_ref.solve_resumable (family layered DP)"}
                                 for p in ("full", "calibration") for o in NEW_REF]}
    atomic_write_json(info, fj)
    _log(f"  reproducers: {info['by']}")
    return info


def run_reproducers(ctx: Ctx, oid: str, Q: dict, rg, band, params: dict, attempt: str) -> dict | None:
    """The reproducers of this partition, one query at a time with this band: status, time, RSS and the search
    counters (opened, cut by the bound, dominated, live cut, flat cut, certified tails, max live / flat).
    Written to <fill>/repro_<oid>_<attempt>.parquet."""
    import polars as pl

    from hlhist import config as hcfg
    from hlhist.io import atomic_write_parquet

    from . import oracle_bnb as bb
    root = hcfg.REPO_ROOT / "data" / "results" / "oracle_targets" / "v1"
    fp = root / "reproducers.parquet"
    if not fp.exists():
        return None
    rp = pl.read_parquet(fp).filter((pl.col("period_id") == ctx.name) & (pl.col("oracle_id") == oid))
    if not rp.height:
        return None
    qid = rp["qid"].to_numpy()
    for c in REPRO_COLS:                         # the stored state is the state of the rebuilt query
        if not np.array_equal(rp[c].to_numpy(), np.asarray(Q[c])[qid]):
            raise RuntimeError(f"{ctx.name}/{oid}: reproducer state {c} differs from the rebuilt query")
    recs = []
    for i, q in enumerate(qid):
        sub = {k: np.asarray(v)[[q]] for k, v in Q.items() if k not in ("row", "action")}
        t0 = time.perf_counter()
        o = bb.run_queries(rg, band, sub, margin=params["search_margin_rel"], tol_tail=params["tail_slack_rel"],
                           maxl=params["max_live_positions"])[0]
        sec = time.perf_counter() - t0
        rec = {"repro_id": int(rp["repro_id"][i]), "role": rp["role"][i], "qid": int(q),
               "decision_idx": int(rp["decision_idx"][i]), "action": int(rp["action"][i]),
               "status": bb.STATUS_NAMES.get(int(o[2]), str(o[2])), "seconds": sec, "rss_gb": oat._rss_gb(),
               **{c: float(o[j]) for j, c in enumerate(OUT_COLS) if c not in ("status",)}}
        recs.append(rec)
        _log(f"    reproducer {rec['repro_id']} ({rec['role']}, t={rec['decision_idx']}, "
             f"{oat.ACTIONS[rec['action']]}): {rec['status']} {sec:.2f}s max_live {rec['max_live']:.0f} opened "
             f"{rec['opened']:.0f} dominated {rec['dominated_open']:.0f} cut {rec['cut_open_bound']:.0f}+"
             f"{rec['cut_live_bound']:.0f}")
    atomic_write_parquet(pl.DataFrame(recs), ctx.fill / f"repro_{oid}_{attempt}.parquet")
    ok = [r["status"] in ("OK", "OK_greedy_fallback") for r in recs]
    return {"file": str(ctx.fill / f"repro_{oid}_{attempt}.parquet"), "n": len(recs), "completed": int(sum(ok)),
            "ok": bool(all(ok)), "seconds_total": float(sum(r["seconds"] for r in recs)),
            "seconds_max": float(max(r["seconds"] for r in recs)), "max_live": float(max(r["max_live"] for r in recs)),
            "opened_max": float(max(r["opened"] for r in recs)),
            "dominated_max": float(max(r["dominated_open"] for r in recs))}


# ======================================================================== fill
OUT_COLS =("q_lo", "q_hi", "status", "minutes", "max_live", "oob", "greedy", "skipped_blocks", "layers_above",
            "layers_below", "path_len", "tracked", "t_above", "item_above", "position_minutes", "flat_minutes",
            "opened", "cut_open_bound", "dominated_open", "cut_live_bound", "cut_flat_bound", "certified_tails",
            "max_flats", "spare")


def fill_code_hash() -> str:
    """Hash of the code that computes the filled values (search + relaxed bounds + target assembly + this file)."""
    import hashlib
    base = Path(__file__).parent
    h = hashlib.sha256(oat.targets_code_hash().encode())
    for f in ("oracle_targets_fill.py", "oracle_targets_ref.py"):
        h.update(f.encode())
        h.update((base / f).read_bytes())
    return h.hexdigest()[:16]


def _reference(ctx: Ctx, oid: str) -> tuple[np.ndarray, float, dict]:
    import polars as pl

    from . import oracle_budget as ob
    if oid in NEW_REF:
        r = load_new_reference(ctx, oid)
        return r["trades"], float(r["info"]["objective"]), r["info"]
    part = json.loads((ctx.base / f"partition_{oid}.json").read_text(encoding="utf-8"))
    d = pl.read_parquet(part["reference"]["trades_file"])
    tr = ob._trades(list(zip(d["entry_idx"].to_list(), d["exit_idx"].to_list(), d["side"].to_list(),
                             d["terminal"].to_list())))
    return tr, float(part["G_star"]), part["reference"]


def _attempts(ctx: Ctx, oid: str) -> list[dict]:
    f = ctx.fill / f"attempts_{oid}.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else []


def _results(ctx: Ctx, oid: str):
    """Latest outcome per queued query over all attempts (<fill>/fillres_<oid>.parquet)."""
    import polars as pl
    f = ctx.fill / f"fillres_{oid}.parquet"
    return pl.read_parquet(f) if f.exists() else None


def control_sample(ctx: Ctx, oid: str, Q: dict, rg, band, params: dict, n_ctrl: int = 2000) -> dict:
    """The fill search (this band, this kernel) on a deterministic sample of stored OK queries of the same
    partition: values must agree with the stored ones within the EXACT tolerance (both are exact)."""
    import zlib

    import polars as pl

    from . import oracle_bnb as bb
    bq = pl.read_parquet(ctx.base / f"queries_{oid}.parquet", columns=["q_lo", "q_hi", "status"])
    okb = np.flatnonzero(bq["status"].to_numpy() == bb.OK)
    rng = np.random.default_rng(zlib.crc32(f"control/{ctx.name}/{oid}".encode()))
    sel = np.sort(rng.choice(okb, min(n_ctrl, len(okb)), replace=False))
    t0 = time.perf_counter()
    OUT = bb.run_queries(rg, band, {k: v[sel] for k, v in Q.items() if k not in ("row", "action")},
                         margin=params["search_margin_rel"], tol_tail=params["tail_slack_rel"],
                         maxl=params["max_live_positions"])
    lo_b, hi_b = bq["q_lo"].to_numpy()[sel], bq["q_hi"].to_numpy()[sel]
    okn = OUT[:, 2] == bb.OK
    dlo = np.abs(np.log(OUT[:, 0]) - np.log(lo_b))
    # both intervals certified: they must overlap and the lower ends agree within the EXACT tolerance
    overlap = (OUT[:, 0] <= hi_b * (1 + 1e-15)) & (lo_b <= OUT[:, 1] * (1 + 1e-15))
    tol = params["q_log_exact"]
    out = {"queries": int(len(sel)), "seconds": time.perf_counter() - t0, "status_ok": int(okn.sum()),
           "bit_equal_lo": int((OUT[:, 0] == lo_b).sum()), "max_abs_log_lo_diff": float(dlo[okn].max()),
           "intervals_overlap": int(overlap[okn].sum()),
           "rows_from": int(Q["row"][sel].min()), "rows_to": int(Q["row"][sel].max())}
    out["ok"] = bool(okn.all() and (dlo <= tol).all() and overlap.all())
    _log(f"    control {ctx.name}/{oid}: {out}")
    return out


def _chunk(n: int, threads: int, cap: int) -> int:
    """Chunk size of a new attempt: at most the config chunk, but at least ~40 chunks for a small queue (a
    progress line + checkpoint per chunk), never below 4 queries per thread."""
    return int(min(cap, max(4 * threads, -(-n // 40))))


def fill_partition(ctx: Ctx, o: dict, cfg: dict, threads: int, band_up: int | None = None,
                   reason: str | None = None) -> dict | None:
    """One attempt over the queued queries of a partition that have no OK outcome yet. Parameters and
    outcome are recorded in <fill>/attempts_<oid>.json; chunks in <fill>/_ckpt_fill/<oid>/<attempt>/ (resume).
    A running attempt with other parameters (its process ended) is marked 'stopped' with its kept chunks; the
    reproducers of the partition run first with the attempt's band and gate the queue."""
    import datetime as dt
    import os

    import polars as pl

    from hlhist.io import atomic_write_json, atomic_write_parquet

    from . import oracle_bnb as bb
    from . import oracle_relaxed as orx
    oid = o["oracle_id"]
    fc = cfg["fill"]
    qinfo = json.loads((ctx.fill / f"queue_{oid}.json").read_text(encoding="utf-8"))
    queue = pl.read_parquet(ctx.fill / f"queue_{oid}.parquet", columns=["qid"])
    qid_all = queue["qid"].to_numpy()
    res = _results(ctx, oid)
    if res is not None:
        okd = res.filter(pl.col("status").is_in([bb.OK, bb.GREEDY_FALLBACK]))["qid"].to_numpy()
        todo = np.setdiff1d(qid_all, okd)
    else:
        todo = qid_all
    if not len(todo):
        _log(f"  fill {ctx.name}/{oid}: nothing to do")
        return None
    bu = int(band_up or fc["band_up"][oid])
    maxl = int(fc["max_live_positions"])
    params = {"band_down": cfg["search"]["band_down"], "band_up": bu,
              "band_margin_minutes": cfg["search"]["band_margin_minutes"], "max_live_positions": maxl,
              "search_margin_rel": cfg["tolerance"]["search_margin_rel"],
              "tail_slack_rel": cfg["tolerance"]["tail_slack_rel"], "q_log_exact": cfg["tolerance"]["q_log_exact"],
              "chunk_queries": _chunk(len(todo), threads, fc["chunk_queries"])}
    att = _attempts(ctx, oid)
    th = __import__("hashlib").sha256(np.ascontiguousarray(todo).tobytes()).hexdigest()[:16]
    cur = None
    for a in att:
        same = {k: v for k, v in a["params"].items() if k != "chunk_queries"} ==             {k: v for k, v in params.items() if k != "chunk_queries"}
        if a["status"] == "running" and same and a["todo_hash"] == th:
            cur = a                                  # resume a stopped run of the same attempt (its chunking)
            params["chunk_queries"] = a["params"]["chunk_queries"]
        elif a["status"] == "finished" and same:
            raise RuntimeError(f"{ctx.name}/{oid}: an identical attempt ({a['attempt']}) already finished with "
                               f"failures; a new attempt needs other parameters")
    if cur is None:
        for a in att:                                # a running attempt that is not resumed: its process ended
            if a["status"] == "running":
                ckd = ctx.fill / "_ckpt_fill" / oid / a["attempt"]
                kept = sorted(ckd.glob("chunk_*.npy")) if ckd.exists() else []
                a.update(status="stopped", stopped_note="process ended before the attempt finished (no outcome "
                         f"recorded); {len(kept)} checkpointed chunks, not used by later attempts",
                         marked_stopped=dt.datetime.now().isoformat(timespec="seconds"))
        cur = {"attempt": f"a{len(att) + 1}", "status": "running", "params": params, "todo_hash": th,
               "queries": int(len(todo)), "fill_code_hash": fill_code_hash(), "git_commit": oat._git(),
               "threads": threads, "started": dt.datetime.now().isoformat(timespec="seconds"),
               "reason": reason or "first attempt with the config parameters"}
        att.append(cur)
    else:
        cur["resumed"] = cur.get("resumed", 0) + 1
    atomic_write_json(att, ctx.fill / f"attempts_{oid}.json")
    _log(f"  fill {ctx.name}/{oid} attempt {cur['attempt']}: {len(todo)} queries, band_up {bu}, max_live {maxl}")
    t_start = time.perf_counter()
    tr, G, _ = _reference(ctx, oid)
    st, Q, reasons, c_after = partition_queries(ctx, o, tr, cfg)
    if oat._qhash(Q) != qinfo["query_set_hash"]:
        raise RuntimeError(f"{ctx.name}/{oid}: query set differs from the queue")
    g = ctx.pr.g
    K = oracle_K(ctx, o)
    rg = orx.rgrid(g, o["h_eff"])
    t1 = time.perf_counter()
    band = orx.solve_relaxed(rg, K, oat._r_ref(g.n, tr, K), B=params["band_down"], Bu=bu,
                             margin=params["band_margin_minutes"], threads=threads,
                             progress=lambda r, R, s: _log(f"    relaxed {r}/{R} {s:.0f}s") if r % 5000 < threads
                             else None)
    t_rel = time.perf_counter() - t1
    _log(f"    relaxed DP {t_rel:.0f}s, band {band.nbytes() / 1e9:.2f} GB, RSS {oat._rss_gb():.1f} GB")
    band_bytes = band.nbytes()
    if oid in PARTIAL and "control" not in cur:
        cur["control"] = control_sample(ctx, oid, Q, rg, band, params)
        atomic_write_json(att, ctx.fill / f"attempts_{oid}.json")
        if not cur["control"]["ok"]:
            cur["status"] = "aborted_control_mismatch"
            atomic_write_json(att, ctx.fill / f"attempts_{oid}.json")
            raise RuntimeError(f"{ctx.name}/{oid}: control sample differs from the stored EXACT values")
    if not cur.get("reproducers", {}).get("ok"):
        rr = run_reproducers(ctx, oid, Q, rg, band, params, cur["attempt"])
        if rr is not None:
            cur["reproducers"] = rr
            _log(f"    reproducers {ctx.name}/{oid}: {rr['completed']}/{rr['n']} completed, max {rr['seconds_max']:.2f}s, "
                 f"max_live {rr['max_live']:.0f}")
            if not rr["ok"]:
                cur["status"] = "aborted_reproducers_failed"
                atomic_write_json(att, ctx.fill / f"attempts_{oid}.json")
                raise RuntimeError(f"{ctx.name}/{oid}: reproducers not completed with these parameters: {rr}")
            atomic_write_json(att, ctx.fill / f"attempts_{oid}.json")
    ck = ctx.fill / "_ckpt_fill" / oid / cur["attempt"]
    ck.mkdir(parents=True, exist_ok=True)
    CH = int(params["chunk_queries"])
    n = len(todo)
    OUT = np.zeros((n, bb.NOUT))
    t0 = time.perf_counter()
    done = resumed = 0
    for c0 in range(0, n, CH):
        c1 = min(n, c0 + CH)
        fn = ck / f"chunk_{c0 // CH:05d}.npy"
        if fn.exists():
            a = np.load(fn)
            if a.shape == (c1 - c0, bb.NOUT):
                OUT[c0:c1] = a
                done += c1 - c0
                resumed += c1 - c0
                continue
        sel = todo[c0:c1]
        sub = {k: v[sel] for k, v in Q.items() if k not in ("row", "action")}
        tc = time.perf_counter()
        OUT[c0:c1] = bb.run_queries(rg, band, sub, margin=params["search_margin_rel"],
                                    tol_tail=params["tail_slack_rel"], maxl=maxl)
        tmp = fn.with_suffix(".tmp.npy")
        np.save(tmp, OUT[c0:c1])
        os.replace(tmp, fn)
        done += c1 - c0
        el = time.perf_counter() - t0
        rate = (done - resumed) / max(el, 1e-9)
        nbad = int((~np.isin(OUT[:c1, 2], (bb.OK, bb.GREEDY_FALLBACK))).sum())
        _log(f"    {oid}: {done}/{n} ({done / n:.1%}), chunk {time.perf_counter() - tc:.0f}s, ETA "
             f"{(n - done) / max(rate, 1e-9) / 60:.1f} min, failed so far {nbad}, max_live {OUT[:c1, 4].max():.0f}, "
             f"layers above max {OUT[:c1, 8].max():.0f}, RSS {oat._rss_gb():.1f} GB")
    # results of this attempt
    tab = pl.DataFrame({"qid": todo.astype(np.int64), **{c: OUT[:, i] for i, c in enumerate(OUT_COLS)}})
    tab = tab.with_columns(pl.col("status").cast(pl.Int8), pl.lit(cur["attempt"]).alias("attempt"))
    if res is not None:
        tab = pl.concat([res.filter(~pl.col("qid").is_in(todo)), tab]).sort("qid")
    atomic_write_parquet(tab, ctx.fill / f"fillres_{oid}.parquet")
    stc = {bb.STATUS_NAMES.get(int(k), str(k)): int(v) for k, v in zip(*np.unique(OUT[:, 2], return_counts=True))}
    okm = np.isin(OUT[:, 2], (bb.OK, bb.GREEDY_FALLBACK))
    # deterministic replay sample of the values of this attempt (shared accounting) + reference actions
    t2 = time.perf_counter()
    reps = []
    if okm.any():
        sel = todo[okm]
        Qs = {k: v[sel] for k, v in Q.items()}
        reps = oat.replay_sample(ctx.pr, o, K, rg, band, st, Qs, OUT[okm], tr, G, cfg)
        if reps:
            atomic_write_parquet(pl.DataFrame(reps), ctx.fill / f"replays_{oid}_{cur['attempt']}.parquet")
    audit = oat.audit_compare(ctx.pr, oid, K, o["h_min"], rg, band, cfg) if oid in NEW_REF else None
    del band
    tolr = cfg["tolerance"]["replay_rel"]
    alt = [r for r in reps if r["kind"] == "alternative"]
    rfa = [r for r in reps if r["kind"] == "reference_action"]
    cur.update(status="finished", finished=dt.datetime.now().isoformat(timespec="seconds"), outcome=stc,
               failed=int((~okm).sum()), seconds_relaxed=t_rel, seconds_search=time.perf_counter() - t0,
               seconds_total=time.perf_counter() - t_start, resumed_queries=int(resumed),
               max_live=float(OUT[:, 4].max()), max_layers_above=float(OUT[:, 8].max()),
               max_layers_below=float(OUT[:, 9].max()), max_interval_log=float(np.max(
                   np.log(OUT[okm, 1]) - np.log(OUT[okm, 0]))) if okm.any() else 0.0,
               counters={c: float(OUT[:, i].sum()) for i, c in enumerate(OUT_COLS) if i in range(14, 22)},
               peak_rss_gb=oat._peak_gb(), band_bytes=band_bytes,
               verify={"seconds": time.perf_counter() - t2, "replays": len(alt),
                       "replay_mismatch": int(sum(abs(r["rel_replay_vs_path"]) > tolr or not r["budget_ok"] or
                                                  not r["hold_ok"] for r in alt)),
                       "max_abs_rel_replay_vs_path": max((abs(r["rel_replay_vs_path"]) for r in alt), default=0.0),
                       "max_abs_log_table_vs_path": max((abs(r["log_table_minus_path"]) for r in alt), default=0.0),
                       "reference_action_checks": len(rfa),
                       "max_abs_log_reference_vs_G": max((abs(r["log_table_minus_path"]) for r in rfa), default=0.0),
                       "audit_compare": audit})
    atomic_write_json(att, ctx.fill / f"attempts_{oid}.json")
    import shutil
    shutil.rmtree(ck, ignore_errors=True)
    _log(f"  fill {ctx.name}/{oid} attempt {cur['attempt']} done in {cur['seconds_total']:.0f}s: {stc}; replays "
         f"{len(alt)} mismatch {cur['verify']['replay_mismatch']}")
    return cur


# ======================================================================== merge
DEP = ("qstat", "q_log", "target", "eps_req")


class _PR:
    """The attributes of a PeriodRun that build_table / replay_sample use."""

    def __init__(self, ctx: Ctx):
        self.name, self.g, self.hz = ctx.name, ctx.pr.g, ctx.pr.hz


def merge_partition(ctx: Ctx, o: dict, cfg: dict) -> dict:
    """New version of a partial partition (base values carried over bit for bit + filled values) or the new
    partition of a former BOUNDS_ONLY Oracle: <fill>/targets_<oid>.parquet, queries_<oid>.parquet,
    partition_<oid>.json. Preservation is checked cell by cell against the base table."""
    import polars as pl

    from hlhist.io import atomic_write_json, atomic_write_parquet

    from . import oracle_bnb as bb
    oid = o["oracle_id"]
    g = ctx.pr.g
    K = oracle_K(ctx, o)
    tr, G, refinfo = _reference(ctx, oid)
    G_log = math.log(G / oat.E0)
    st, Q, reasons, c_after = partition_queries(ctx, o, tr, cfg)
    n = len(Q["row"])
    res = _results(ctx, oid)
    if res is None:
        raise RuntimeError(f"{ctx.name}/{oid}: no fill results")
    OUT = np.zeros((n, bb.NOUT))
    OUT[:, 2] = -1
    src = np.full(n, "", dtype=object)
    if oid in PARTIAL:
        bq = pl.read_parquet(ctx.base / f"queries_{oid}.parquet")
        for i, c in enumerate(("q_lo", "q_hi", "status", "minutes", "max_live", "oob", "greedy")):
            OUT[:, i] = bq[c].to_numpy()
        src[:] = "base"
    qid = res["qid"].to_numpy()
    for i, c in enumerate(OUT_COLS):
        OUT[qid, i] = res[c].to_numpy()
    src[qid] = ["fill_" + a for a in res["attempt"].to_list()]
    if not (src != "").all():
        raise RuntimeError(f"{ctx.name}/{oid}: queries without a value source")
    df, counts, tgt, qst = oat.build_table(_PR(ctx), o, K, st, reasons, Q, OUT, G_log, cfg)
    pres = None
    if oid in PARTIAL:
        base = pl.read_parquet(ctx.base / f"targets_{oid}.parquet")
        pres = _preservation(base, df, Q["row"][qid])
        if not pres["ok"]:
            atomic_write_json(pres, ctx.fill / f"merge_{oid}.failed.json")
            raise RuntimeError(f"{ctx.name}/{oid}: merged table changes stored values: {pres}")
    fn_tab = ctx.fill / f"targets_{oid}.parquet"
    atomic_write_parquet(df, fn_tab)
    qs = pl.DataFrame({"decision_idx": Q["row"].astype(np.int32), "action": Q["action"], "kind": Q["kind"].astype(np.int8),
                       "q_lo": OUT[:, 0], "q_hi": OUT[:, 1], "status": OUT[:, 2].astype(np.int8),
                       "minutes": OUT[:, 3].astype(np.int32), "max_live": OUT[:, 4].astype(np.int32),
                       "oob": OUT[:, 5].astype(np.int64), "greedy": OUT[:, 6],
                       "source": pl.Series(src.tolist(), dtype=pl.Categorical)})
    atomic_write_parquet(qs, ctx.fill / f"queries_{oid}.parquet")
    att = _attempts(ctx, oid)
    okq = np.isin(OUT[:, 2], (bb.OK, bb.GREEDY_FALLBACK))
    if oid in PARTIAL:
        part = json.loads((ctx.base / f"partition_{oid}.json").read_text(encoding="utf-8"))
        part["base_partition"] = {"file": str(ctx.base / f"partition_{oid}.json"),
                                  "targets_sha256": _sha256(ctx.base / f"targets_{oid}.parquet"),
                                  "counts": part["counts"], "search": part["search"]}
    else:
        part = {"period": ctx.name, "oracle_id": oid, "aliases": o["aliases"], "f": o["f"], "h_min": o["h_min"],
                "h_eff": o["h_eff"], "K": K, "epsilon_semantics": cfg["epsilon_semantics"],
                "schema_version": cfg["schema_version"], "state_source": cfg["state_source"],
                "label_end_time": ctx.pr.per.manifest()["label_end_time"], "reference": refinfo,
                "reference_trades": int(len(tr)), "data_hash": ctx.pr.data_hash, "relaxed": {},
                "seconds_relaxed": sum(a.get("seconds_relaxed", 0.0) for a in att)}
    last = [a for a in att if a["status"] == "finished"]
    vrf = [a["verify"] for a in last]
    part.update(G_star=G, G_star_log=G_log, counts=counts,
                search={"queries": int(n), "filled_queries": int(len(qid)), "attempts": [a["attempt"] for a in att],
                        "overflow_final": int((~okq).sum()),
                        "status_final": {bb.STATUS_NAMES.get(int(k), str(k)): int(v)
                                         for k, v in zip(*np.unique(OUT[:, 2], return_counts=True))},
                        "seconds": sum(a.get("seconds_search", 0.0) for a in att),
                        "max_live_positions": float(OUT[:, 4].max()) if n else 0.0},
                verify={"audit_compare": next((v["audit_compare"] for v in vrf if v.get("audit_compare")), None),
                        "replays": sum(v["replays"] for v in vrf),
                        "replay_mismatch": sum(v["replay_mismatch"] for v in vrf),
                        "max_abs_rel_replay_vs_path": max((v["max_abs_rel_replay_vs_path"] for v in vrf), default=0.0),
                        "max_abs_log_table_vs_path": max((v["max_abs_log_table_vs_path"] for v in vrf), default=0.0),
                        "reference_action_checks": sum(v["reference_action_checks"] for v in vrf),
                        "max_abs_log_reference_vs_G": max((v["max_abs_log_reference_vs_G"] for v in vrf),
                                                          default=0.0)},
                fill={"attempts_file": str(ctx.fill / f"attempts_{oid}.json"), "queue_file":
                      str(ctx.fill / f"queue_{oid}.json"), "preservation": pres, "fill_code_hash": fill_code_hash(),
                      "git_commit": oat._git()},
                seconds_total=part.get("seconds_total", 0.0) + sum(a.get("seconds_total", 0.0) for a in att),
                peak_rss_gb_process=max([part.get("peak_rss_gb_process", 0.0)] + [a.get("peak_rss_gb", 0.0)
                                                                                    for a in att]),
                table_bytes=fn_tab.stat().st_size)
    atomic_write_json(part, ctx.fill / f"partition_{oid}.json")
    _log(f"  merge {ctx.name}/{oid}: rows {counts['rows_written']}, complete {counts['rows_complete']}, "
         f"failed queries {int((~okq).sum())}" + (f", preservation {pres['summary']}" if pres else ""))
    return part


def _preservation(base, new, filled_rows: np.ndarray) -> dict:
    """Cell-by-cell comparison of the merged table with the base table: rows without filled queries identical;
    in rows with filled queries only the value fields (qstat / q_log / target / eps_req) and row_complete may
    change, and a stored finite q_log / target never changes."""
    import polars as pl
    out = {"rows": int(new.height)}
    ok = base.height == new.height and base.columns == new.columns
    touched = np.zeros(new.height, bool)
    touched[filled_rows] = True
    tm = pl.Series(touched)
    ok &= bool(base.filter(~tm).equals(new.filter(~tm)))
    out["untouched_rows_identical"] = bool(ok)
    bt, nt = base.filter(tm), new.filter(tm)
    value_cols = {f"{a}_{d}" for a in ("keep", "close", "to_long", "to_short") for d in DEP} | {"row_complete"}
    other = [c for c in base.columns if c not in value_cols]
    out["touched_rows"] = int(touched.sum())
    out["touched_rows_other_fields_identical"] = bool(bt.select(other).equals(nt.select(other)))
    changed_stored = 0
    newly = 0
    for a in ("keep", "close", "to_long", "to_short"):
        for d in ("q_log", "target"):
            b, n_ = bt[f"{a}_{d}"].to_numpy(), nt[f"{a}_{d}"].to_numpy()
            bf = np.isfinite(b.astype(float))
            changed_stored += int((bf & ~(n_.astype(float) == b.astype(float))).sum())
            newly += int((~bf & np.isfinite(n_.astype(float))).sum())
    out["stored_values_changed"] = changed_stored
    out["new_values"] = newly
    out["ok"] = bool(ok and out["touched_rows_other_fields_identical"] and changed_stored == 0)
    out["summary"] = (f"untouched {new.height - out['touched_rows']} rows identical, {out['touched_rows']} rows "
                      f"touched, {newly} new values, {changed_stored} stored values changed")
    return out


# ======================================================================== final manifest + checks
def final_manifest(cfg: dict, reg: dict, ctxs: dict) -> dict:
    """data/results/oracle_targets/v1/final_manifest.json: the files of the finished set (targets, partition,
    queries) per period and Oracle with sha256, plus the check that the base files are unchanged."""
    from hlhist import config as hcfg
    from hlhist.io import atomic_write_json

    from . import oracle_common as oc
    root = hcfg.REPO_ROOT / cfg["run"]["out_root"]
    inv = json.loads((root / "inventory_before_fill.json").read_text(encoding="utf-8"))
    out = {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "fill_code_hash": fill_code_hash(), "git_commit": oat._git(),
           "config_hash": oc.config_hash("oracle_action_targets.json"), "periods": {}}
    for pname, ctx in ctxs.items():
        base_files = inv["periods"][pname]["files"]
        changed = [f for f, v in base_files.items() if not (ctx.base / f).exists() or
                   (ctx.base / f).stat().st_size != v["bytes"] or _sha256(ctx.base / f) != v["sha256"]]
        parts = {}
        for o in oat.oracle_list(reg):
            oid = o["oracle_id"]
            d = ctx.fill if (ctx.fill / f"targets_{oid}.parquet").exists() and oid in PARTIAL + NEW_REF else ctx.base
            srcn = ("base" if d == ctx.base else ("fill_merged" if oid in PARTIAL else "fill_new"))
            files = {k: d / f"{k}_{oid}.{ext}" for k, ext in (("targets", "parquet"), ("partition", "json"),
                                                              ("queries", "parquet"))}
            if not files["targets"].exists():
                parts[oid] = {"source": "missing"}
                continue
            parts[oid] = {"source": srcn, **{f"{k}_file": str(v) for k, v in files.items() if v.exists()},
                          "targets_sha256": _sha256(files["targets"]),
                          "rows": json.loads(files["partition"].read_text(encoding="utf-8"))["counts"]["rows_written"]}
        out["periods"][pname] = {"base_dir": str(ctx.base), "fill_dir": str(ctx.fill),
                                 "base_files_changed_since_inventory": changed, "partitions": parts,
                                 "period": ctx.pr.per.manifest()}
    atomic_write_json(out, root / "final_manifest.json")
    return out


def final_checks(cfg: dict, reg: dict, ctxs: dict, man: dict) -> dict:
    """All-row checks (oracle_targets_check.check_partition) of every partition of the final set, plus the
    contract fields (K, h_min, epsilon semantics) and the reference status."""
    import polars as pl

    from hlhist import config as hcfg
    from hlhist.io import atomic_write_json

    from . import oracle_targets_check as chk
    root = hcfg.REPO_ROOT / cfg["run"]["out_root"]
    res = {}
    for pname, ctx in ctxs.items():
        pm = ctx.pr.per.manifest()
        n, L = ctx.pr.g.n, ctx.pr.g.L
        end_ns = int(np.datetime64(pm["period_end"].replace("Z", "")).astype("datetime64[ns]").astype(np.int64))
        rows = {}
        for o in oat.oracle_list(reg):
            oid = o["oracle_id"]
            e = man["periods"][pname]["partitions"][oid]
            if e["source"] == "missing":
                rows[oid] = {"ok": False, "complete": False, "missing": True}
                continue
            part = json.loads(Path(e["partition_file"]).read_text(encoding="utf-8"))
            df = pl.read_parquet(e["targets_file"])
            r = chk.check_partition(df, part, n, L, end_ns, cfg["tolerance"]["q_log_exact"])
            K = oracle_K(ctx, o)
            r["contract"] = {"K": part["K"] == K, "h_min": part["h_min"] == o["h_min"] and part["h_eff"] == o["h_eff"],
                             "epsilon_semantics": part["epsilon_semantics"] == cfg["epsilon_semantics"],
                             "reference_exact": part["reference"].get("status") in ("EXACT", "TRIVIAL_FLAT"),
                             "periods_rows": part["counts"]["rows_expected"] == n}
            # preservation: base partitions = unchanged files of the inventory; merged partitions = the
            # cell-by-cell check of the merge (no stored value changed)
            if e["source"] == "base":
                r["contract"]["base_files_unchanged"] = not man["periods"][pname]["base_files_changed_since_inventory"]
            elif e["source"] == "fill_merged":
                r["contract"]["merge_preservation"] = bool((part.get("fill") or {}).get("preservation", {})
                                                           .get("ok"))
            r["contract"]["replay_mismatch_zero"] = int((part.get("verify") or {}).get("replay_mismatch", 0)) == 0
            r["ok"] = bool(r["ok"] and all(r["contract"].values()))
            r["complete"] = bool(r["complete"] and r["ok"])
            r["source"] = e["source"]
            rows[oid] = r
            _log(f"check {pname}/{oid} ({e['source']}): ok={r['ok']} complete={r['complete']} gaps "
                 f"{r.get('computation_gaps')}")
        res[pname] = {"period": pname, "partitions": rows, "all_ok": all(r.get("ok") for r in rows.values()),
                      "all_complete": all(r.get("complete") for r in rows.values()), "minutes": n,
                      "terminal_minute": L}
    atomic_write_json(res, root / "final_checks.json")
    return res


# ======================================================================== driver
def _setup(threads):
    import numba

    from . import oracle_common as oc
    from .market import load_frozen
    cfg = oc.load_config("oracle_action_targets.json")
    fam = oc.load_config("oracle_family.json")
    numba.set_num_threads(min(threads or cfg["run"]["threads"], numba.config.NUMBA_NUM_THREADS))
    reg = json.loads((oc.results_root() / "family" / "registry.json").read_text(encoding="utf-8"))
    return cfg, fam, reg, load_frozen()


def run(stage: str = "all", threads: int | None = None, periods=None, only=None,
        band_up: int | None = None, reason: str | None = None) -> int:
    cfg, fam, reg, m = _setup(threads)
    threads = threads or cfg["run"]["threads"]
    periods = periods or cfg["periods"]
    orcs = {o["oracle_id"]: o for o in oat.oracle_list(reg)}
    sel = [x for x in PARTIAL + NEW_REF if not only or x in only]
    ctxs = {p: Ctx(m, p, cfg, fam, reg) for p in periods}
    if stage == "repro":
        allc = ctxs if set(ctxs) == {"full", "calibration"} else {p: Ctx(m, p, cfg, fam, reg)
                                                                  for p in ("full", "calibration")}
        build_reproducers(allc, cfg, orcs)
        return 0
    for pname, ctx in ctxs.items():
        if stage in ("refs", "all"):
            for oid in NEW_REF:
                if oid in sel:
                    compute_reference(ctx, orcs[oid], cfg, threads)
        if stage in ("queue", "all"):
            for oid in sel:
                if oid in NEW_REF and not (ctx.fill / f"reference_{oid}.json").exists():
                    _log(f"  queue {pname}/{oid}: reference not computed yet")
                    continue
                build_queue(ctx, orcs[oid], cfg)
        if stage in ("fill", "all"):
            for oid in sel:
                if not (ctx.fill / f"queue_{oid}.json").exists():
                    _log(f"  fill {pname}/{oid}: no queue yet")
                    continue
                fill_partition(ctx, orcs[oid], cfg, threads, band_up, reason)
        if stage in ("merge", "all"):
            for oid in sel:
                if _results(ctx, oid) is None:
                    _log(f"  merge {pname}/{oid}: no fill results yet")
                    continue
                merge_partition(ctx, orcs[oid], cfg)
    if stage in ("check", "all"):
        if set(ctxs) != set(cfg["periods"]):
            ctxs = {p: Ctx(m, p, cfg, fam, reg) for p in cfg["periods"]}
        man = final_manifest(cfg, reg, ctxs)
        final_checks(cfg, reg, ctxs, man)
    if stage in ("report", "all"):
        from . import oracle_targets_report as rep
        rep.write(cfg)
    return 0
