"""Rescore of the stored rl_mlp_oracle_v4 trials with the closed-position score (trilevel_v1.rl.closed_score).

    python -m trilevel_v1.rl.mlp_oracle4_rescore run [--workers N]   # 100 trials x 3 seeds + v3 trial 82 + FLAT
    python -m trilevel_v1.rl.mlp_oracle4_rescore report              # reports/rl_mlp_oracle_v4_rescore.md + csv

No training. The stored trades.parquet / result.json hold the executed trades and the replay totals, but not the
split of price PnL, fees and funding per position, so every seed is replayed again from its stored prediction
(argmax sides, sha256 checked against result.json) with the original v4 code (this branch starts at 4ff6524):
students.market_only.evaluate.execute on the same eval-market grid, booked by replay.py in mtm_v2. Before it is
scored, every seed must reproduce exactly the stored trades (entry, exit, side, terminal) and the stored PnL, fees,
funding, trades, openings, real closes and reversals. Read-only on the v4 run; output in this worktree.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

from . import closed_score as CS
from . import data as rldata

V4_RUN = Path(os.environ.get("TRILEVEL_MLP_V4_RUN", rldata.WT_ROOT.parent / "TrilevelOptTrader-mlp4" / "data" / "rl"
                             / "runs" / "mlp_oracle_v4"))
OUT = rldata.RL_ROOT / "runs" / "mlp_oracle_v4_rescore"
SEEDS = ("37", "38", "39")
FIELDS = ("pnl_usdc", "fees", "funding", "trades", "openings", "closes_real", "reversals")


def _j(p: Path):
    return json.loads(Path(p).read_text(encoding="utf-8")) if Path(p).exists() else None


def _jw(obj, p: Path) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=float), encoding="utf-8")
    os.replace(tmp, p)


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class Market:
    """Replay grid of v4 (students/v1/40994b2729a1 eval_market.npz, [2026-08-01, 2026-11-03), mtm_v2)."""

    def __init__(self):
        from trilevel_v1 import oracle_budget as ob
        from trilevel_v1.market import horizon
        from trilevel_v1.students import common as SC
        from . import mlp_oracle as V1
        m = SC.load_eval_market(V1.EVAL_MARKET_RUN / "eval_market.npz")
        self.hz = horizon(m)
        self.g = ob.prepare(self.hz, terminal="mtm_v2")
        if self.g.equity0 != 10000.0:
            raise RuntimeError("equity0")
        self.dec = np.arange(self.g.L, dtype=np.int64)


def replay_sides(mk: Market, sides: np.ndarray, label: str):
    """v4 execution + booking of target sides; returns (execution, replay result, reproduced v4 fields)."""
    from trilevel_v1.replay import replay
    from trilevel_v1.students.market_only import evaluate as EV
    from trilevel_v1.students.revalue import summarize
    from trilevel_v1.students.tp_run import n_reversals
    g = mk.g
    ex = EV.execute(g, EV.full_targets(g.n, mk.dec, sides), 0)
    rep = replay(mk.hz, ex["trades"], g.equity0, run_id=label, terminal="mtm_v2")
    S = summarize(mk.hz, rep, g.equity0)
    tr = ex["trades"]
    fields = {"pnl_usdc": S["equity_final"] - S["equity0"], "fees": S["fees"], "funding": S["funding"],
              "trades": int(len(tr)), "openings": int(S["n_openings"]), "closes_real": int(S["n_closes"]),
              "reversals": n_reversals(tr)}
    if int(S["n_entries_refused"]):                  # v4 economics check (executor refusals are normal KEEPs)
        raise RuntimeError(f"{label}: entries refused by the replay")
    return ex, rep, fields


def rescore_seed(mk: Market, d: Path) -> tuple[dict, dict]:
    """Replay one stored seed from its prediction, check the reproduction, return (seed score, check)."""
    res = _j(d / "result.json")
    if not (res and res.get("complete")):
        raise RuntimeError(f"{d}: no complete result")
    psha = sha_file(d / "prediction.parquet")
    sides = pl.read_parquet(d / "prediction.parquet", columns=["side"])["side"].to_numpy().astype(np.int8)
    ex, rep, f = replay_sides(mk, sides, d.name)
    st = pl.read_parquet(d / "trades.parquet")
    tr = ex["trades"]
    stored = res["replay"]
    chk = {"prediction_sha_equal": psha == res["prediction_sha256"], "decision_rows": len(sides) == mk.g.L,
           "trades_equal": (st.height == len(tr) and np.array_equal(st["entry_idx"].to_numpy(), tr["entry"])
                            and np.array_equal(st["exit_idx"].to_numpy(), tr["exit"])
                            and np.array_equal(st["side"].to_numpy(), tr["side"])
                            and np.array_equal(st["terminal"].to_numpy(), tr["terminal"]))}
    for k in FIELDS:
        chk[f"{k}_equal"] = f[k] == stored[k]
    chk["ok"] = bool(all(chk.values()))
    if not chk["ok"]:
        raise RuntimeError(f"{d}: stored replay not reproduced: {chk}")
    sc = CS.seed_score(rep.trades, rep.summary, mk.g.equity0)
    if sc["closes"] != stored["closes_real"]:
        raise RuntimeError(f"{d}: closes {sc['closes']} != stored closes_real {stored['closes_real']}")
    sc["old_pnl_usdc"] = float(stored["pnl_usdc"])
    sc["trades"] = int(stored["trades"])
    sc["reversals"] = int(stored["reversals"])
    sc["executor_refused_rows"] = int(ex["refused_rows"])
    sc["refused_rows_executor"] = int(ex["refused_rows"])
    sc["dir"] = str(d)
    return sc, chk


# ================================================================================================ run
_MK = None


def _work(item):
    global _MK
    if _MK is None:
        _MK = Market()
    key, d = item
    t0 = time.perf_counter()
    sc, chk = rescore_seed(_MK, Path(d))
    return key, sc, chk, time.perf_counter() - t0


def items() -> list:
    led = _j(V4_RUN / "ledger.json")
    if len(led["trials"]) != 100 or [t["number"] for t in led["trials"]] != list(range(100)):
        raise RuntimeError("v4 ledger does not hold exactly trials 0-99")
    ref = _j(V4_RUN / "reference_t82.json")
    out = [(("t", t["number"], s), t["seeds"][s]["dir"]) for t in led["trials"] for s in SEEDS]
    out += [(("ref82", 82, s), ref["seeds"][s]["dir"]) for s in SEEDS]
    return out


def run(workers: int = 1) -> dict:
    from trilevel_v1.featgen.campaign4 import high_qos
    high_qos()
    t0 = time.perf_counter()
    led = _j(V4_RUN / "ledger.json")
    ref = _j(V4_RUN / "reference_t82.json")
    if not (ref and ref["check"]["ok"]):
        raise RuntimeError("v4 reference_t82 check not ok")
    its = items()
    per: dict = {}
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            for key, sc, chk, s in pool.map(_work, its, chunksize=4):
                per[key] = (sc, chk)
                print(f"{key} score {sc['score_usdc']:.2f} closes {sc['closes']} ({s:.1f}s)", flush=True)
    else:
        for it in its:
            key, sc, chk, s = _work(it)
            per[key] = (sc, chk)
            print(f"{key} score {sc['score_usdc']:.2f} closes {sc['closes']} ({s:.1f}s)", flush=True)
    mk = _MK or Market()
    _, frep, ff = replay_sides(mk, np.zeros(mk.g.L, np.int8), "flat")
    flat_stored = _j(V4_RUN / "flat.json")
    flat_chk = {k: ff[k] == flat_stored[k] for k in FIELDS}
    if not all(flat_chk.values()):
        raise RuntimeError(f"FLAT not reproduced {flat_chk}")
    flat = CS.seed_score(frep.trades, frep.summary, mk.g.equity0)

    def trial(kind, number, meta):
        seeds = {s: per[(kind, number, s)][0] for s in SEEDS}
        ts = CS.trial_score(seeds)
        return {"number": number, **meta, "old_value": float(np.mean([v["old_pnl_usdc"] for v in seeds.values()])),
                **ts, "seeds": seeds, "reproduction": {s: per[(kind, number, s)][1] for s in SEEDS}}

    trials = {t["number"]: trial("t", t["number"], {"phase": t["phase"], "cfg_id": t["cfg_id"],
                                                     "params": t["params"], "old_place_rule": "mean net PnL mtm_v2"})
              for t in led["trials"]}
    rank = CS.ranking({n: trials[n] for n in trials})
    for n, place in rank:
        trials[n]["place"] = place
    old = sorted(trials, key=lambda n: (-trials[n]["old_value"], n))
    for i, n in enumerate(old):
        trials[n]["old_place"] = i + 1
    r82 = trial("ref82", 82, {"cfg_id": ref["cfg_id"], "params": ref["params"], "source": "v3 trial 82, outside "
                              "the budget (reference_t82)"})
    adm = [n for n in trials if trials[n]["admissible"]]
    out = {"t": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "rule": CS.RULE, "min_closes": CS.MIN_CLOSES,
           "tolerance_usdc": CS.TOL_USDC, "v4_run": str(V4_RUN), "v4_ledger_sha256": sha_file(V4_RUN / "ledger.json"),
           "replay_utc": ["2026-08-01T00:00:00Z", "2026-11-03T00:00:00Z"],
           "code_sha256": {p: sha_file(Path(__file__).parent / p) for p in ("closed_score.py",
                                                                           "mlp_oracle4_rescore.py")},
           "reproduced_seeds": sum(1 for v in per.values() if v[1]["ok"]), "seeds_total": len(per),
           "flat": {**flat, "reproduction": flat_chk, "status": CS.INADMISSIBLE if flat["closes"] < CS.MIN_CLOSES
                    else CS.ADMISSIBLE},
           "admissible": len(adm), "admissible_beat_flat": sum(1 for n in adm if trials[n]["value"] > flat["score_usdc"]),
           "winner": CS.winner({n: trials[n] for n in trials}), "reference_t82": r82,
           "trials": [trials[n] for n in sorted(trials)], "wall_s": time.perf_counter() - t0}
    _jw(out, OUT / "rescore.json")
    print(f"admissible {out['admissible']}/100, beat FLAT {out['admissible_beat_flat']}, winner {out['winner']}")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m trilevel_v1.rl.mlp_oracle4_rescore")
    ap.add_argument("cmd", choices=["run", "report"])
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        run(a.workers)
    else:
        from . import mlp_oracle4_rescore_report as RR
        RR.write()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
