"""Closed-position score and the hard close rule (trilevel_v1.rl.closed_score, v4 rescore 2026-11-28).

Synthetic markets go through the v4 path (target sides per decision row -> students.market_only.evaluate.execute ->
replay.py mtm_v2), and the expected score is computed independently from the market (open prices, tier-0 taker
rates straight from the fee schedule file, funding = -q * ref_px * rate). Tolerance fixed before running (as
tests/test_mtm_terminal.py): money |a - b| <= 1e-9 + 1e-12 |b| USDC; the stored-artefact test of trial 46 uses the
reported +-0.005 USDC rounding of -282.59."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from trilevel_v1 import oracle_budget as ob
from trilevel_v1.market import horizon
from trilevel_v1.replay import replay
from trilevel_v1.rl import closed_score as CS
from trilevel_v1.students.market_only import evaluate as EV

from test_oracle_v1 import NS_MIN, T_2025, _fee_json, close_enough, mk


def run(px, sides, settle=()):
    """Execute target sides (one per decision row) on a synthetic market as v4 does; return (score, replay, market)."""
    m = mk(px, settle=settle)
    hz = horizon(m)
    g = ob.prepare(hz, terminal="mtm_v2")
    sides = np.asarray(sides, np.int8)
    assert len(sides) == g.L
    ex = EV.execute(g, EV.full_targets(g.n, np.arange(g.L), sides), 0)
    rep = replay(hz, ex["trades"], g.equity0, run_id="t", terminal="mtm_v2")
    return CS.seed_score(rep.trades, rep.summary, g.equity0), rep, m


def fee(m, j, q):
    return _fee_json(int(m.t_ns[j]))[0] * abs(q * m.open[j])


def settle_at(k, rate, ref=100_000.0):
    return (T_2025 + k * NS_MIN + 5_000_000, rate, ref)     # strictly inside minute k (after its open)


PX = [100_000, 100_400, 100_900, 100_300, 99_800, 99_500, 100_200, 100_700, 101_500, 100_900, 100_100, 100_600]


# ---------------------------------------------------------------- 1. FLAT and one opening held to the end
def test_flat_and_single_open_get_the_same_penalty():
    flat, _, _ = run(PX, [0] * (len(PX) - 1))
    hold, _, _ = run(PX, [1] * (len(PX) - 1), settle=[settle_at(5, 1e-4)])
    assert flat["closes"] == 0 and hold["closes"] == 0 and hold["open_at_end"] and hold["openings"] == 1
    assert flat["score_usdc"] == 0.0 and hold["score_usdc"] < 0            # entry fee + negative funding only
    tf = CS.trial_score({"37": flat, "38": flat, "39": flat})
    th = CS.trial_score({"37": hold, "38": hold, "39": hold})
    assert tf["status"] == th["status"] == CS.INADMISSIBLE and tf["value"] is None and th["value"] is None
    assert CS.rank_key(1, tf)[:2] == CS.rank_key(2, th)[:2]               # one common penalty
    # an admissible configuration that loses money ranks above both
    trade, _, _ = run(PX, [1, 1, 0, 0, -1, -1, 0, 0, 0, 0, 0])
    tt = CS.trial_score({"37": trade, "38": trade, "39": trade})
    assert tt["admissible"] and tt["value"] < 0
    r = CS.ranking({1: tf, 2: th, 3: tt})
    assert r == [(3, 1), (1, None), (2, None)] and CS.winner({1: tf, 2: th, 3: tt}) == 3
    assert CS.winner({1: tf, 2: th}) is None                               # no admissible trial -> no winner


# ---------------------------------------------------------------- 2. stored trial 46 of v4
V4 = Path(__file__).resolve().parents[2] / "TrilevelOptTrader-mlp4" / "data" / "rl" / "runs" / "mlp_oracle_v4"


@pytest.mark.skipif(not (V4 / "ledger.json").exists(), reason="v4 artefacts not on this machine")
def test_trial46_stored_replays():
    from trilevel_v1.rl import mlp_oracle4_rescore as R
    mk_ = R.Market()
    t46 = [t for t in json.loads((V4 / "ledger.json").read_text())["trials"] if t["number"] == 46][0]
    per = {}
    for s in ("37", "38", "39"):
        sc, rep_chk = R.rescore_seed(mk_, Path(t46["seeds"][s]["dir"]))
        assert rep_chk["ok"], rep_chk
        assert sc["closes"] == 0 and sc["openings"] == 1 and sc["open_side"] == 1
        assert abs(sc["score_usdc"] - (-282.59)) <= 0.005
        assert close_enough(sc["score_usdc"], -sc["fee_open"] + sc["funding_open"]) and sc["funding_open"] < 0
        per[s] = sc
    ts = CS.trial_score(per)
    assert ts["status"] == CS.INADMISSIBLE and ts["value"] is None and ts["violating_seeds"] == ["37", "38", "39"]


# ---------------------------------------------------------------- 3. close to FLAT and close at a reversal
def test_close_to_flat_and_reversal_close():
    # decisions at rows 0..10 -> position after the open of row + 1
    # LONG opens at 1, FLAT closes at 3 (fill_exit); SHORT opens at 5, LONG reversal at 7 (fill_reverse_close of the
    # SHORT + new LONG), FLAT at 9 closes the LONG: 3 closes, 3 openings, nothing open at the end
    sides = [1, 1, 0, 0, -1, -1, 1, 1, 0, 0, 0]
    sc, rep, m = run(PX, sides, settle=[settle_at(2, 2e-4), settle_at(6, -3e-4), settle_at(8, 1e-4)])
    T = rep.trades
    et = rep.ledger.filter(pl.col("event_type") != "funding")["event_type"].to_list()
    assert et == ["fill_entry", "fill_exit", "fill_entry", "fill_reverse_close", "fill_reverse_open", "fill_exit"]
    assert sc["closes"] == 3 and sc["openings"] == 3 and not sc["open_at_end"]
    exp = 0.0
    for (j, e, s), q in zip([(1, 3, 1), (5, 7, -1), (7, 9, 1)], T["qty"].to_list()):
        assert np.sign(q) == s
        fund = sum(-q * ref * rate for ts, rate, ref in zip(m.settle_ns, m.rate, m.ref_px)
                   if m.t_ns[j] < ts < m.t_ns[e])
        exp += q * (m.open[e] - m.open[j]) - fee(m, j, q) - fee(m, e, q) + fund
    assert close_enough(sc["score_usdc"], exp)
    assert close_enough(sc["score_usdc"], sc["pnl_mtm_usdc"])                # nothing open: equals the ledger PnL


# ---------------------------------------------------------------- 4. open last position after an earlier close
@pytest.mark.parametrize("rate", [2e-4, -2e-4])          # LONG: positive rate = funding paid, negative = received
@pytest.mark.parametrize("after", ["up", "down"])        # price move of the open position after its entry
def test_open_last_position_counts_fee_and_negative_funding_only(rate, after):
    base = PX[:7]                                         # identical up to the last entry (open of row 6)
    tail = [101_000, 102_500, 103_000, 104_000, 105_000] if after == "up" else \
        [99_000, 97_500, 97_000, 96_000, 95_000]
    px = base + tail
    sides = [1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1]             # LONG 1->3 closed, LONG from 6 held to the end
    sc, rep, m = run(px, sides, settle=[settle_at(2, 1e-4), settle_at(9, rate)])
    assert sc["closes"] == 1 and sc["open_at_end"] and sc["open_side"] == 1
    q1, q2 = rep.trades["qty"].to_list()
    f_closed = -q1 * 100_000.0 * 1e-4
    f_open = -q2 * 100_000.0 * rate
    assert close_enough(sc["funding_open"], f_open) and (f_open < 0) == (rate > 0)
    exp = q1 * (m.open[3] - m.open[1]) - fee(m, 1, q1) - fee(m, 3, q1) + f_closed - fee(m, 6, q2) + min(0.0, f_open)
    assert close_enough(sc["score_usdc"], exp)
    assert sc["unrealized_open"] != 0.0 and (sc["unrealized_open"] > 0) == (after == "up")
    # the score is the same for both price paths after the entry (q2 is sized before them)
    other = PX[:7] + ([99_000, 97_500, 97_000, 96_000, 95_000] if after == "up" else
                      [101_000, 102_500, 103_000, 104_000, 105_000])
    sc2, _, _ = run(other, sides, settle=[settle_at(2, 1e-4), settle_at(9, rate)])
    assert sc2["score_usdc"] == sc["score_usdc"] and sc2["pnl_mtm_usdc"] != sc["pnl_mtm_usdc"]


# ---------------------------------------------------------------- 5. one seed without closes excludes the configuration
def test_one_seed_without_closes_excludes_the_configuration():
    good, _, _ = run(PX, [1, 1, 0, 0, -1, -1, 0, 0, 0, 0, 0])
    held, _, _ = run(PX, [1] * (len(PX) - 1))
    a = CS.trial_score({"37": good, "38": held, "39": good})
    assert a["status"] == CS.INADMISSIBLE and a["violating_seeds"] == ["38"] and a["value"] is None
    assert a["constraint"] == 1.0 and a["accounting_mean"] == pytest.approx(
        (2 * good["score_usdc"] + held["score_usdc"]) / 3, abs=1e-9)
    loser = dict(good, score_usdc=good["score_usdc"] - 500.0)
    b = CS.trial_score({"37": loser, "38": loser, "39": loser})
    assert b["admissible"] and b["constraint"] <= 0
    assert CS.winner({0: a, 1: b}) == 1


# ---------------------------------------------------------------- 6. constraint for the next study's TPE
def test_optuna_constraint_puts_inadmissible_trials_below():
    optuna = pytest.importorskip("optuna")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(n_startup_trials=2, seed=37))
    for v, c in ((100.0, 0), (-50.0, 1), (-80.0, 3)):                      # best accounting value has 0 closes
        t = st.ask()
        t.suggest_float("x", 0, 1)
        seed = {"score_usdc": v, "closes": c}
        CS.set_optuna_constraint(t, CS.trial_score({"37": seed, "38": seed, "39": seed}))
        st.tell(t, v)
    assert st.trials[0].system_attrs["constraints:" + CS.CONSTRAINT_KEY] == 1.0
    assert st.best_trial.number == 1                                          # feasible trials only
    t = st.ask()                                                              # TPE proposal with constraints works
    t.suggest_float("x", 0, 1)
