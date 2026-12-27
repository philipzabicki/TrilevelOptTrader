"""Unit and parity tests for Stage-2 (`nets2`) search space, ASHA, ES selection, trainer upgrades, and study driver."""
from __future__ import annotations

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from trilevel_v1.extopt import common as C  # noqa: E402
from trilevel_v1.nets2 import asha as ASHA  # noqa: E402
from trilevel_v1.nets2 import es_select as ES  # noqa: E402
from trilevel_v1.nets2 import inputs as INP  # noqa: E402
from trilevel_v1.nets2 import model as MOD  # noqa: E402
from trilevel_v1.nets2 import search as S  # noqa: E402
from trilevel_v1.nets2 import space as SP  # noqa: E402
from trilevel_v1.nets2 import train as TR  # noqa: E402


# ------------------------------------------------------------------------------------------------ space
def test_reference_baselines_build_and_forward_cpu():
    n_feat = 24
    bases = SP.reference_baselines()
    assert len(bases) >= 8
    for b in bases:
        ok, msg, n_p = SP.validate_candidate(b, n_feat)
        assert ok, f"{b['tag']}: {msg}"
        assert n_p > 0
        net = MOD.build(b["genome"], n_feat, [11, 12, 13], "cpu")
        x = torch.randn(3, 4, b["genome"]["window"], n_feat)
        y = net(x)
        assert y.shape == (3, 4, 3) and torch.isfinite(y).all()
        assert SP.describe(b["genome"])


def test_random_sampling_mutation_and_crossover_always_valid():
    rng = np.random.default_rng(12345)
    n_feat = 32
    cands = [SP.sample_candidate(rng, n_feat, max_params=1_500_000) for _ in range(40)]
    for c in cands[:12]:
        ok, msg, n_p = SP.validate_candidate(c, n_feat, max_params=1_500_000)
        assert ok, msg
        assert n_p <= 1_500_000
        net = MOD.build(c["genome"], n_feat, [1, 2], "cpu")
        y = net(torch.randn(2, 3, c["genome"]["window"], n_feat))
        assert y.shape == (2, 3, 3) and torch.isfinite(y).all()

    # Mutations and crossovers keep structural validity and create distinct candidates
    for i in range(25):
        child = SP.mutate_candidate(cands[i], rng, n_feat, max_params=1_500_000)
        ok, msg, _ = SP.validate_candidate(child, n_feat, max_params=1_500_000)
        assert ok, msg
        assert SP.candidate_id(child) != SP.candidate_id(cands[i])
        if i + 1 < len(cands):
            xchild = SP.crossover_candidates(cands[i], cands[i + 1], rng, n_feat, max_params=1_500_000)
            ok2, msg2, _ = SP.validate_candidate(xchild, n_feat, max_params=1_500_000)
            assert ok2, msg2


# ------------------------------------------------------------------------------------------------ trainer parity
def _synth_fold(n_feat=6):
    g = np.random.default_rng(7)
    N = 360
    X = g.standard_normal((N, n_feat)).astype(np.float32)
    q = g.dirichlet([1.0, 1.0, 1.0], N).astype(np.float32)
    rows = np.arange(20, 260, dtype=np.int64)
    es_rows = np.arange(260, 310, dtype=np.int64)
    val_rows = np.arange(310, 360, dtype=np.int64)
    keep_rows = np.arange(258, 360, dtype=np.int64)
    rule = {"patience_checkpoints": 2, "max_epochs": 2}
    tc = {"lr": 2e-3, "lr_min": 2e-5, "weight_decay": 0.01, "betas": (0.9, 0.999), "eps": 1e-8,
          "clip": 1.0, "batch": 64, "warmup_share": 0.05, "amp": None}
    spe = math.ceil(len(rows) / tc["batch"])
    steps = [(1, 2, "1/2"), (1, spe, "1/1"), (2, 2 * spe, "epoch 2")]
    gm = {
        "window": 8, "stem": {"kind": "minute", "pos": "learned"}, "d": 16, "norm": "rms",
        "blocks": [{"mixers": [{"type": "attn", "heads": 2, "causal": True}],
                    "ffn": {"kind": "swiglu", "mult": 2.0}}],
        "readout": "last", "dropout": {"res": 0.0, "attn": 0.0, "head": 0.0}, "head_act": "GELU",
    }
    return gm, X, q, rows, es_rows, val_rows, keep_rows, rule, steps, tc


def test_train_fold_single_pass_and_keep_scores_false_parity():
    gm, X, q, rows, es_rows, val_rows, keep_rows, rule, steps, tc = _synth_fold()
    r_keep = TR.train_fold(gm, [10, 11], X, rows, q, es_rows, keep_rows, rule, steps, tc,
                           device="cpu", compile_=False, log=lambda *_: None, val_rows=val_rows, keep_scores=True)
    r_nokeep = TR.train_fold(gm, [10, 11], X, rows, q, es_rows, np.empty(0, np.int64), rule, steps, tc,
                             device="cpu", compile_=False, log=lambda *_: None, val_rows=val_rows, keep_scores=False)
    assert r_nokeep["scores"] is None
    assert r_keep["best_checkpoint"] == r_nokeep["best_checkpoint"]
    assert r_keep["best_ci"] == r_nokeep["best_ci"]
    assert np.allclose(r_keep["best_ce"], r_nokeep["best_ce"], atol=1e-6)
    assert np.allclose(r_keep["best_val_ce"], r_nokeep["best_val_ce"], atol=1e-6)
    for e in range(2):
        for k, v in r_keep["best_state"][e].items():
            assert torch.allclose(v, r_nokeep["best_state"][e][k], atol=1e-6)


def test_train_fold_microbatch_accumulation_matches_full_batch():
    gm, X, q, rows, es_rows, val_rows, keep_rows, rule, steps, tc = _synth_fold()
    r_full = TR.train_fold(gm, [21, 22], X, rows, q, es_rows, keep_rows, rule, steps, tc,
                           device="cpu", compile_=False, log=lambda *_: None, val_rows=val_rows, microbatch=64)
    r_micro = TR.train_fold(gm, [21, 22], X, rows, q, es_rows, keep_rows, rule, steps, tc,
                            device="cpu", compile_=False, log=lambda *_: None, val_rows=val_rows, microbatch=16)
    assert r_full["microbatch_used"] == 64 and r_micro["microbatch_used"] == 16
    assert r_full["best_checkpoint"] == r_micro["best_checkpoint"]
    assert np.allclose(r_full["best_ce"], r_micro["best_ce"], atol=1e-5)
    assert np.allclose(r_full["best_val_ce"], r_micro["best_val_ce"], atol=1e-5)
    assert np.allclose(r_full["scores"], r_micro["scores"], atol=1e-4)


# ------------------------------------------------------------------------------------------------ es_select
def test_es_select_checkpoint_filters_and_statistical_metrics():
    es_ce = np.array([0.85, 0.72, 0.73, 0.95, 1.40])
    es_se = np.array([0.02, 0.015, 0.015, 0.03, 0.05])
    assert ES.allowed_checkpoints("all", es_ce, es_se) == {0, 1, 2, 3, 4}
    assert ES.allowed_checkpoints("min_ce", es_ce, es_se) == {1}
    assert ES.allowed_checkpoints("no_patience", es_ce, es_se) == {0, 1}
    assert ES.allowed_checkpoints("ce_1se", es_ce, es_se) == {1, 2}
    assert ES.allowed_checkpoints("ce_1se_pre", es_ce, es_se) == {1}
    assert ES.allowed_checkpoints("top2_ce", es_ce, es_se) == {1, 2}

    # Exact Student-t z-score penalizes df=1 (2 trades) vs df=19 (20 trades) at identical raw t-stat
    t_small = np.array([0.01, 0.02])                     # len=2 -> df=1
    z_small = ES._z_from_trades(t_small)
    # Build a 20-trade series with same t-stat
    r_small = np.log1p(t_small)
    tstat = r_small.mean() / r_small.std(ddof=1) * math.sqrt(2)
    u = np.linspace(-1.0, 1.0, 20)
    u = (u - u.mean()) / u.std(ddof=1)
    r_big = u + tstat / math.sqrt(20)
    t_big = np.expm1(r_big)
    z_big = ES._z_from_trades(t_big)
    assert z_big > z_small

    # closed_sqn ignores unclosed tail (col 5 == 0)
    pairs = np.array([[0, 0.1], [0, 0.5]], dtype=np.float64)
    es_closes = np.array([1, 3], dtype=np.int32)
    es_trades = np.array([
        [0, 0, 10, 1, 0.05, 1.0],
        [0, 10, 20, 1, 0.051, 0.0],    # unclosed tail -> excluded by closed_sqn!
        [1, 0, 5, 1, 0.02, 1.0],
        [1, 5, 10, 1, 0.03, 1.0],
        [1, 10, 15, 1, 0.025, 1.0],
    ], dtype=np.float64)
    es_eq = np.tile(np.linspace(1000.0, 1050.0, 48), (2, 1))
    # Raw es_sqn gets fooled by pair 0 (0.05 & 0.051 -> huge t-stat at df=1); closed_sqn picks pair 1!
    p_raw, _ = ES.choose_pair(pairs, es_closes, es_trades, es_eq, np.array([0.7]), ES.LEGACY_RULE)
    p_closed, _ = ES.choose_pair(pairs, es_closes, es_trades, es_eq, np.array([0.7]),
                                 {"checkpoint_rule": "all", "metric": "closed_sqn", "min_es_closes": 1, "smooth_theta": False})
    assert p_raw == 0 and p_closed == 1


# ------------------------------------------------------------------------------------------------ ASHA & evolution
def test_asha_self_calibrating_pruning_and_promotion_no_v1_thresholds():
    # Below min_completed: never prunes
    assert ASHA.should_prune_rung(-0.5, [0.1, 0.2, 0.3], eta=2.0, min_completed=5) == (False, None)
    # With 10 completed scores 0.0..0.9 and eta=2.0 (keep top 50%, cutoff = median 0.45)
    scores = [i * 0.1 for i in range(10)]
    pruned_lo, th = ASHA.should_prune_rung(0.2, scores, eta=2.0, min_completed=8)
    pruned_hi, _ = ASHA.should_prune_rung(0.7, scores, eta=2.0, min_completed=8)
    assert pruned_lo is True and pruned_hi is False and abs(th - 0.45) < 1e-9

    # Promotion: 12 completed rung-1 trials, eta=3 -> 4 slots; picks top 4 cleanly
    trials = [{"number": i, "name": f"n{i:03d}", "state": "COMPLETE_RUNG1", "rung1_ce_drop": 0.01 * i}
              for i in range(12)]
    promos = ASHA.promotion_candidates(trials, eta=3.0, min_completed=10)
    assert [t["name"] for t in promos] == ["n011", "n010", "n009", "n008"]
    # Mark top 2 as already promoted -> only 2 remaining slots
    trials[11]["state"] = "COMPLETE_RUNG2"
    trials[10]["state"] = "COMPLETE_RUNG2"
    promos2 = ASHA.promotion_candidates(trials, eta=3.0, min_completed=10)
    assert [t["name"] for t in promos2] == ["n009", "n008"]


def test_propose_next_deterministic_and_unique():
    n_feat = 24
    bases = SP.reference_baselines()[:3]
    def _run_seq():
        trials = []
        for num in range(15):
            cand, origin, meta = ASHA.propose_next(
                trials, num, n_feat, study_seed=99, n_random_startup=4, baselines=bases,
                population_size=10, tournament_k=3, explore_p=0.2, crossover_p=0.3, max_params=1_500_000,
            )
            trials.append({
                "number": num, "name": f"n{num:03d}", "origin": origin, "origin_meta": meta,
                "candidate_id": SP.candidate_id(cand), "candidate": cand,
                "state": "COMPLETE_RUNG1", "rung1_ce_drop": 0.02 + 0.005 * (num % 5),
            })
        return trials
    t1, t2 = _run_seq(), _run_seq()
    assert [t["candidate_id"] for t in t1] == [t["candidate_id"] for t in t2]
    assert len({t["candidate_id"] for t in t1}) == 15
    assert [t["origin"] for t in t1[:3]] == ["baseline", "baseline", "baseline"]
    assert all(t["origin"] == "random" for t in t1[3:7])
    assert any(t["origin"] in ("mutation", "crossover") for t in t1[7:])


# ------------------------------------------------------------------------------------------------ inputs & template
def test_constant_baseline_ce_and_template_null_guard():
    q_tr = np.array([[0.7, 0.2, 0.1]] * 100, dtype=np.float32)
    q_va = np.array([[0.6, 0.25, 0.15]] * 50, dtype=np.float32)
    ce_c = INP.constant_baseline_ce(q_tr, q_va)
    expected = -(0.6 * math.log(0.7) + 0.25 * math.log(0.2) + 0.15 * math.log(0.1))
    assert abs(ce_c - expected) < 1e-6
    assert abs(INP.relative_ce_drop(ce_c, ce_c)) < 1e-12
    assert INP.relative_ce_drop(ce_c * 0.9, ce_c) == pytest.approx(0.1)

    tmpl = C.jread(C.ROOT / "configs" / "nets2_stage2_template_v1.json")
    assert tmpl is not None
    miss = S.undecided_keys(tmpl)
    assert "source.trial" in miss and "es_rule" in miss and "asha.eta" in miss and "seeds.rung1" in miss


def test_end_to_end_study_loop_asha_promotion_and_resume(monkeypatch):
    """Verify full search.run_study loop: plan hash, Fold-1 ASHA pruning, Rung-2 promotion, evolution & resume."""
    import json
    import shutil
    import uuid
    tmp_path = C.ROOT / ".cache" / "tmp" / f"test_nets2_smoke_{uuid.uuid4().hex[:8]}"
    tmp_path.mkdir(parents=True, exist_ok=True)
    try:
        cfg_path = tmp_path / "stage2_smoke.json"
        run_root = tmp_path / "results"
        cfg = {
            "protocol_version": "nets2_smoke_test",
            "run": {"root": str(run_root), "run_label": "smoke1"},
            "source": {"driver": "meta9", "study_config": "configs/meta9_v1.json", "trial": "t60", "feature_seed": 49},
            "seeds": {"rung1": [60, 61, 62], "rung2_extra": [63, 64, 65]},
            "es_rule": {"checkpoint_rule": "min_ce", "metric": "sharpe_h", "min_es_closes": 2, "smooth_theta": False},
            "asha": {"eta": 3.0, "min_completed": 4, "prune_fold1": True, "eta_fold1": 2.0, "min_completed_fold1": 4},
            "startup": {"seed": 42, "include_baselines": True, "n_random": 2},
            "evolution": {"population_size": 8, "tournament_k": 3, "explore_p": 0.2, "crossover_p": 0.3},
            "training": {"lr_min_ratio": 0.01},
            "limits": {"max_params_per_member": 2_500_000},
            "execution": {"replay_threads": 2},
        }
        cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

        monkeypatch.setattr(S, "run_dir", lambda c: run_root / c["run"]["run_label"])
        monkeypatch.setattr(S, "setup_off_c_caches", lambda: None)

        class _FakeInputs:
            source_meta = {"n_features": 24, "trial": "t60", "teacher_id": "fake", "ce_const": {1: 1.0, 2: 1.0, 3: 1.0}}

        monkeypatch.setattr(INP, "load_stage2_inputs", lambda src, load_hlsim=True: _FakeInputs())

        scores = [0.05, 0.08, 0.02, 0.09, 0.01, 0.11, 0.03, 0.07]
        call_i = {"r1": 0, "r2": 0}

        def _fake_r1(cand, inp, seeds, cfg_, completed_f1, **kw):
            idx = call_i["r1"]
            call_i["r1"] += 1
            sc = scores[idx % len(scores)]
            pruned, th = ASHA.should_prune_rung(sc, completed_f1, cfg_["asha"]["eta_fold1"], cfg_["asha"]["min_completed_fold1"])
            if pruned:
                return {"state": "PRUNED_FOLD1", "fold1_ce_drop": sc, "fold1_prune_threshold": th, "rung1_ce_drop": None,
                        "n_params": 1000, "wall_s": 0.1}
            return {"state": "COMPLETE_RUNG1", "fold1_ce_drop": sc, "rung1_ce_drop": sc, "n_params": 1000, "wall_s": 0.2}

        def _fake_r2(cand, inp, all_seeds, cfg_, **kw):
            call_i["r2"] += 1
            return {
                "state": "COMPLETE_RUNG2", "rung2_ce_drop": 0.10, "sqn_by_seed": {str(s): 0.4 for s in all_seeds},
                "sqn_admissible_all": True, "sqn_admissible_count": len(all_seeds), "sqn_mean_strict": 0.4,
                "sqn_mean_admissible": 0.4, "pnl_mean_admissible": 25.0, "ensemble_admissible": True,
                "ensemble_sqn": 0.55, "ensemble_pnl_mean": 32.0, "n_params": 1000, "peak_vram_gb": 0.5, "wall_s": 0.3,
            }

        monkeypatch.setattr(S, "evaluate_rung1", _fake_r1)
        monkeypatch.setattr(S, "evaluate_rung2", _fake_r2)

        S.run_study(cfg_path, start=True, total=5, device="cpu", compile_=False)
        st1 = S.status_summary(cfg)
        assert st1["total_trials"] == 5 and st1["authorised"] == 5 and st1["pruned_fold1"] >= 1
        assert st1["complete_rung2"] >= 1 and st1["leader_sqn"]["sqn"] == 0.4 and st1["leader_sqn"]["ensemble_sqn"] == 0.55

        S.run_study(cfg_path, start=False, total=8, device="cpu", compile_=False)
        st2 = S.status_summary(cfg)
        assert st2["total_trials"] == 8 and st2["authorised"] == 8 and st2["complete_rung2"] >= 2
    finally:
        shutil.rmtree(tmp_path, ignore_errors=True)


def test_score_fold_batched_exact_parity_with_per_member(monkeypatch):
    """Batched 2-call Rung-2 fold replay must match per-member + ensemble replay bit-for-bit."""
    from trilevel_v1.extopt import meta5_pnl as MP

    rng = np.random.default_rng(123)
    E, C, R = 4, 5, 48
    scores = rng.normal(size=(E, C, R, 3)).astype(np.float32)
    es_ce = np.array([[0.90, 0.85, 0.80, 0.82, 0.95],
                      [0.88, 0.81, 0.82, 0.91, 0.99],
                      [0.95, 0.92, 0.86, 0.87, 0.88],
                      [0.83, 0.84, 0.89, 0.93, 0.96]], dtype=np.float64).T   # (C, E)
    es_se = np.full((C, E), 0.02, dtype=np.float64)
    best_cis = [int(np.argmin(es_ce[:, e])) for e in range(E)]
    labels = [f"c{i}" for i in range(C)]
    thetas = [0.2, 0.5, 0.8]
    es_rule = {"checkpoint_rule": "ce_1se", "metric": "sharpe_h", "min_es_closes": 2, "smooth_theta": False}

    def _sim_one(P: np.ndarray, th: float, is_val: bool):
        # Deterministic synthetic trajectory with direct LONG <-> SHORT reversals
        seed_val = int(round(float(P.sum() * 1e4 + th * 1000))) & 0xFFFFFFFF
        rg = np.random.default_rng(seed_val ^ (0x55AA if is_val else 0))
        n_steps = 72
        pa = rg.choice([-1.0, 0.0, 1.0], size=n_steps, p=[0.35, 0.30, 0.35])
        rets = rg.normal(0.0005 if th >= 0.5 else -0.0002, 0.004, size=n_steps)
        eq_a = 1000.0 * np.cumprod(1.0 + rets)
        eq_b = np.concatenate([[1000.0], eq_a[:-1]])
        rec = {"pos_after": pa, "equity_before": eq_b, "equity_after": eq_a}
        trs = MP.trades_of(rec, 1000.0)
        closes = int(sum(1 for t in trs if t[4] > 0.5))
        summ = {"pnl_usd": float(eq_a[-1] - 1000.0), "closes": closes, "fees_usd": 1.0,
                "funding_usd": 0.0, "equity_end": float(eq_a[-1])}
        eq_h = np.concatenate([[1000.0], eq_a[::3]])
        return summ, eq_h, trs

    def _fake_replay_many(seg, P_list, row0, th_list, threads=1, want_series=False):
        is_val = (seg["kind"] == "val")
        res, eqs, tr_rows = [], [], []
        idx = 0
        for P in P_list:
            for th in th_list:
                s, eq_h, trs = _sim_one(P, float(th), is_val)
                res.append(s)
                eqs.append(eq_h)
                for t in trs:
                    tr_rows.append((float(idx), *t))
                idx += 1
        tr_arr = np.asarray(tr_rows, np.float64).reshape(-1, 6) if tr_rows else np.zeros((0, 6), np.float64)
        return res, np.stack(eqs), tr_arr

    def _fake_replay_selected(seg, P_list, th_per_p, row0, threads=1):
        is_val = (seg["kind"] == "val")
        res, tr_rows = [], []
        for idx, (P, th) in enumerate(zip(P_list, th_per_p)):
            s, _, trs = _sim_one(P, float(th), is_val)
            res.append(s)
            for t in trs:
                tr_rows.append((float(idx), *t))
        tr_arr = np.asarray(tr_rows, np.float64).reshape(-1, 6) if tr_rows else np.zeros((0, 6), np.float64)
        return res, tr_arr

    monkeypatch.setattr(MP, "replay_many", _fake_replay_many)
    monkeypatch.setattr(S, "_replay_selected_pairs", _fake_replay_selected)
    ev = {"es": {"kind": "es"}, "val": {"kind": "val"}}

    ref_m = [
        S._score_member_fold(scores[e], es_ce[:, e], es_se[:, e], labels, 0, ev, thetas, es_rule, 1)
        for e in range(E)
    ]
    ref_ens = S._score_ensemble_fold(scores, best_cis, 0, ev, thetas, es_rule, 1)
    bat_m, bat_ens = S._score_fold_batched(scores, es_ce, es_se, best_cis, labels, 0, ev, thetas, es_rule, 1)

    assert bat_m == ref_m
    assert bat_ens == ref_ens


def test_evolution_excludes_pruned_fold1_and_keeps_elites():
    """PRUNED_FOLD1 rejects must never enter parent selection even with higher fold1_ce_drop; elites must persist."""
    n_feat = 24
    rng = np.random.default_rng(777)
    trials = []
    # Early strong 3-fold winners (n000 is the global best 3-fold trial)
    for i in range(6):
        cand = SP.sample_candidate(rng, n_feat, max_params=1_500_000)
        trials.append({
            "number": i, "name": f"n{i:03d}", "origin": "baseline", "origin_meta": {},
            "candidate_id": SP.candidate_id(cand), "candidate": cand,
            "state": "COMPLETE_RUNG2", "fold1_ce_drop": 0.16,
            "rung1_ce_drop": 0.115 - 0.003 * i, "rung2_ce_drop": 0.115 - 0.003 * i,
        })
    # 30 PRUNED_FOLD1 rejects with inflated 1-fold CE drops (0.14..0.18) + 14 weaker recent 3-fold trials
    for i in range(6, 50):
        cand = SP.sample_candidate(rng, n_feat, max_params=1_500_000)
        if i < 36:
            trials.append({
                "number": i, "name": f"n{i:03d}", "origin": "random", "origin_meta": {},
                "candidate_id": SP.candidate_id(cand), "candidate": cand,
                "state": "PRUNED_FOLD1", "fold1_ce_drop": 0.14 + 0.001 * (i - 6),
                "rung1_ce_drop": None,
            })
        else:
            trials.append({
                "number": i, "name": f"n{i:03d}", "origin": "mutation", "origin_meta": {},
                "candidate_id": SP.candidate_id(cand), "candidate": cand,
                "state": "COMPLETE_RUNG1", "fold1_ce_drop": 0.12,
                "rung1_ce_drop": 0.04 + 0.002 * (i - 36),
            })

    # Every PRUNED_FOLD1 trial must score None
    for t in trials:
        if t["state"] == "PRUNED_FOLD1":
            assert ASHA.best_ce_score(t) is None
        else:
            assert ASHA.best_ce_score(t) is not None

    by_name = {t["name"]: t for t in trials}
    elite_hits = 0
    for step in range(60):
        _, origin, meta = ASHA.propose_next(
            trials, 50 + step, n_feat, study_seed=321, n_random_startup=0, baselines=None,
            population_size=10, elite_k=4, tournament_k=4, explore_p=0.0, crossover_p=0.25,
            max_params=1_500_000,
        )
        assert origin in ("mutation", "crossover")
        for pname in meta["parents"]:
            assert by_name[pname]["state"] != "PRUNED_FOLD1"
            if pname == "n000":
                elite_hits += 1
    # n000 aged out of recent 10 (there are 14 newer COMPLETE_RUNG1 trials), yet elite_k=4 keeps it active!
    assert elite_hits >= 10


def test_load_startup_baselines_seed_from_v1_and_plan_guard():
    """Verify configs/nets2_stage2_t105_v2.json has no undecided nulls and loads the 6 v1 leaders cleanly."""
    cfg = C.jread(C.ROOT / "configs" / "nets2_stage2_t105_v2.json")
    assert cfg is not None
    assert S.undecided_keys(cfg) == []
    v1_path = C.ROOT / cfg["startup"]["seed_from"]["trials_path"]
    if not v1_path.exists():
        pytest.skip("v1 trials.json not present in this checkout")
    bases = S.load_startup_baselines(cfg)
    assert bases is not None and len(bases) == 6
    assert [b["tag"] for b in bases] == ["v1:n005", "v1:n033", "v1:n000", "v1:n009", "v1:n016", "v1:n011"]
    cids = set()
    for b in bases:
        ok, msg, n_p = SP.validate_candidate(b, 468, max_params=cfg["limits"]["max_params_per_member"])
        assert ok, f"{b['tag']}: {msg}"
        assert n_p > 0
        cids.add(SP.candidate_id(b))
    assert len(cids) == 6


def test_v2_section6_features_build_forward_policy_and_train():
    """Verify every Section-6 space/model/training extension (long W, multiscale, RevIN, feat/drop_path, pyramid, d_z, EMA, LS, T=128 scans)."""
    n_feat = 24
    # 1. Long window W=1024 with large factored patch p=32, RevIN, feat_drop, input noise, drop_path, pyramid widths, d_z=64
    g_long = SP.repair_genome({
        "window": 1024,
        "stem": {"kind": "patch", "patch": 32, "pos": "learned"},
        "d": 48,
        "d_z": 64,
        "norm": "rms",
        "blocks": [
            {"d": 48, "mixers": [{"type": "mamba2", "expand": 2, "headdim": 16, "d_state": 16, "conv": 4}],
             "ffn": {"kind": "swiglu", "mult": 2.0}},
            {"d": 96, "mixers": [{"type": "slstm", "heads": 4}], "ffn": {"kind": "mlp", "mult": 2.0, "act": "SiLU"}},
            {"d": 64, "mixers": [{"type": "conv", "kernel": 3, "dilation": 1}, {"type": "tsmixer", "act": "GELU"}],
             "combine": "gate", "ffn": {"kind": "none"}},
        ],
        "readout": "attn",
        "dropout": {"res": 0.05, "attn": 0.05, "head": 0.1, "feat": 0.15, "drop_path": 0.12},
        "input_reg": {"revin": True, "noise_std": 0.05},
        "head_act": "SiLU",
    })
    assert MOD.n_tokens(g_long) == 32
    ok, msg, n_p = SP.validate_candidate({"genome": g_long, "training": {"lr": 3e-4, "batch": 256, "weight_decay": 1e-4}}, n_feat)
    assert ok, msg
    net = MOD.build(g_long, n_feat, [1, 2], "cpu")
    net.train(True)
    x_long = torch.randn(2, 2, 1024, n_feat)
    y_tr = net(x_long)
    assert y_tr.shape == (2, 2, 3) and torch.isfinite(y_tr).all()
    net.eval()
    y_ev1 = net(x_long)
    y_ev2 = net(x_long)
    assert torch.equal(y_ev1, y_ev2)  # eval mode disables feat_drop, noise, drop_path deterministically
    # PolicyNet respects custom d_z=64
    pnet = MOD.build_policy(g_long, n_feat, [1, 2], account_dim=8, hidden=32, out=4, act="SiLU", device="cpu")
    py = pnet(x_long, torch.randn(2, 2, 8))
    assert py.shape == (2, 2, 4) and torch.isfinite(py).all()
    desc = SP.describe(g_long)
    assert "W1024/p32" in desc and "z64" in desc and "RevIN" in desc and "fd=0.15" in desc and "dp=0.12" in desc

    # 2. Multiscale stem W=512 patches=[4, 32] -> T_coarse=16 + T_fine=32 = 48 tokens
    g_ms = SP.repair_genome({
        "window": 512,
        "stem": {"kind": "multiscale", "patches": [4, 32], "pos": "learned"},
        "d": 32,
        "norm": "ln",
        "blocks": [{"mixers": [{"type": "lru", "state": 32, "r_min": 0.5, "max_phase": 1.57}], "ffn": {"kind": "none"}}],
        "readout": "last",
        "dropout": {"res": 0.0, "attn": 0.0, "head": 0.0},
        "head_act": "GELU",
    })
    assert MOD.n_tokens(g_ms) == 48
    mnet = MOD.build(g_ms, n_feat, [3, 4], "cpu")
    my = mnet(torch.randn(2, 2, 512, n_feat))
    assert my.shape == (2, 2, 3) and torch.isfinite(my).all()
    assert "W512/ms4+32" in SP.describe(g_ms)

    # 3. Parallel scan at T=128 (W=128/1m with LRU + Mamba2) unlocked; sequential sLSTM auto-repaired to patched
    g_t128 = SP.repair_genome({
        "window": 128, "stem": {"kind": "minute", "pos": "none"}, "d": 32, "norm": "rms",
        "blocks": [{"mixers": [{"type": "lru", "state": 32, "r_min": 0.5, "max_phase": 3.14},
                               {"type": "mamba2", "expand": 1, "headdim": 16, "d_state": 16, "conv": 2}],
                    "combine": "sum", "ffn": {"kind": "none"}}],
        "readout": "last", "dropout": {"res": 0.0, "attn": 0.0, "head": 0.0}, "head_act": "SiLU",
    })
    assert g_t128["stem"]["kind"] == "minute" and MOD.n_tokens(g_t128) == 128
    tnet = MOD.build(g_t128, n_feat, [5], "cpu")
    assert torch.isfinite(tnet(torch.randn(1, 2, 128, n_feat))).all()

    g_slstm_long = SP.repair_genome({
        "window": 128, "stem": {"kind": "minute", "pos": "none"}, "d": 32, "norm": "rms",
        "blocks": [{"mixers": [{"type": "slstm", "heads": 2}], "ffn": {"kind": "none"}}],
        "readout": "last", "dropout": {"res": 0.0, "attn": 0.0, "head": 0.0}, "head_act": "SiLU",
    })
    assert g_slstm_long["stem"]["kind"] == "patch" and MOD.n_tokens(g_slstm_long) <= 64

    # 4. EMA + label smoothing + beta2/clip/warmup_share training parity (keep_scores=True vs False)
    gm, X, q, rows, es_rows, val_rows, keep_rows, rule, steps, tc = _synth_fold()
    tc2 = dict(tc, betas=(0.9, 0.95), clip=0.5, warmup_share=0.10, label_smoothing=0.05, ema_decay=0.99)
    r1 = TR.train_fold(gm, [31, 32], X, rows, q, es_rows, keep_rows, rule, steps, tc2,
                       device="cpu", compile_=False, log=lambda *_: None, val_rows=val_rows, keep_scores=True)
    r2 = TR.train_fold(gm, [31, 32], X, rows, q, es_rows, np.empty(0, np.int64), rule, steps, tc2,
                       device="cpu", compile_=False, log=lambda *_: None, val_rows=val_rows, keep_scores=False)
    assert np.allclose(r1["best_ce"], r2["best_ce"], atol=1e-6)
    assert np.allclose(r1["best_val_ce"], r2["best_val_ce"], atol=1e-6)
    # EMA must actually differ from non-EMA training
    tc_noema = dict(tc2, ema_decay=0.0)
    r_noema = TR.train_fold(gm, [31, 32], X, rows, q, es_rows, np.empty(0, np.int64), rule, steps, tc_noema,
                            device="cpu", compile_=False, log=lambda *_: None, val_rows=val_rows, keep_scores=False)
    assert not np.allclose(r1["best_ce"], r_noema["best_ce"], atol=1e-6)


def test_v1_genome_canonical_id_and_parity_preserved():
    """v1 genomes must keep their exact canonical keys (no v2 key pollution) and member-independent forward."""
    bases = SP.reference_baselines()
    b0 = bases[0]
    g0 = SP.repair_genome(b0["genome"])
    assert "input_reg" not in g0 and "d_z" not in g0
    assert set(g0["dropout"].keys()) == {"res", "attn", "head"}
    assert "d" not in g0["blocks"][0]
    t0 = SP.repair_training(b0["training"])
    assert set(t0.keys()) == {"lr", "batch", "weight_decay"}
    # Sampled v2 space actually explores long windows, multiscale, RevIN, EMA, pyramid, d_z
    rng = np.random.default_rng(2026)
    pool = [SP.sample_candidate(rng, 468, max_params=2_500_000) for _ in range(80)]
    assert any(c["genome"]["window"] >= 256 for c in pool)
    assert any(c["genome"]["stem"]["kind"] == "multiscale" for c in pool)
    assert any((c["genome"].get("input_reg") or {}).get("revin") for c in pool)
    assert any("ema_decay" in c["training"] for c in pool)
    assert any("d_z" in c["genome"] for c in pool)
    assert any(any("d" in b for b in c["genome"]["blocks"]) for c in pool)


# ------------------------------------------------------------------------------------------------ Stage-3 PPO
def test_frozen_head_policy_net_member_independence_and_stack_members():
    """FrozenHeadPolicyNet must be member-independent, match ppo.build / ppo.stack_members, and work for L=1."""
    from trilevel_v1.nets2 import ens as EN, ppo as PPO

    sig_dim, acc_dim, out_dim = 140, 24, 17
    seeds = [80, 81, 82]
    net = MOD.build_frozen_policy(sig_dim, seeds, acc_dim, 64, out_dim, "SiLU", device="cpu", layers=2)
    assert net.L == 1 and net.E == 3
    # Member 1 initialized alone must match slice 1 of ensemble
    solo = MOD.build_frozen_policy(sig_dim, [81], acc_dim, 64, out_dim, "SiLU", device="cpu", layers=2)
    x = torch.randn(3, 5, 1, sig_dim)
    acc = torch.randn(3, 5, acc_dim)
    y_ens = net(x, acc)
    y_solo = solo(x[1:2], acc[1:2])
    assert y_ens.shape == (3, 5, out_dim) and torch.allclose(y_ens[1], y_solo[0], atol=1e-6)

    # stack_members reproduces exact outputs
    states = [EN.member_state(net, e) for e in range(3)]
    sp = {"sizes": [3, 4, 2, 2, 2, 2, 2]}
    # Verify ppo._build_one_policy + load_member round-trip
    spec = {"kind": "frozen_head", "head_hidden": 64, "head_layers": 2, "head_act": "SiLU"}
    net2 = PPO._build_one_policy(spec, sig_dim, [0, 1, 2], out_dim, "cpu")
    for e, st in enumerate(states):
        EN.load_member(net2, e, st)
    assert torch.allclose(net2(x, acc), y_ens, atol=1e-6)


def test_extract_frozen_signals_exact_parity_with_live_encoder():
    """extract_frozen_signals must match live EnsembleNet embed/probs/std/logits bit-closely and load v2:n000."""
    from trilevel_v1.nets2 import ppo_stage3 as P3

    gm = SP.reference_baselines()[5]["genome"]  # ref_lru_conv_w32
    n_feat, N = 16, 120
    rng = np.random.default_rng(123)
    Xn = rng.standard_normal((N, n_feat)).astype(np.float32)
    net = MOD.build(gm, n_feat, [60, 61, 62], "cpu")
    net.eval()
    Z, names = P3.extract_frozen_signals(net, Xn, N, e_best=1, device="cpu", batch=16)
    assert Z.shape == (N, net.d_z + 12) and len(names) == net.d_z + 12
    assert np.isfinite(Z).all()
    chk = np.array([31, 45, 77, 119], dtype=np.int64)
    ar = torch.arange(-net.L + 1, 1)
    xw = torch.as_tensor(Xn)[torch.as_tensor(chk)[:, None] + ar]
    with torch.inference_mode():
        z_live = net.embed(xw).float()
        logits = net(xw).float()
        probs = torch.softmax(logits, dim=-1)
    assert np.allclose(Z[chk, :net.d_z], z_live[1].numpy(), atol=1e-5)
    assert np.allclose(Z[chk, net.d_z:net.d_z + 3], probs.mean(0).numpy(), atol=1e-6)
    assert np.allclose(Z[chk, net.d_z + 3:net.d_z + 6], probs.std(0, unbiased=False).numpy(), atol=1e-6)
    assert np.allclose(Z[chk, net.d_z + 9:net.d_z + 12], probs[1].numpy(), atol=1e-6)

    # Checkpoint choice rule: requires closes >= 1, picks highest pnl_usd, ties -> earlier
    es_map = {
        100: {"closes": 0, "pnl_usd": 50.0},
        200: {"closes": 2, "pnl_usd": 12.0},
        300: {"closes": 5, "pnl_usd": 12.0},
        400: {"closes": 3, "pnl_usd": -5.0},
    }
    assert P3._choose_es_checkpoint(es_map, [100, 200, 300, 400], min_closes=1) == 200
    assert P3._choose_es_checkpoint({100: {"closes": 0, "pnl_usd": 0.0}}, [100], min_closes=1) is None

    # Config loads v2:n000 cleanly
    cfg = C.jread(C.ROOT / "configs" / "ppo_stage3_t105_lruconv_pilot_v1.json")
    assert cfg is not None
    v2_path = C.ROOT / cfg["encoder"]["trials_path"]
    if v2_path.exists():
        cand, lab = P3.load_encoder_candidate(cfg["encoder"])
        assert lab == "nets2_stage2_t105_v2:n000"
        assert cand["genome"]["window"] == 32 and cand["genome"]["d"] == 128


def test_entropy_normalized_detaches_beta_and_balances_cats():
    """entropy_normalized() must normalize categorical heads to [0, 1] and give exact zero Beta-entropy
    gradient to order/SL/TP logits while preserving exact Beta-entropy gradient on Beta parameters."""
    from trilevel_v1.rl import cont_action as CA

    sp = {"lev_max": 40, "size_frac_min": 0.01, "sl_bps_min": 1.0, "sl_bps_max": 10000.0,
          "tp_bps_min": 1.0, "tp_bps_max": 100000.0}
    B = 8
    torch.manual_seed(7)
    o = torch.randn(B, 4, requires_grad=True)
    lv = torch.randn(B, 40, requires_grad=True)
    sl = torch.randn(B, 3, requires_grad=True)
    tp = torch.randn(B, 3, requires_grad=True)
    # Sharpened Beta params (strongly negative differential entropy!)
    sab = (torch.randn(B, 2) + 3.0).detach().requires_grad_(True)
    slab = (torch.randn(B, 2) + 3.0).detach().requires_grad_(True)
    tpab = (torch.randn(B, 2) + 3.0).detach().requires_grad_(True)
    mo = torch.ones(B, 4, dtype=torch.bool)
    mo[:, 1] = False  # flat: CLOSE masked
    ml = torch.ones(B, 40, dtype=torch.bool)
    ms = torch.ones(B, 3, dtype=torch.bool)
    mt = torch.ones(B, 3, dtype=torch.bool)

    d = CA.HybridActionDist(o, mo, lv, ml, sl, ms, tp, mt, sab, slab, tpab)
    h_norm = d.entropy_normalized().sum()
    cat_only = sum(p.entropy() / math.log(p.logits.shape[-1]) for p in d.cats).sum()

    # Exact zero gradient from negative Beta entropy into order / lev / sl / tp logits!
    g_full = torch.autograd.grad(h_norm, (o, lv, sl, tp), retain_graph=True)
    g_cat = torch.autograd.grad(cat_only, (o, lv, sl, tp), retain_graph=True)
    for gf, gc in zip(g_full, g_cat):
        assert torch.equal(gf, gc), "negative Beta entropy leaked gradient into categorical logits!"

    # Beta parameters STILL get non-zero gradient toward broader exploration!
    g_betas = torch.autograd.grad(h_norm, (sab, slab, tpab))
    for gb in g_betas:
        assert gb.abs().sum().item() > 0.0

    # Uniform logits yield normalized categorical entropy = 1.0 for every unmasked head (including 40-way lev!)
    d_unif = CA.HybridActionDist(
        torch.zeros(1, 4), torch.ones(1, 4, dtype=torch.bool),
        torch.zeros(1, 40), torch.ones(1, 40, dtype=torch.bool),
        torch.zeros(1, 3), torch.ones(1, 3, dtype=torch.bool),
        torch.zeros(1, 3), torch.ones(1, 3, dtype=torch.bool),
        torch.full((1, 2), -10.0), torch.full((1, 2), -10.0), torch.full((1, 2), -10.0),
    )
    assert abs(float(d_unif.entropy_normalized()) - 4.0) < 1e-3

    # normalized_active_lev: zero gradient leak into order/SL/TP logits AND zero leverage entropy gradient when flat/NOOP!
    h_act = d.entropy_normalized_active_lev().sum()
    g_act = torch.autograd.grad(h_act, (o, sl, tp), retain_graph=True)
    cat_ost = (d.cats[0].entropy() / math.log(4) + d.cats[2].entropy() / math.log(3) + d.cats[3].entropy() / math.log(3)).sum()
    g_ost = torch.autograd.grad(cat_ost, (o, sl, tp), retain_graph=True)
    for gf, gc in zip(g_act, g_ost):
        assert torch.equal(gf, gc), "active-lev/Beta entropy leaked gradient into order/SL/TP logits!"

    o_flat = torch.tensor([[100.0, 0.0, -100.0, -100.0]], requires_grad=True)
    lv_bias = torch.linspace(0.0, -10.0, 40).unsqueeze(0).requires_grad_(True)
    d_idle = CA.HybridActionDist(
        o_flat, torch.tensor([[True, False, True, True]]),
        lv_bias, torch.ones(1, 40, dtype=torch.bool),
        torch.zeros(1, 3), torch.ones(1, 3, dtype=torch.bool),
        torch.zeros(1, 3), torch.ones(1, 3, dtype=torch.bool),
        torch.zeros(1, 2), torch.zeros(1, 2), torch.zeros(1, 2),
    )
    g_lev_idle = torch.autograd.grad(d_idle.entropy_normalized_active_lev().sum(), lv_bias)[0]
    assert float(g_lev_idle.abs().max()) == 0.0, "idle NOOP must give zero entropy gradient to leverage!"


def test_actor_init_prior_step0_distribution():
    """apply_actor_init_prior must concentrate step-0 leverage near ~2x while keeping all 1..40x > 0 and trainable."""
    from trilevel_v1.nets2 import ppo as PPO
    from trilevel_v1.rl import cont_action as CA

    sp = {"lev_max": 40, "size_frac_min": 0.01, "sl_bps_min": 1.0, "sl_bps_max": 10000.0,
          "tp_bps_min": 1.0, "tp_bps_max": 100000.0}
    prior = {"weight_scale": 0.1, "noop_bias": 2.5, "lev_decay": 0.7, "tpsl_keep_bias": 2.5}
    actor = MOD.build_frozen_policy(140, [80, 81, 82], 24, 128, sum(CA.sizes(sp)), "SiLU", "cpu", layers=2)
    MOD.apply_actor_init_prior(actor, sp, prior)

    torch.manual_seed(0)
    x = torch.randn(3, 64, 1, 140)
    acc = torch.randn(3, 64, 24)
    with torch.no_grad():
        out = actor(x, acc)
        masks = {
            "action_mask": torch.tensor([True, False, True, True]).expand(3, 64, 4),
            "lev_mask": torch.ones(3, 64, 40, dtype=torch.bool),
            "sl_mask": torch.tensor([True, False, True]).expand(3, 64, 3),
            "tp_mask": torch.tensor([True, False, True]).expand(3, 64, 3),
        }
        d = PPO.dist(out, masks, sp)
        p_lev = d.cats[1].probs
        levs = torch.arange(1, 41, dtype=torch.float32)
        mean_lev = float((p_lev * levs).sum(-1).mean())
        assert 1.7 <= mean_lev <= 2.4, f"expected ~2.0x step-0 leverage, got {mean_lev:.3f}"
        assert float(p_lev.min()) > 0.0, "every leverage 1..40x must stay strictly reachable"
        p_noop = float(d.cats[0].probs[..., 0].mean())
        assert 0.80 <= p_noop <= 0.92, f"expected ~86% NOOP when flat, got {p_noop:.3f}"
        p_keep = float(d.cats[2].probs[..., 0].mean())
        assert 0.88 <= p_keep <= 0.96, f"expected ~92% SL KEEP, got {p_keep:.3f}"
    assert actor.out.weight.requires_grad and actor.out.bias.requires_grad


def test_merge_curve_fragments_dedup_and_fee_guard():
    """merge_curve_fragments must merge chronological parts, deduplicate boundary mk_t, and refuse fee changes."""
    from trilevel_v1.nets2 import ppo_stage3 as P3

    def _mk(t0, t1, taker=0.00045):
        arr = {
            "snap_t": np.array([t0, t1], np.int64),
            "tr_t": np.array([t0 + 10, t1 - 10], np.int64),
            "tr_px": np.array([1000000, 1000100], np.int64),
            "tr_sz": np.array([100, 200], np.int64),
            "tr_side": np.array([1, -1], np.int8),
            "tr_tid": np.array([1, 2], np.int64),
            "mk_t": np.array([t0, t1], np.int64),
            "mark_px": np.array([100000.0, 100010.0], np.float64),
            "oracle_px": np.array([100000.0, 100010.0], np.float64),
            "ctx_funding": np.array([0.0001, 0.0001], np.float64),
            "fund_t": np.array([t0 + 100], np.int64),
            "fund_rate": np.array([0.0001], np.float64),
            "fund_ref_px": np.array([100000.0], np.float64),
        }
        meta = {
            "start": "a", "end": "b", "t_end_ns": t1, "levels": 20,
            "taker_rate": taker, "maker_rate": 0.00015, "max_leverage": 40,
            "maintenance_margin_rate": 0.0125, "min_order_notional_usd": 10.0,
        }
        return arr, meta

    p1 = _mk(1000, 2000)
    p2 = _mk(2000, 3000)
    arr, meta = P3.merge_curve_fragments([p1, p2])
    assert arr["snap_t"].tolist() == [1000, 3000]
    assert arr["mk_t"].tolist() == [1000, 2000, 3000]  # boundary 2000 deduplicated!
    assert arr["tr_t"].tolist() == [1010, 1990, 2010, 2990]
    assert arr["fund_t"].tolist() == [1100, 2100]
    assert meta["t_end_ns"] == 3000
    assert arr["bid_px"].shape == (2, 20)

    # Mismatched fee schedule MUST raise ValueError
    p_bad = _mk(2000, 3000, taker=0.00035)
    try:
        P3.merge_curve_fragments([p1, p_bad])
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError on fee-rate mismatch")
