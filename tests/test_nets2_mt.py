"""Tests for multi-task Stage-2 (`nets2_mt`: mt_inputs, mt_model, mt_train, mt_search) and frozen-plan integrity."""
from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from trilevel_v1.extopt import common as C, meta5 as M5, meta6 as B, meta10 as M10
from trilevel_v1.nets2 import (
    es_select as ES,
    inputs as INP,
    model as MOD,
    mt_inputs as MTI,
    mt_model as MM,
    mt_search as MTS,
    mt_train as MTR,
    search as S1,
    space as SP,
    train as TR,
)


def _tiny_genome(dropout: float = 0.0, d_z: int = 16) -> dict:
    return {
        "window": 8,
        "stem": {"kind": "minute", "pos": "learned"},
        "d": 16,
        "d_z": d_z,
        "norm": "rms",
        "blocks": [
            {
                "mixers": [
                    {"type": "conv", "kernel": 3, "dilation": 1},
                    {"type": "lru", "state": 16, "r_min": 0.5, "max_phase": 1.570796},
                ],
                "combine": "sum",
                "ffn": {"kind": "swiglu", "mult": 2.0, "act": "SiLU"},
            }
        ],
        "readout": "last",
        "dropout": {"res": dropout, "attn": 0.0, "head": dropout},
        "head_act": "GELU",
    }


def _tcfg(batch: int = 32) -> dict:
    return {
        "lr": 1e-3,
        "lr_min": 1e-5,
        "weight_decay": 1e-4,
        "betas": (0.9, 0.999),
        "eps": 1e-8,
        "clip": 1.0,
        "batch": batch,
        "warmup_share": 0.05,
        "label_smoothing": 0.0,
        "ema_decay": 0.0,
        "amp": None,
    }


def test_mt_model_single_head_parity_and_member_independence():
    g = _tiny_genome(dropout=0.0, d_z=16)
    n_feat = 12
    seeds = [11, 17]

    assert MM.n_params_mt(g, n_feat, n_heads=1) == MOD.n_params(g, n_feat)
    assert MM.n_params_mt(g, n_feat, n_heads=3) > MM.n_params_mt(g, n_feat, n_heads=1)

    single = MOD.build(g, n_feat, seeds, device="cpu").eval()
    mt1 = MM.build_mt(g, n_feat, seeds, n_heads=1, device="cpu").eval()

    rng = torch.Generator().manual_seed(42)
    x = torch.randn(2, 5, 8, n_feat, generator=rng)
    with torch.no_grad():
        assert torch.allclose(mt1.embed(x), single.embed(x), atol=0.0, rtol=0.0)
        assert torch.allclose(mt1(x)[:, :, 0, :], single(x), atol=0.0, rtol=0.0)

    mt3 = MM.build_mt(g, n_feat, seeds, n_heads=3, device="cpu").eval()
    with torch.no_grad():
        s_full, z_full = mt3.forward_with_latent(x)
        assert s_full.shape == (2, 5, 3, 3)
        assert z_full.shape == (2, 5, 16)
        assert torch.allclose(s_full, mt3(x), atol=0.0, rtol=0.0)
        assert torch.allclose(z_full, mt3.embed(x), atol=0.0, rtol=0.0)

        # Member independence: perturbing member 1 input cannot change member 0 output
        x2 = x.clone()
        x2[1] = x2[1] * 3.0 + 7.0
        assert torch.allclose(mt3(x2)[0], s_full[0], atol=0.0, rtol=0.0)


def test_mt_train_single_head_parity_and_multihead_independence():
    rng = np.random.default_rng(1234)
    N, F_dim = 400, 10
    Xn = rng.standard_normal((N, F_dim)).astype(np.float32)
    raw = rng.dirichlet([1.0, 2.0, 2.0], size=(N, 3)).astype(np.float32)
    q1 = raw[:, 0, :]
    q1_mt = raw[:, :1, :]
    rows = np.arange(10, 260, dtype=np.int64)
    es_rows = np.arange(260, 330, dtype=np.int64)
    val_rows = np.arange(330, 395, dtype=np.int64)
    keep_rows = np.arange(258, 395, dtype=np.int64)
    rule = {"max_epochs": 2, "patience_checkpoints": 3}
    steps = [(1, 4, "e1_4"), (1, 8, "e1_8"), (2, 16, "e2")]
    g = _tiny_genome(dropout=0.0, d_z=16)
    tc = _tcfg(batch=32)

    # 1. Exact parity when H=1 and unit normalization weights
    r_ref = TR.train_fold(
        g, [21, 22], Xn, rows, q1, es_rows, keep_rows, rule, steps, tc,
        device="cpu", compile_=False, log=lambda *_: None, val_rows=val_rows, keep_scores=True,
    )
    r_mt1 = MTR.train_fold_mt(
        g, [21, 22], Xn, rows, q1_mt, [1.0], [1.0], es_rows, keep_rows, rule, steps, tc,
        device="cpu", compile_=False, log=lambda *_: None, val_rows=val_rows, keep_scores=True,
    )
    assert r_mt1["labels"] == r_ref["labels"]
    assert r_mt1["best_checkpoint"] == r_ref["best_checkpoint"]
    np.testing.assert_allclose(r_mt1["best_norm_ce"], r_ref["best_ce"], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose([v[0] for v in r_mt1["best_val_ce_by_head"]], r_ref["best_val_ce"], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(r_mt1["scores"][:, :, :, 0, :], r_ref["scores"], rtol=1e-5, atol=1e-5)

    # 2. Multi-head H=3: member 0 inside E=2 matches member 0 trained alone (E=1)
    ce_tr = [INP.constant_baseline_ce(raw[rows, h], raw[rows, h]) for h in range(3)]
    ce_es = [INP.constant_baseline_ce(raw[rows, h], raw[es_rows, h]) for h in range(3)]
    r_pair = MTR.train_fold_mt(
        g, [31, 32], Xn, rows, raw, ce_tr, ce_es, es_rows, keep_rows, rule, steps, tc,
        device="cpu", compile_=False, log=lambda *_: None, val_rows=val_rows, keep_scores=True,
    )
    r_solo = MTR.train_fold_mt(
        g, [31], Xn, rows, raw, ce_tr, ce_es, es_rows, keep_rows, rule, steps, tc,
        device="cpu", compile_=False, log=lambda *_: None, val_rows=val_rows, keep_scores=True,
    )
    assert r_pair["scores"].shape[0] == 2 and r_pair["scores"].shape[3:] == (3, 3)
    np.testing.assert_allclose(r_pair["best_norm_ce"][0], r_solo["best_norm_ce"][0], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(r_pair["best_val_ce_by_head"][0], r_solo["best_val_ce_by_head"][0], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(r_pair["scores"][0], r_solo["scores"][0], rtol=1e-5, atol=1e-5)


def test_dedup_and_config_mt3_v1_plan_and_real_union():
    # Synthetic dedup check
    u, stats = MTI.deduplicate_accepted_generators([
        ("h1", [{"family": "VP", "key": "a"}, {"family": "MA", "key": "b"}]),
        ("h2", [{"family": "MA", "key": "b"}, {"family": "RP", "key": "c"}]),
    ])
    assert [(g["family"], g["key"]) for g in u] == [("VP", "a"), ("MA", "b"), ("RP", "c")]
    assert stats[1]["duplicates_skipped"] == 1 and stats[1]["unique_added"] == 1

    cfg_path = C.ROOT / "configs/nets2_stage2_mt3_v1.json"
    cfg = C.jread(cfg_path)
    assert cfg is not None
    assert MTS.undecided_keys(cfg) == []

    # Null guard catches undecided fields
    bad = copy.deepcopy(cfg)
    bad["startup"]["n_random"] = None
    assert "startup.n_random" in MTS.undecided_keys(bad)

    # Deduplicated startup baselines: 4 t105 winners + 8 canonical refs -> 10 unique
    bases = MTS.load_startup_baselines(cfg)
    assert bases is not None
    assert len(bases) == 10
    assert len({SP.candidate_id(b) for b in bases}) == 10
    tags = [b["tag"] for b in bases]
    assert "t105v1:n005" in tags and "t105v1:n000" in tags and "t105v1:n033" in tags and "t105v2:n062" in tags

    # Real Stage-1 -> Stage-2 union loading (read-only, preserves fee file bytes)
    orig_fee = B.FEE.read_bytes()
    try:
        inp = MTI.load_multitask_stage2_inputs(cfg["source"], load_hlsim=False)
        assert inp.head_names == ["b1_t90", "b2_t77", "b3_t103"]
        assert inp.q.ndim == 3 and inp.q.shape[1:] == (3, 3)
        assert inp.X.shape == (inp.q.shape[0], 638)
        assert inp.source_meta["union_unique_gens"] == 31
        assert len(set(inp.feature_names)) == 638
        for k in (1, 2, 3):
            for d in (inp.ce_const_train, inp.ce_const_es, inp.ce_const_val):
                assert len(d[k]) == 3 and all(0.1 < v < 1.5 and math.isfinite(v) for v in d[k])
    finally:
        if B.FEE.read_bytes() != orig_fee:
            B.FEE.write_bytes(orig_fee)


def test_score_fold_mt_batched_exact_parity_with_independent_replay():
    from trilevel_v1.extopt import meta5_pnl as MP

    orig_fee = B.FEE.read_bytes()
    try:
        cfg = C.jread(C.ROOT / "configs/nets2_stage2_mt3_v1.json")
        inp = MTI.load_multitask_stage2_inputs(cfg["source"], load_hlsim=True)
        f1 = inp.calendar_folds[0]
        e0 = inp.grid.row(M5.ns(f1["es_utc"][0]))
        v1 = inp.grid.row(M5.ns(f1["valid_utc"][1]))
        rows0 = e0 - 2
        R_keep = min(v1, int(inp.q.shape[0])) - rows0

        # Deterministic multi-checkpoint, multi-member, 3-head score tensor with smooth signal swings
        E, Ck, H = 2, 3, 3
        rng = np.random.default_rng(20270102)
        t_axis = np.linspace(0.0, 24.0 * np.pi, R_keep, dtype=np.float32)
        scores = np.zeros((E, Ck, R_keep, H, 3), dtype=np.float32)
        for e in range(E):
            for ci in range(Ck):
                for h in range(H):
                    freq = 1.0 + 0.4 * h + 0.1 * ci
                    sig = np.sin(t_axis * freq + 0.7 * e + 0.5 * h)
                    scores[e, ci, :, h, 0] = -0.3
                    scores[e, ci, :, h, 1] = 1.2 * sig + 0.1 * rng.standard_normal(R_keep).astype(np.float32)
                    scores[e, ci, :, h, 2] = -1.2 * sig + 0.1 * rng.standard_normal(R_keep).astype(np.float32)

        # Make ckpt 0 and 1 within 1-SE, ckpt 2 outside 1-SE for variety
        es_ce_mat = np.array([
            [[0.70, 0.72, 0.69], [0.71, 0.70, 0.73]],
            [[0.705, 0.725, 0.692], [0.712, 0.701, 0.732]],
            [[0.95, 0.95, 0.95], [0.95, 0.95, 0.95]],
        ], dtype=np.float64)
        es_se_mat = np.full((Ck, E, H), 0.01, dtype=np.float64)
        best_cis = [0, 0]
        labels = ["c0", "c1", "c2"]
        thetas = [0.0, 0.3, 0.6]
        es_rule = cfg["es_rule"]
        ev1 = inp.eval_segments[1]

        m_batched, ens_batched = MTS._score_fold_mt_batched(
            scores, es_ce_mat, es_se_mat, best_cis, labels, rows0, ev1, thetas, es_rule, replay_threads=8
        )

        # Reference: score every (h, e) and (h, ensemble) completely independently with ALL checkpoints
        for h in range(H):
            for e in range(E):
                P_all = [MP.probs(scores[e, ci, :, h]) for ci in range(Ck)]
                es, es_eq, _ = MP.replay_many(ev1["es"], P_all, rows0, thetas, threads=8, want_series=True)
                pairs = np.array([[ci, th] for ci in range(Ck) for th in thetas], np.float64)
                es_cl = np.array([x["closes"] for x in es], np.int32)
                idx, sc = M10.choose_pair_v10(pairs, es_cl, es_eq, es_ce_mat[:, e, h], es_se_mat[:, e, h], es_rule)
                got = m_batched[h][e]
                if idx is None:
                    assert not got["admissible"]
                else:
                    ci_ref, tj_ref = divmod(int(idx), len(thetas))
                    th_ref = float(thetas[tj_ref])
                    assert got["chosen"]["ci"] == ci_ref
                    assert got["chosen"]["theta"] == th_ref
                    assert math.isclose(got["chosen"]["es_score"], float(sc), rel_tol=0.0, abs_tol=1e-12)
                    va, va_eq, _ = MP.replay_many(ev1["val"], [P_all[ci_ref]], rows0, [th_ref], threads=8, want_series=True)
                    assert got["val"]["closes"] == int(va[0]["closes"])
                    assert math.isclose(got["val"]["pnl_usd"], float(va[0]["pnl_usd"]), rel_tol=0.0, abs_tol=1e-12)
                    np.testing.assert_allclose(got["val_hourly_logret"], M10.hourly_logret(va_eq[0]), rtol=0.0, atol=1e-12)

            P_ens = np.mean([MP.probs(scores[e, best_cis[e], :, h]) for e in range(E)], axis=0)
            es, es_eq, _ = MP.replay_many(ev1["es"], [P_ens], rows0, thetas, threads=8, want_series=True)
            pairs = np.array([[0, th] for th in thetas], np.float64)
            es_cl = np.array([x["closes"] for x in es], np.int32)
            idx, sc = M10.choose_pair_v10(
                pairs, es_cl, es_eq, np.array([0.0]), np.array([0.0]), dict(es_rule, checkpoint_rule="all")
            )
            got_e = ens_batched[h]
            if idx is None:
                assert not got_e["admissible"]
            else:
                th_ref = float(thetas[int(idx)])
                assert got_e["chosen"]["theta"] == th_ref
                assert math.isclose(got_e["chosen"]["es_score"], float(sc), rel_tol=0.0, abs_tol=1e-12)
                va, va_eq, _ = MP.replay_many(ev1["val"], [P_ens], rows0, [th_ref], threads=8, want_series=True)
                assert got_e["val"]["closes"] == int(va[0]["closes"])
                np.testing.assert_allclose(got_e["val_hourly_logret"], M10.hourly_logret(va_eq[0]), rtol=0.0, atol=1e-12)
    finally:
        if B.FEE.read_bytes() != orig_fee:
            B.FEE.write_bytes(orig_fee)


def test_mt_does_not_break_frozen_meta10_plans():
    # Every frozen meta10 band plan.json code SHA must remain bit-for-bit intact!
    for rel_plan in (
        "data/results/trilevel/trilevel_meta_v10_b1/plan.json",
        "data/results/trilevel/trilevel_meta_v10_b2/plan.json",
        "data/results/trilevel/trilevel_meta_v10_b3/plan.json",
    ):
        p = C.ROOT / rel_plan
        if not p.exists():
            pytest.skip(f"missing plan {rel_plan}")
        saved = C.jread(p)
        for rel_code, expected_sha in saved["code"].items():
            if "/" not in rel_code:
                continue
            assert C.sha_file(C.ROOT / rel_code) == expected_sha, f"frozen file modified: {rel_code} (from {rel_plan})"
