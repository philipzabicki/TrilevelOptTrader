"""Targeted tests of the neural f4_h120 campaign (docs/neural_students_contract.md §10, instruction §15).
Run in the separate PyTorch environment: .venv-nn\\Scripts\\python.exe -m pytest tests/test_neural_students.py"""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from trilevel_v1 import oracle_action_targets as oat  # noqa: E402
from trilevel_v1 import oracle_budget as ob  # noqa: E402
from trilevel_v1.market import horizon  # noqa: E402
from trilevel_v1.replay import replay  # noqa: E402
from trilevel_v1.students.neural import data as D  # noqa: E402
from trilevel_v1.students.neural import evaluate as EV  # noqa: E402
from trilevel_v1.students.neural import exec as EX  # noqa: E402
from trilevel_v1.students.neural import nets as N  # noqa: E402
from trilevel_v1.students.neural import train as TR  # noqa: E402

from test_oracle_family import random_market  # noqa: E402
from test_oracle_v1 import close_enough  # noqa: E402

MTM = "mtm_v2"
CUDA = torch.cuda.is_available()


def _grid(seed, n=500):
    rng = np.random.default_rng(seed)
    m = random_market(rng, n, gaps=True, funding=True)
    hz = horizon(m)
    return rng, m, hz, ob.prepare(hz, terminal=MTM)


def _prices(m):
    from trilevel_v1.students.neural.prep import _ffill
    return _ffill(m.close), np.asarray(m.open, np.float64)


def _synthetic_table(rng, g, st, K, h, inexact_rows=()):
    rs, _ = oat.legality(g, st, K, h)
    legal = rs == oat.R_LEGAL
    A = np.where(legal, rng.normal(0, 0.01, (g.n, 4)), np.nan)
    A[:, 0] = 0.0
    exact = legal.copy()
    exact[:, 0] = True
    for r in inexact_rows:
        a = np.flatnonzero(legal[r, 1:])
        if len(a):
            exact[r, a[0] + 1] = False
    t = np.arange(g.n)
    decision = (t + 1 <= g.L) & legal[:, 0]
    return {"n": g.n, "A": A, "legal": legal, "exact": exact, "decision": decision,
            "ref_action": st["ref_action"].copy(), "side": st["side"].copy()}


class _FakeInp:
    def __init__(self, m, hz, g):
        self.grids = {"p": (hz, g)}
        self.minutes = {"p": np.arange(g.n, dtype=np.int64)}
        self._cf, self._op = _prices(m)
        self.h_min = 1

    def period_prices(self, p):
        return self._cf, self._op


# ---------------------------------------------------------------- 1. close t / open t + 1
def test_targets_and_context_use_the_state_before_t_and_the_fill_at_t_plus_1():
    rng, m, hz, g = _grid(1)
    K, h, warm = 8, 20, 30
    sol = ob.solve_family(g, K, h)
    st = oat.reference_states(g, sol.trades)
    tab = _synthetic_table(rng, g, st, K, h)
    cf, op = _prices(m)
    ts = D.training_set(tab, st, g, warm, K, h, cf, op, 1000)
    assert len(ts["rows"]) > 50
    side = st["side"].astype(np.int64)
    assert np.array_equal(ts["y1"], D.side_class(side[ts["rows"] + 1]))           # side after the fill at t + 1
    assert np.array_equal(ts["grow"], ts["rows"] + 1000)
    c = np.empty(8)
    for i in rng.choice(len(ts["rows"]), 20, replace=False):
        t = int(ts["rows"][i])
        D.ctx_fill(c, int(side[t]), int(st["entry"][t]), int(st["used"][t]), t, K, g.n, h, cf, op)
        assert np.array_equal(c, ts["ctx"][i])
        if side[t] != 0:                                                         # the entry fill is at an open <= t
            assert st["entry"][t] <= t and c[2] == math.log1p(t + 1 - st["entry"][t])
    # a reference change decided at t is filled at the open of t + 1 (the executor's fill index)
    ch = np.flatnonzero(st["ref_action"][:g.L] != 0)
    for t in ch[:10]:
        assert side[t + 1] != side[t] or st["ref_action"][t] in (2, 3)


# ---------------------------------------------------------------- 2. causality of windows / encoder / normalisation
@pytest.mark.parametrize("family,L", [("MLP", 1), ("TCN", 64), ("GRU", 64), ("PATCH_TRANSFORMER", 64)])
def test_future_rows_do_not_change_the_score_and_rows_before_the_window_are_invisible(family, L):
    torch.manual_seed(0)
    dev = "cuda" if CUDA else "cpu"
    m = N.Student(family, L, 16, 7, "T3_SOFT_PREFERENCE").to(dev).eval()
    X = torch.randn(400, 7, device=dev)
    rows = np.array([200, 250, 300], np.int64)
    z0 = TR.encode(m, X, rows, L)
    inside = np.zeros(400, bool)
    for r in rows:
        inside[r - L + 1:r + 1] = True
    X2 = X.clone()
    out_rows = torch.as_tensor(np.flatnonzero(~inside), device=dev)       # after the rows / before or between windows
    X2[out_rows] = torch.randn(len(out_rows), 7, device=dev) * 10
    z1 = TR.encode(m, X2, rows, L)                                         # same batch shape -> bitwise equal
    assert np.array_equal(z0, z1)
    # batched encoding equals one explicit window at a time
    for i, r in enumerate(rows):
        xb = X[r - L + 1:r + 1][None]
        with torch.inference_mode():
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            zz = m.encode(xb).float().cpu().numpy()
        assert np.allclose(zz[0], z0[i], atol=1e-5, rtol=1e-5)


def test_preprocessing_uses_only_its_training_rows():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(1000, 5))
    X[::7, 1] = np.nan
    X[:, 3] = 2.0                                   # constant column
    X[:, 4] = np.nan                                # all missing
    X[5, 0] = np.inf
    p1 = D.fit_preprocessing(X, 100, 600)
    X2 = X.copy()
    X2[600:] = rng.normal(size=(400, 5)) * 100       # after the end of the training horizon
    p2 = D.fit_preprocessing(X2, 100, 600)
    for k in ("median", "mean", "scale"):
        assert np.array_equal(p1[k], p2[k])
    assert p1["constant"][3] and p1["scale"][3] == 1.0 and p1["all_missing"][4] and p1["median"][4] == 0.0
    Z = D.apply_preprocessing(X, p1)
    assert np.isfinite(Z).all() and Z.dtype == np.float32
    assert np.allclose(Z[100:600, 0].mean(), 0, atol=1e-5)


# ---------------------------------------------------------------- 3 + 4. labels inside the horizon, support, masks
def test_common_support_weights_completeness_masks_and_keep_zero():
    rng, m, hz, g = _grid(2)
    K, h, warm = 10, 15, 25
    sol = ob.solve_family(g, K, h)
    st = oat.reference_states(g, sol.trades)
    cf, op = _prices(m)
    tab = _synthetic_table(rng, g, st, K, h)
    ts = D.training_set(tab, st, g, warm, K, h, cf, op, 0)
    rows = ts["rows"]
    assert rows.min() >= warm and rows.max() + 1 <= g.L                            # labels end inside the period
    assert ts["legal"][:, 1:].any(axis=1).all() and ts["legal"][:, 0].all()
    assert np.all(ts["A"][:, 0] == 0.0)
    assert np.isnan(ts["A"][~ts["legal"]]).all() and np.isfinite(ts["A"][ts["legal"]]).all()
    assert ts["reach"][np.arange(len(rows)), ts["y1"]].all()
    # forced-KEEP rows are not in the support but are counted
    alt = tab["legal"][:, 1:].any(axis=1)
    t = np.arange(g.n)
    forced = (t >= warm) & (t <= g.L - 1) & ~alt
    assert ts["counts"]["forced_keep_rows"] == int(forced.sum()) and not np.isin(rows, np.flatnonzero(forced)).any()
    p = D.soft_targets(ts["A"], ts["legal"], ts["s"])
    assert np.allclose(p.sum(axis=1), 1.0) and np.all(p[~ts["legal"]] == 0.0)
    k = ts["legal"][:, 1:].sum(axis=1)
    msq = np.where(ts["legal"][:, 1:], ts["A"][:, 1:] ** 2, 0).sum(axis=1) / k
    assert ts["s"] == math.sqrt(msq.mean())
    # an inexact value of a legal action is listed, never replaced by 0
    bad = [int(rows[3]), int(rows[10])]
    tab2 = _synthetic_table(np.random.default_rng(2), g, st, K, h, inexact_rows=bad)
    ts2 = D.training_set(tab2, st, g, warm, K, h, cf, op, 0)
    assert set(bad) <= set(ts2["incomplete_rows"].tolist()) and not np.isin(bad, ts2["rows"]).any()


# ---------------------------------------------------------------- 5. small known Q vector
def test_regression_softmax_near_tie_bad_action_and_no_illegal_normalisation():
    A = np.array([[0.0, -0.1, 0.05, np.nan], [0.0, 0.0300000001, 0.03, np.nan], [0.0, -5.0, np.nan, np.nan]])
    legal = np.isfinite(A)
    s = 0.1
    p = D.soft_targets(A, legal, s)
    e = np.exp(-(0.05 - np.array([0.0, -0.1, 0.05])) / s)
    assert np.allclose(p[0, :3], e / e.sum()) and p[0, 3] == 0.0
    assert abs(p[1, 1] - p[1, 2]) < 1e-6 and p[1, 3] == 0.0                   # near tie -> near-equal preference
    assert p[2, 1] < 1e-20 and p[2, 0] == pytest.approx(1.0, abs=1e-15) and p[2, 2] == 0.0          # clearly bad action
    ts = {"grow": np.zeros(3, np.int64), "ctx": np.zeros((3, 8)), "y1": np.array([2, 1, 0]),
          "reach": np.array([[1, 0, 1], [1, 1, 0], [1, 0, 0]], bool), "legal": legal, "A": A, "p3": p}
    d = TR.GpuData(np.zeros((1, 1), np.float32), ts, s, device="cpu")
    i = torch.arange(3)
    # T2: mean squared error over the legal alternatives of A / s (KEEP not a target)
    out = torch.tensor([[-1.0, 0.5, 9.0], [0.3, 0.3, 9.0], [-50.0, 9.0, 9.0]])
    assert torch.allclose(TR.loss_fn("T2_ADVANTAGE", out, d, i), torch.zeros(3), atol=1e-6)
    # T3: KL = 0 at the teacher's distribution; illegal logits do not matter
    lg = torch.log(torch.tensor(np.where(p > 0, p, 1e-300), dtype=torch.float32))
    lg[:, 3] = 123.0
    lg[2, 2] = -77.0
    assert torch.allclose(TR.loss_fn("T3_SOFT_PREFERENCE", lg, d, i), torch.zeros(3), atol=1e-5)
    # T1: unreachable classes never enter the normalisation
    z = torch.tensor([[0.0, 100.0, 1.0], [0.0, 0.0, 100.0], [5.0, 100.0, 100.0]])
    l1 = TR.loss_fn("T1_POSITION", z, d, i)
    assert torch.allclose(l1, torch.tensor([math.log(1 + math.e) - 1.0, math.log(2.0), 0.0]), atol=1e-5)


# ---------------------------------------------------------------- 6 + 11. legality of the own account, mtm_v2
def _random_head(rng, target, n, ns, scale=1.0):
    Z = rng.normal(size=(n, N.D_Z)).astype(np.float32)
    W = {"W1": rng.normal(size=(N.HEAD_HIDDEN, N.D_Z + 8)) * 0.1, "b1": rng.normal(size=N.HEAD_HIDDEN) * 0.1,
         "W2": rng.normal(size=(ns, N.HEAD_HIDDEN)) * scale, "b2": rng.normal(size=ns)}
    return EX.Head(target, Z=Z, W=W), Z, W


@pytest.mark.parametrize("target", ["T1_POSITION", "T2_ADVANTAGE", "T3_SOFT_PREFERENCE"])
def test_legality_from_the_own_account_budget_hold_flat_boundary_and_mtm(target):
    rng, m, hz, g = _grid(5, 600)
    cf, op = _prices(m)
    ns = 4 if target == "T3_SOFT_PREFERENCE" else 3
    for K, h, warm in ((4, 30, 20), (30, 1, 0)):
        head, _, _ = _random_head(rng, target, g.n, ns)
        sim = EX.replay(g, head, K, h, warm, cf, op)
        assert sim["error"] == 0
        tr, lg = sim["trades"], sim["log"]
        st = oat.reference_states(g, tr)
        rs, _ = oat.legality(g, st, K, h)
        Lp = g.L + 1
        assert np.array_equal(lg["side_before"][:Lp], st["side"][:Lp])
        assert np.array_equal(lg["used_before"][:Lp], st["used"][:Lp])
        assert np.array_equal(lg["reason"], rs)
        assert len(tr) <= K and all(int(x["exit"]) - int(x["entry"]) >= h for x in tr if not x["terminal"])
        assert len(tr) == 0 or int(tr["entry"].min()) > warm
        if K == 4:
            assert (rs[:, 2] == oat.R_BUDGET).any() or len(tr) < K
            assert (rs[:, 1] == oat.R_MIN_HOLD).any()
        assert lg["choice"][g.L:].tolist() == [EX.CH_BOUNDARY] * (g.n - g.L)       # no decision after L
        act = lg["action"]
        assert np.all(rs[np.arange(g.n)[act > 0], act[act > 0]] == oat.R_LEGAL)    # chosen actions legal
        # mtm_v2: an open position at the end is valued, no exit fill / fee is booked
        rep = replay(hz, tr, g.equity0, terminal=MTM)
        assert close_enough(rep.summary["equity_final"], sim["cash_final_solver"])
        assert rep.summary.get("n_terminal_fills", 0) == 0
        if len(tr) and tr["terminal"][-1]:
            assert int(tr["exit"][-1]) == g.L + 1


def test_one_continuous_account_without_monthly_reset():
    from trilevel_v1.students.revalue import summarize
    rng, m, hz, g = _grid(6, 700)
    cf, op = _prices(m)
    head, _, _ = _random_head(rng, "T2_ADVANTAGE", g.n, 3)
    sim = EX.replay(g, head, 20, 5, 0, cf, op)
    rep = replay(hz, sim["trades"], g.equity0, terminal=MTM)
    eq = rep.path["equity"]
    assert np.isfinite(eq).all() and close_enough(eq[-1], rep.summary["equity_final"])
    S = summarize(hz, rep, g.equity0)
    assert "months" in S


# ---------------------------------------------------------------- 7. the hidden Oracle state never enters
def test_reference_position_and_budget_do_not_change_the_replay():
    rng, m, hz, g = _grid(7)
    inp = _FakeInp(m, hz, g)
    head, Z, W = _random_head(rng, "T3_SOFT_PREFERENCE", g.n, 4)
    torch.manual_seed(0)
    model = N.Student("MLP", 1, 8, 3, "T3_SOFT_PREFERENCE")
    with torch.no_grad():
        model.head.fc1.weight.copy_(torch.tensor(W["W1"]))
        model.head.fc1.bias.copy_(torch.tensor(W["b1"]))
        model.head.fc2.weight.copy_(torch.tensor(W["W2"]))
        model.head.fc2.bias.copy_(torch.tensor(W["b2"]))
    nat = lambda ev, ctx: EV.native_scores_nn(model, Z[ev], ctx)  # noqa: E731
    r_a = EV.run(inp, "p", head, 10, 0, np.zeros(g.n, np.int8), nat, "a")
    other = np.where(np.arange(g.n) % 97 < 40, 1, -1).astype(np.int8)                  # another "reference"
    r_b = EV.run(inp, "p", head, 10, 0, other, nat, "b")
    assert np.array_equal(r_a["actions"], r_b["actions"])
    assert all(np.array_equal(r_a["trades_arr"][k], r_b["trades_arr"][k]) for k in ("entry", "exit", "side"))
    assert r_a["native_check"]["actions_equal"] and r_a["native_check"]["evaluated_rows"] > 0


# ---------------------------------------------------------------- 8. explicit windows vs optimised execution
@pytest.mark.parametrize("L", [64, 256, 1024])
def test_tcn_lattice_equals_the_explicit_dilated_computation_and_covers_the_window(L):
    torch.manual_seed(L)
    enc = N.TCNEncoder(9, 24, L).double().eval()
    x = torch.randn(3, L, 9, dtype=torch.float64)
    with torch.no_grad():
        assert torch.allclose(enc(x), enc.forward_full(x), atol=1e-12, rtol=1e-12)
        x2 = x.clone()
        x2[:, 0] += 5.0                                                     # the oldest row of the window is seen
        assert not torch.allclose(enc(x2), enc(x))
    assert N.tcn_receptive_field(L) >= L


def test_gru_state_is_reset_per_window_and_transformer_masks():
    torch.manual_seed(1)
    gru = N.GRUEncoder(5, 12).eval()
    x = torch.randn(2, 64, 5)
    long = torch.cat([torch.randn(2, 100, 5), x], dim=1)
    with torch.no_grad():
        assert torch.allclose(gru(x), gru(long[:, -64:]))                 # the window alone determines the output
    tf = N.PatchTransformerEncoder(5, 16, 64).eval()
    with torch.no_grad():
        base = tf(x)
        pad = torch.zeros(2, 64, dtype=torch.bool)
        assert torch.allclose(tf(x, pad), base, atol=1e-6)
        pad[:, :16] = True                                                # first patch fully padded -> masked
        x3 = x.clone()
        x3[:, :16] = 99.0
        assert torch.allclose(tf(x3, pad), tf(x, pad), atol=1e-5)
    blk = tf.blocks
    assert not torch.equal(blk[0].ff1.weight, blk[1].ff1.weight)            # separately initialised blocks


# ---------------------------------------------------------------- 9. native head vs replay head
@pytest.mark.parametrize("target", ["T1_POSITION", "T2_ADVANTAGE", "T3_SOFT_PREFERENCE"])
def test_numba_head_equals_native_float64_head_including_near_ties(target):
    rng = np.random.default_rng(9)
    ns = 4 if target == "T3_SOFT_PREFERENCE" else 3
    torch.manual_seed(2)
    model = N.Student("MLP", 1, 8, 3, target)
    W = N.head_arrays(model)
    Z = rng.normal(size=(500, N.D_Z)).astype(np.float32)
    C = rng.normal(size=(500, 8))
    nat = N.head_torch64(model, Z, C)
    out = np.empty(ns)
    for i in range(500):
        EX.head_scores(Z[i], C[i], W["W1"], W["b1"], W["W2"], W["b2"], out)
        assert np.allclose(out, nat[i], atol=1e-12, rtol=1e-12)
    # exact ties and tiny gaps: the rule (KEEP / own side first, then the fixed order) is identical
    reason = np.zeros((6, 4), np.uint8)
    side = np.array([0, 1, -1, 0, 1, -1], np.int8)
    reason[side == 0, 1] = oat.R_NOT_APPLICABLE
    reason[side > 0, 2] = oat.R_NOT_APPLICABLE
    reason[side < 0, 3] = oat.R_NOT_APPLICABLE
    for sc in (np.zeros((6, ns)), np.full((6, ns), 0.25), np.tile(np.array([0.1, 0.1 + 1e-15, 0.1, 0.1][:ns]), (6, 1))):
        a_np = EX.choose_np(EX.TARGET_CODE[target], sc, reason, side)
        for r in range(6):
            assert EX.choose(EX.TARGET_CODE[target], sc[r], reason[r], int(side[r])) == a_np[r]
    z = np.zeros((6, ns))
    assert (EX.choose_np(EX.TARGET_CODE[target], z, reason, side) == 0).all()          # exact tie -> KEEP


# ---------------------------------------------------------------- 10. save / load / resume
@pytest.mark.skipif(not CUDA, reason="training loop runs on CUDA")
def test_checkpoint_resume_equals_an_uninterrupted_fit(tmp_path):
    rng = np.random.default_rng(10)
    n, F_ = 600, 6
    X = rng.normal(size=(n + 10, F_)).astype(np.float32)
    legal = np.ones((n, 4), bool)
    A = rng.normal(0, 0.01, (n, 4))
    A[:, 0] = 0
    ts = {"grow": np.arange(5, n + 5), "ctx": rng.normal(size=(n, 8)), "y1": rng.integers(0, 3, n),
          "reach": np.ones((n, 3), bool), "legal": legal, "A": A}
    ts["p3"] = D.soft_targets(A, legal, 0.01)
    d = TR.GpuData(X, ts, 0.01)
    tc = {"epochs": 4, "batch": 64, "checkpoints": [2, 4], "clip_grad_norm": 1.0, "lr_min": 3e-6,
          "optimizer": {"lr": 3e-4, "weight_decay": 1e-4, "betas": [0.9, 0.999], "eps": 1e-8}}
    sp = {"id": "t", "target": "T3_SOFT_PREFERENCE", "family": "MLP", "L": 1, "width": 16, "seed": 37}
    TR.fit(sp, d, F_, tc, tmp_path / "a", 4, log=lambda *a: None)
    TR.fit(sp, d, F_, tc, tmp_path / "b", 2, log=lambda *a: None)          # interrupted after pass 2
    TR.fit(sp, d, F_, tc, tmp_path / "b", 4, log=lambda *a: None)          # resumed
    a = torch.load(tmp_path / "a" / "ckpt_ep4.pt", weights_only=False)["model"]
    b = torch.load(tmp_path / "b" / "ckpt_ep4.pt", weights_only=False)["model"]
    for k in a:
        assert torch.allclose(a[k], b[k], atol=1e-6), k
    ra = json.loads((tmp_path / "a" / "train.json").read_text())
    assert ra["total_steps_planned"] == 4 * math.ceil(n / 64) and ra["epochs_done"] == 4
    m = TR.load_ckpt(tmp_path / "a" / "ckpt_ep2.pt", F_)
    assert not m.training


def test_lr_schedule_warmup_and_cosine_end():
    tot, w = 1000, 50
    assert TR.lr_at(0, tot, w, 3e-4, 3e-6) == pytest.approx(3e-4 / 50)
    assert TR.lr_at(49, tot, w, 3e-4, 3e-6) == pytest.approx(3e-4)
    assert TR.lr_at(999, tot, w, 3e-4, 3e-6) == pytest.approx(3e-6, rel=1e-3)


def test_sizes_within_tolerance_and_L_clearly_larger():
    for fam in N.FAMILIES:
        for L in N.WINDOWS[fam]:
            s = N.size_config(fam, L, "S", 57)
            l_ = N.size_config(fam, L, "L", 57)
            assert s["within_tolerance"] and l_["within_tolerance"] and l_["params_T3"] > 3 * s["params_T3"]


# ---------------------------------------------------------------- 12. benchmark never feeds the selection
def test_selection_is_frozen_from_validation_only_and_refuses_existing_benchmark_files(tmp_path):
    from trilevel_v1.students.neural import stages as ST

    def ev(J, lp, f1):
        return {"status": "COMPLETE", "metrics": {"J": J, "L_position": lp, "tol5": {"f1": f1}},
                "economics": {}, "budget": {}, "native_check": {}}
    specs = []
    for t in ST.TARGETS:
        for fam in ST.FAM_ORDER:
            for L, size, p in ((64, "S", 5), (64, "L", 20)):
                specs.append({"id": f"{t}_{fam}_{L}_{size}", "target": t, "family": fam, "L": L, "size": size,
                              "width": 8, "params": p})
    for sp in specs:
        fd = tmp_path / "A" / "fits" / sp["id"]
        fd.mkdir(parents=True)
        J = 0.5 if sp["size"] == "S" else 0.4
        (fd / "evals.json").write_text(json.dumps({"evals": {"3": ev(J + 0.01, 0.3, 0.2), "6": ev(J, 0.3, 0.2),
                                                             "12": ev(J, 0.3, 0.2)}}))
    for cid in ("LGBM15_T1_POSITION", "LGBM15_T2_ADVANTAGE", "CONST_FLAT", "CONST_LONG", "CONST_SHORT"):
        cd = tmp_path / "A" / "controls" / cid
        cd.mkdir(parents=True)
        (cd / "val.json").write_text(json.dumps(ev(0.6, 0.5, 0.0)))

    class S_:
        rd = tmp_path
    plan = {"selection_specs": specs}
    bad = tmp_path / "B" / "fits" / "x"
    bad.mkdir(parents=True)
    (bad / "bench.json").write_text("{}")
    with pytest.raises(RuntimeError):
        ST.select(S_(), plan)
    (bad / "bench.json").unlink()
    sel = ST.select(S_(), plan)
    assert len(sel["selected"]) == 12 and all(s["size"] == "L" and s["epoch"] == 6 for s in sel["selected"])
    assert sel["control_L1"]["id"] == "CONST_FLAT" and sel["sha256"]
    (bad / "bench.json").write_text(json.dumps({"metrics": {"J": 0.0}}))         # written after the freeze
    assert ST.select(S_(), plan) == sel                                          # frozen file, never recomputed


def test_final_specs_carry_cost_key_and_amendment_chain(tmp_path):
    """Amendment A1: stage B ordering needs flops_per_window from the plan; documented amendments chain keys."""
    import json
    from trilevel_v1.students.neural import stages as ST
    plan = {"selection_specs": [{"id": "sel__T1_POSITION__GRU__L256__S__s37", "flops_per_window": 4.0e9}]}
    sel = {"selected": [{"target": "T1_POSITION", "family": "GRU", "L": 256, "size": "S", "width": 216,
                         "params": 1, "epoch": 3, "selection_spec": "sel__T1_POSITION__GRU__L256__S__s37"}]}
    specs = ST.final_specs(sel, plan)
    assert len(specs) == 3 and all(s["flops_per_window"] == 4.0e9 for s in specs)
    assert ST.est_cost(specs[0]) > 0 and ST.est_cost(ST.final_specs(sel)[0]) > 0
    (tmp_path / "plan_amendments.json").write_text(json.dumps({"amendments": [
        {"from_key": "a", "to_key": "b"}, {"from_key": "b", "to_key": "c"}]}))
    assert ST._amended_key(tmp_path, "a") == "c" and ST._amended_key(tmp_path, "x") == "x"


def test_stage_b_replay_file_does_not_shadow_training_record():
    """Amendment A2: the development replay of a final fit must not use train.json (the training record)."""
    from trilevel_v1.students.neural.stages import b_file_tag
    assert b_file_tag("train") == "dev" and b_file_tag("bench") == "bench"
