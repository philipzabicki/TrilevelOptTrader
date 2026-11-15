"""Tests of the trial "a small correction to the frozen BASE+ forecast" (featgen/v5fz.py, featgen/v5fz_run.py;
config configs/v5_frozen_forecast_v1.json). Synthetic data only."""
from __future__ import annotations

import numpy as np
import pytest

from trilevel_v1.featgen import gbdt5, mch, select5, v5fz, v5fz_run

PP = {"ridge": 0.01, "l1_radius": 0.25, "tol": 1e-11, "max_iter": 20000}
NAN = float("nan")


def _ce(F, q):
    u = np.column_stack([np.zeros(len(F)), F])
    lse = np.log(np.exp(u).sum(1))
    return float((q.sum(1) * lse - q[:, 1] * F[:, 0] - q[:, 2] * F[:, 1]).sum())


def _problem(n=400, k=4, amp=0.6, seed=3):
    rng = np.random.default_rng(seed)
    U = rng.uniform(-1, 1, (n, k))
    F = 0.3 * rng.standard_normal((n, 2))
    logit = F + amp * U[:, :1] * np.array([1.0, -1.0])
    p = np.exp(np.column_stack([np.zeros(n), logit]))
    q = np.ascontiguousarray(p / p.sum(1, keepdims=True))
    return np.ascontiguousarray(U), np.ascontiguousarray(F), q


# ------------------------------------------------------------------------------------------------ scaling
def test_midrank_ties_missing_and_zero():
    zm = v5fz.ZMap(np.array([[1.0], [1.0], [2.0], [NAN]]))
    assert zm.names() == ["c0:value", "c0:missing"]
    C = zm.transform(np.array([[1.0], [2.0], [NAN], [1.5], [5.0], [0.0], [np.inf]]))
    assert np.allclose(C[:, 0], [-1 / 3, 2 / 3, 0.0, 1 / 3, 1.0, -1.0, 0.0])
    assert np.allclose(C[:, 1], [-0.25, -0.25, 0.75, -0.25, -0.25, -0.25, 0.75])
    assert np.abs(C).max() <= 1.0


def test_binary_signal_and_noise_get_the_same_map():
    z = np.array([1.0, 1.0, 1.0, -1.0, -1.0])
    a, b = v5fz.ZMap(z[:, None]), v5fz.ZMap(z[::-1].copy()[:, None])
    assert np.allclose(a.transform(z[:, None])[:, 0], [0.4, 0.4, 0.4, -0.6, -0.6])
    assert np.array_equal(a.transform(z[:, None]), b.transform(z[:, None]))


def test_constant_duplicate_and_indicator_only_columns():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(50)
    only_ind = np.where(rng.random(50) < 0.3, NAN, 7.0)             # finite values constant, missingness varies
    Z = np.column_stack([np.full(50, 2.0), x, x, np.full(50, NAN), only_ind, 3.0 * x + 1.0])
    zm = v5fz.ZMap(Z)
    # kept: x (value), only_ind (missing indicator); 3x+1 has the same ranks as x -> identical component, counted once
    assert zm.names() == ["c1:value", "c4:missing"]
    assert zm.constant == 2 and zm.duplicate == 2
    C = zm.transform(Z)
    assert C[:, 1].min() < 0 < C[:, 1].max()
    assert v5fz.ZMap(np.zeros((10, 0))).m == 0 and v5fz.ZMap(np.full((10, 3), 4.0)).m == 0


# ------------------------------------------------------------------------------------------------ solver
def test_gradient_matches_finite_differences():
    U, F, q = _problem()
    rng = np.random.default_rng(1)
    W = 0.1 * rng.standard_normal((U.shape[1], 2))
    G = np.empty_like(W)
    f0 = v5fz.obj_grad(U, F, q, W, 0.01, G)
    manual = _ce(F + U @ W, q) / len(U) + 0.005 * (W ** 2).sum()
    assert abs(f0 - manual) < 1e-12
    tmp = np.empty_like(W)
    for j in range(W.shape[0]):
        for c in range(2):
            Wp, Wm = W.copy(), W.copy()
            Wp[j, c] += 1e-6
            Wm[j, c] -= 1e-6
            num = (v5fz.obj_grad(U, F, q, Wp, 0.01, tmp) - v5fz.obj_grad(U, F, q, Wm, 0.01, tmp)) / 2e-6
            assert abs(num - G[j, c]) < 1e-8


def test_projection_onto_l1_ball():
    rng = np.random.default_rng(2)
    for _ in range(50):
        v = rng.standard_normal(6)
        w = v.copy()
        v5fz.proj_l1(w, 0.25, np.empty(6))
        assert np.abs(w).sum() <= 0.25 + 1e-15 and np.all(w * v >= 0)
        for _ in range(20):                                         # no feasible point is closer
            u = rng.standard_normal(6)
            u *= 0.25 * rng.random() / np.abs(u).sum()
            assert ((w - v) ** 2).sum() <= ((u - v) ** 2).sum() + 1e-12
    small = np.array([0.1, -0.05, 0.0])
    w = small.copy()
    v5fz.proj_l1(w, 0.25, np.empty(3))
    assert np.array_equal(w, small)


@pytest.mark.parametrize("amp,active", [(0.6, True), (0.02, False)])
def test_solver_agrees_with_independent_solver(amp, active):
    from scipy.optimize import minimize
    U, F, q = _problem(amp=amp)
    k = U.shape[1]
    r = v5fz.fit(U, F, q, PP)
    assert max(r["l1"]) <= 0.25 + v5fz.BOUND_TOL
    assert (max(r["l1"]) > 0.25 - 1e-9) == active

    def obj(x):                                                     # W = P - N, P, N >= 0 (smooth constraint)
        W = (x[:2 * k] - x[2 * k:]).reshape(k, 2)
        G = np.empty_like(W)
        f = v5fz.obj_grad(U, F, q, W, 0.01, G)
        return f, np.concatenate([G.ravel(), -G.ravel()])
    cons = [{"type": "ineq", "fun": (lambda x, c=c: 0.25 - x[c:2 * k:2].sum() - x[2 * k + c::2].sum())}
            for c in range(2)]
    s = minimize(obj, np.zeros(4 * k), jac=True, bounds=[(0, None)] * (4 * k), constraints=cons, method="SLSQP",
                 options={"ftol": 1e-14, "maxiter": 1000})
    Ws = (s.x[:2 * k] - s.x[2 * k:]).reshape(k, 2)
    tmp = np.empty_like(Ws)
    f_own = v5fz.obj_grad(U, F, q, r["W"], 0.01, tmp)
    assert f_own <= s.fun + 1e-10
    assert np.abs(Ws - r["W"]).max() < 1e-4
    assert f_own < v5fz.obj_grad(U, F, q, np.zeros((k, 2)), 0.01, tmp)


def test_unfinished_fit_is_an_error():
    U, F, q = _problem(amp=0.02)                              # interior optimum: needs many iterations
    with pytest.raises(v5fz.FitNotConverged):
        v5fz.fit(U, F, q, dict(PP, max_iter=3))


def test_zero_correction_reproduces_the_offset():
    U, F, q = _problem()
    D = np.empty_like(F)
    v5fz.lin_off(U, np.zeros((U.shape[1], 2)), F, D)
    assert np.array_equal(D, F)


# ------------------------------------------------------------------------------------------------ fold (hand-made)
def _fold(seed=7, n=260, a=200, b=260):
    rng = np.random.default_rng(seed)
    train = np.arange(0, 200)
    val = np.array([203, 210, 211, 230, 259])
    q = rng.dirichlet(np.ones(3) * 3, n)
    F0_tr, F0_v = 0.2 * rng.standard_normal((200, 2)), 0.2 * rng.standard_normal((5, 2))
    Dtr, Dv = 0.05 * rng.standard_normal((200, 2)), 0.05 * rng.standard_normal((5, 2))
    ctrl = [None] * 9 + [np.stack([np.zeros_like(Dtr), Dtr]), np.stack([np.zeros_like(Dv), Dv])]
    f = {"fold": 1, "train": train, "val": val, "a": a, "b": b, "n_val": b - a, "val_local": val - a,
         "qtr": np.ascontiguousarray(q[train]), "qv": np.ascontiguousarray(q[val]),
         "F0_tr": np.ascontiguousarray(F0_tr), "F0_v": np.ascontiguousarray(F0_v), "ctrl": ctrl}
    z = rng.standard_normal(n)
    z[rng.random(n) < 0.1] = NAN
    return f, z, q


def test_reference_is_f0_plus_control_and_empty_blocks_score_zero():
    f, z, _ = _fold()
    ff = v5fz.FrozenFold(f, [7, 20, 41], PP)
    assert ff.ref_check["equal"]
    assert np.array_equal(ff.Fv, f["F0_v"] + f["ctrl"][10][-1])
    Lc = gbdt5.ce_sum_off(f["F0_v"], f["ctrl"][10][-1], f["qv"])
    for Z, st in ((np.zeros((260, 0)), "EMPTY_Z"), (np.full((260, 2), 1.5), "NO_TRAIN_VARIATION"),
                  (np.full((260, 1), NAN), "NO_TRAIN_VARIATION")):
        r = ff.eval(Z)
        assert r["status"] == st and r["res"][0]["L"] == [Lc] * 4
        nat = mch.combine_v5([{"L_control": r["res"][0]["L_control"], "L": r["res"][0]["L"], "n": r["n"]}], 1e-12)
        assert nat["score"] == 0.0 and nat["s"] == [0.0] * 4


def test_shift_moves_whole_z_with_its_missing_values_by_hand():
    f, z, q = _fold()
    shifts = [7, 20, 41]
    ff = v5fz.FrozenFold(f, shifts, PP)
    h0 = ff.ctrl_hash()
    r = ff.eval(z[:, None])
    assert r["components"] == 2 and r["inputs"] == 4               # value + missing indicator, two inputs each
    assert ff.ctrl_hash() == h0
    W = np.array(r["W"])
    assert max(r["l1"]) <= 0.25 + v5fz.BOUND_TOL
    zm = v5fz.ZMap(z[f["train"], None])
    Fc = f["F0_v"] + f["ctrl"][10][-1]
    p = np.exp(np.column_stack([np.zeros(5), Fc]))
    p /= p.sum(1, keepdims=True)
    d = p[:, 1] - p[:, 2]
    blk = z[200:260]
    for j, s in enumerate([0] + shifts):
        zs = np.roll(blk, s)[f["val_local"]]                        # the minute receives Z of s minutes earlier, circular
        C = zm.transform(zs[:, None])
        Uv = np.hstack([C, C * d[:, None]])
        assert abs(_ce(Fc + Uv @ W, f["qv"]) - r["res"][0]["L"][j]) < 1e-10
    assert np.isnan(np.roll(blk, 7)[f["val_local"]]).any() or np.isnan(blk).any()


def test_validation_target_does_not_change_the_coefficients():
    f, z, q = _fold()
    f2 = dict(f, qv=np.full_like(f["qv"], 1.0 / 3.0))
    r1 = v5fz.FrozenFold(f, [7, 20, 41], PP).eval(z[:, None])
    r2 = v5fz.FrozenFold(f2, [7, 20, 41], PP).eval(z[:, None])
    assert r1["W"] == r2["W"] and r1["res"][0]["L"] != r2["res"][0]["L"]
    r3 = v5fz.FrozenFold(f, [7, 20, 41], PP).eval(z[:, None], [f["qv"], f2["qv"]])
    assert r3["res"][0]["L"] == r1["res"][0]["L"] and r3["res"][1]["L"] == r2["res"][0]["L"]


def test_many_columns_with_duplicates():
    f, z, _ = _fold()
    rng = np.random.default_rng(11)
    Z = np.column_stack([z, rng.standard_normal(260), z, np.full(260, 1.0)])
    ff = v5fz.FrozenFold(f, [7, 20, 41], PP)
    r = ff.eval(Z)
    assert r["components"] == 3 and r["dropped_duplicate"] == 2 and r["dropped_constant"] == 1
    r1 = ff.eval(np.column_stack([z, Z[:, 1]]))
    assert r["res"][0]["L"] == r1["res"][0]["L"]


# ------------------------------------------------------------------------------------------------ with the real v5 fold
@pytest.fixture(scope="module")
def synth():
    rng = np.random.default_rng(5)
    n, kx = 12_000, 4
    X = rng.standard_normal((n, kx))
    X[rng.random((n, kx)) < 0.01] = np.nan
    logits = np.column_stack([np.zeros(n), 0.8 * np.nan_to_num(X[:, 0]), -0.6 * np.nan_to_num(X[:, 1])])
    p = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    q = 0.7 * p + 0.3 * rng.dirichlet(np.ones(3), n)
    z = np.where(rng.standard_normal(n).cumsum() > 0, 1.0, -1.0)
    zn = np.where(rng.standard_normal(n).cumsum() > 0, 1.0, -1.0)
    q = mch.q_shift(mch.q_mix(q, 0.88), 0.03, z)
    train = np.sort(rng.choice(9000, 8192, replace=False))
    a, b = 9000, 12000
    val = np.sort(rng.choice(np.arange(a, b), 2048, replace=False))
    fold = {"fold": 1, "a": a, "b": b, "n_val": b - a, "train": train, "val": val}
    return {"X": X, "q": q, "fold": fold, "cfg": select5.load_config(), "z": z, "zn": zn,
            "xh": [str(j) for j in range(kx)]}


def test_methods_share_the_reference_on_a_v5_fold(synth, tmp_path):
    s = synth
    names = ["c0", "c1", "c2", "c3"]
    vf = mch.V5Fold(s["X"], names, s["xh"], s["q"], s["fold"], [400, 1300, 2500], s["cfg"], "t", tmp_path)
    ff = v5fz.FrozenFold.of(vf, PP)
    assert ff.ref_check["equal"] and ff.shifts == [400, 1300, 2500]
    res, _ = v5fz_run.eval_block(vf, ff, s["z"][:, None])
    assert res["v5"][0]["L_control"] == res["fz"][0]["L_control"] == vf.f["L_control"]
    fz = res["fz"][0]
    assert fz["L"][0] < fz["L_control"] and max(fz["l1"]) <= 0.25 + v5fz.BOUND_TOL
    assert np.array(fz["W"])[0, 0] > 0 > np.array(fz["W"])[0, 1]     # LONG up, SHORT down with the embedded sign
    # resume: the cached F0 reproduces both methods bitwise
    vf2 = mch.V5Fold(s["X"], names, s["xh"], s["q"], s["fold"], [400, 1300, 2500], s["cfg"], "t", tmp_path)
    assert vf2.f0_cached and not vf.f0_cached
    res2, _ = v5fz_run.eval_block(vf2, v5fz.FrozenFold.of(vf2, PP), s["z"][:, None])
    assert res2["fz"][0]["L"] == fz["L"] and res2["fz"][0]["W"] == fz["W"] and res2["v5"][0]["L"] == res["v5"][0]["L"]


# ------------------------------------------------------------------------------------------------ driver
def test_decisions_and_pairing():
    def unit(real, sc):
        recs = [{"scenario": "Ps", "feature": fn, "method": m, "native": {"score": v, "raw": v, "penalty": 0.0},
                 "folds": [{"z_splits": 1, "l1": [0.1, 0.1], "at_bound": [False, False], "status": "OK"}]}
                for (fn, m), v in sc.items()]
        return {"real": real, "records": recs}
    cases = [{("sig", "v5"): 0.01, ("ctl", "v5"): -0.01, ("sig", "fz"): 0.0, ("ctl", "fz"): -0.01},   # fz: empty wins
             {("sig", "v5"): 0.01, ("ctl", "v5"): 0.01, ("sig", "fz"): 0.02, ("ctl", "fz"): 0.01},    # v5: positive tie
             {("sig", "v5"): -0.01, ("ctl", "v5"): -0.02, ("sig", "fz"): -0.01, ("ctl", "fz"): 0.03},
             {("sig", "v5"): 0.0, ("ctl", "v5"): 0.0, ("sig", "fz"): 0.01, ("ctl", "fz"): 0.0}]
    rows = v5fz_run.unit_table([unit(i, c) for i, c in enumerate(cases)])
    g = {(r["real"], r["method"]): r for r in rows}
    assert g[(0, "v5")]["pick"] == 1 and g[(0, "fz")]["pick"] == 0 and g[(0, "fz")]["empty"] == 1
    assert g[(0, "fz")]["beats_nonpos"] == 1
    assert g[(1, "v5")]["pick"] == 0 and g[(1, "v5")]["pos_tie"] == 1 and g[(1, "fz")]["pick"] == 1
    assert g[(2, "v5")]["beats_nonpos"] == 1 and g[(2, "v5")]["sig_neg"] == 1 and g[(2, "fz")]["noise_pick"] == 1
    assert g[(3, "v5")]["empty"] == 1 and g[(3, "v5")]["any_pos"] == 0 and g[(3, "fz")]["pick"] == 1


def test_config_frozen_values():
    cfg = v5fz_run.load_config()
    sc = cfg["small_correction"]
    assert (sc["ridge"], sc["l1_radius"], sc["intercept"]) == (0.01, 0.25, False)
    assert cfg["known_answer"]["process"]["realizations"] == 192
    rule = cfg["known_answer"]["process"]["rule"]
    assert rule not in ("mchoice-proc-1.0", "v5pf-proc-1.0")
    assert v5fz_run.process_material(rule, "a", 0, "sig") != v5fz_run.process_material("v5pf-proc-1.0", "a", 0, "sig")
    assert [s["id"] for s in cfg["known_answer"]["scenarios"]] == ["N", "Pw", "Ps", "Rs"]
