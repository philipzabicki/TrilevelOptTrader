"""GPU tree engine (gbdt_gpu / stage_gpu, prototype 2026-12-14). In float64 the batched fits choose the same splits
as gbdt5 and the scores agree with metric5.Stage to float rounding; in float32 the scores agree to a small tolerance.
Runs on the CPU backend of torch when no GPU is present (the GPU itself is checked by the benchmark, not here)."""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from trilevel_v1.featgen import gbdt5, gbdt_gpu as GG, metric5, stage_gpu  # noqa: E402
from tests.test_feature_generators_soft_v5 import small_cfg, synth_teacher  # noqa: E402


def _data(n=6000, kx=8, kz=3, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, kx + kz))
    X[rng.random(X.shape) < 0.02] = np.nan
    lg = 0.6 * np.nan_to_num(X[:, 0]) - 0.5 * np.nan_to_num(X[:, kx + 1])
    p = np.stack([np.ones(n), np.exp(lg), np.exp(-lg)], 1)
    p /= p.sum(1, keepdims=True)
    q = (0.7 * p + 0.3 * rng.dirichlet([1, 1, 1], n)).astype(np.float32).astype(np.float64)
    K = np.empty(X.shape, np.uint8)
    for j in range(X.shape[1]):
        gbdt5.codes(X[:, j], gbdt5.column_edges(X[:, j], 32), 32, K, j)
    return K, q


@pytest.mark.parametrize("dt", [torch.float64, torch.float32])
def test_fit_same_splits_as_gbdt5(dt):
    K, q = _data()
    kx = 8
    F0 = np.tile(gbdt5.init_logits(q), (len(q), 1))
    col, thr, ml, leaf, D = gbdt5.full_fit(np.ascontiguousarray(K[:, :kx]), np.ascontiguousarray(K[:, kx:]), F0, q,
                                           8, 3, 33, 1.0, 0.1, 1.0, 500.0)
    m = GG.fit(torch.as_tensor(K)[None], torch.as_tensor(F0, dtype=dt)[None], torch.as_tensor(q, dtype=dt)[None],
               torch.ones(1, len(q), dtype=dt), 8, 3, 33, 1.0, 0.1, 1.0, 500.0)
    assert np.array_equal(m["col"][0].numpy(), col) and np.array_equal(m["thr"][0].numpy(), thr)
    assert np.array_equal(m["ml"][0].numpy(), ml)
    tol = 1e-12 if dt == torch.float64 else 1e-4
    assert np.abs(m["D"][0].numpy() - D).max() < tol


def test_padding_rows_change_nothing():
    K, q = _data(seed=3)
    rng = np.random.default_rng(1)
    F0 = np.tile(gbdt5.init_logits(q), (len(q), 1))
    Kp = np.concatenate([K, rng.integers(0, 33, (700, K.shape[1])).astype(np.uint8)])
    Ks, w = GG.pad_stack([K, Kp])
    w[1, len(q):] = 0
    Fs, _ = GG.pad_stack([F0, np.concatenate([F0, np.zeros((700, 2))])])
    Qs, _ = GG.pad_stack([q, np.concatenate([q, np.full((700, 3), 0.3)])])
    d = torch.float64
    m = GG.fit(torch.as_tensor(Ks), torch.as_tensor(Fs, dtype=d), torch.as_tensor(Qs, dtype=d),
               torch.as_tensor(w, dtype=d), 6, 3, 33, 1.0, 0.1, 1.0, 500.0)
    assert torch.equal(m["col"][0], m["col"][1]) and torch.equal(m["thr"][0], m["thr"][1])
    assert torch.allclose(m["leaf"][0], m["leaf"][1], rtol=0, atol=1e-12)


def _z(n, seed, hidden):
    rng = np.random.default_rng(seed)
    Z = np.column_stack([hidden + 0.3 * rng.normal(size=n), rng.normal(size=n), rng.normal(size=n) ** 3])
    Z[rng.random(n) < 0.03, 0] = np.nan
    return Z


# Not 1e-12 in float64: gbdt5 builds right-sibling histograms by subtraction (parent - left), so a node without
# missing rows can carry a residual of ~1e-17 in its missing bin and break the exact tie between "missing left" and
# "missing right" (seen on F0 fold 4: same train logits, different routing of the missing validation rows).
@pytest.mark.parametrize("dt,tol,f0", [(torch.float64, 1e-4, "gpu"), (torch.float32, 1e-4, "gpu"),
                                       (torch.float64, 1e-9, "cpu"), (torch.float32, 1e-4, "cpu")])
def test_scores_match_metric5_stage(dt, tol, f0):
    cfg, n = small_cfg()
    rng = np.random.default_rng(11)
    hidden = rng.normal(size=n)
    t, X = synth_teacher(n, cfg, seed=11, hidden=hidden, strength=1.5)
    names = ["x0", "x1", "x2", "x3"]
    cpu = metric5.Stage(t, X, names, cfg, log=lambda *a: None)
    gpu = stage_gpu.GpuStage(t, X, names, cfg, device="cpu", dtype=dt, log=lambda *a: None, f0=f0)
    mat = {"base_seed": 37, "generation": 1, "generator": "round1"}
    cpu.set_shifts(mat)
    gpu.set_shifts(mat)
    assert gpu.shifts == cpu.shifts
    assert abs(gpu.L_control - cpu.L_control) / cpu.L_control < tol
    Zs = [_z(n, s, hidden) for s in (1, 2, 3)] + [rng.normal(size=(n, 2))]
    got = gpu.score_codes([gpu.fold_codes(Z) for Z in Zs])
    for Z, g in zip(Zs, got):
        want = cpu.evaluate(Z)
        assert g["status"] == want["status"]
        assert abs(g["score"] - want["score"]) < tol, (g["score"], want["score"])


def test_gpu_stage_on_base_plus_columns():
    """Rounds build the Stage on select5.BasePlusColumns (column list, not an array)."""
    from trilevel_v1.featgen import select5
    cfg, n = small_cfg()
    rng = np.random.default_rng(2)
    hidden = rng.normal(size=n)
    t, X = synth_teacher(n, cfg, seed=2, hidden=hidden)
    bp = select5.BasePlusColumns(X, ["x0", "x1", "x2", "x3"])
    bp.append(_z(n, 9, hidden), ["a", "b", "c"])
    g1 = stage_gpu.GpuStage(t, bp, bp.names, cfg, device="cpu", x_hashes=list(bp.hashes), log=lambda *a: None)
    g2 = stage_gpu.GpuStage(t, np.column_stack([X, _z(n, 9, hidden)]), bp.names, cfg, device="cpu",
                            log=lambda *a: None)
    assert g1.bp_hash == g2.bp_hash and g1.L_control == g2.L_control


def test_pool_uploaded_once_serves_later_rounds():
    """rounds_gpu uploads the pool codes once and scores later rounds (grown BASE+) from them."""
    from trilevel_v1.featgen import rounds6
    cfg, n = small_cfg()
    rng = np.random.default_rng(4)
    hidden = rng.normal(size=n)
    t, X = synth_teacher(n, cfg, seed=4, hidden=hidden, strength=1.5)
    Zs = [_z(n, s, hidden) for s in (1, 2, 3)]
    cpu1 = metric5.Stage(t, X, ["x0", "x1", "x2", "x3"], cfg, log=lambda *a: None)
    codes = [rounds6.fold_codes(cpu1, Z) for Z in Zs]
    g1 = stage_gpu.GpuStage(t, X, ["x0", "x1", "x2", "x3"], cfg, device="cpu", dtype=torch.float64,
                            log=lambda *a: None, f0="cpu")
    pool = stage_gpu.GpuPool(g1, codes)
    X2 = np.column_stack([X, Zs[0]])
    names2 = ["x0", "x1", "x2", "x3", "a", "b", "c"]
    cpu2 = metric5.Stage(t, X2, names2, cfg, log=lambda *a: None)
    g2 = stage_gpu.GpuStage(t, X2, names2, cfg, device="cpu", dtype=torch.float64, log=lambda *a: None, f0="cpu")
    mat = {"base_seed": 37, "generation": 1, "generator": "round2"}
    cpu2.set_shifts(mat)
    g2.set_shifts(mat)
    got = g2.score_pool(pool, [2, 1])
    assert abs(got[0]["score"] - cpu2.evaluate(Zs[2])["score"]) < 1e-9
    assert abs(got[1]["score"] - cpu2.evaluate(Zs[1])["score"]) < 1e-9
