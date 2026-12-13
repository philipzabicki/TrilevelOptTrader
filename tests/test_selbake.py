"""Feature selector bake-off helpers (src/trilevel_v1/featgen/selbake.py, selbake_real.py)."""
import numpy as np

from trilevel_v1.featgen import selbake, selbake_real


def test_day_permutation_keeps_prefix_tail_and_whole_days():
    n, start, chunk = 10_000, 1_234, 1_440
    p = selbake.day_permutation(n, start, {"t": 1}, chunk)
    assert sorted(p.tolist()) == list(range(n))
    assert np.array_equal(p[:start], np.arange(start))
    m = (n - start) // chunk
    tail = start + m * chunk
    assert np.array_equal(p[tail:], np.arange(tail, n))
    blocks = p[start:tail].reshape(m, chunk)
    assert np.all(np.diff(blocks, axis=1) == 1)                 # each chunk stays a whole day, in order
    assert np.all((blocks[:, 0] - start) % chunk == 0)
    assert not np.array_equal(p, np.arange(n))
    assert np.array_equal(p, selbake.day_permutation(n, start, {"t": 1}, chunk))       # deterministic
    assert not np.array_equal(p, selbake.day_permutation(n, start, {"t": 2}, chunk))


def test_gate_decision():
    nulls = [0.0001 * i for i in range(16)]
    assert not selbake.gate_decision(0.0, nulls, 0.95)["pass"]
    assert not selbake.gate_decision(0.0012, nulls, 0.95)["pass"]
    assert selbake.gate_decision(0.01, nulls, 0.95)["pass"]
    assert not selbake.gate_decision(0.01, [float("nan")], 0.95)["pass"]


def _toy(n=8_000, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    S = rng.normal(size=n)
    u = X[:, 0] + 1.5 * S
    z = np.stack([np.zeros(n), u, -u], 1)
    q = np.exp(z - z.max(1, keepdims=True))
    q /= q.sum(1, keepdims=True)
    return X, S, q


def test_shadow_selection_keeps_signal_and_drops_noise():
    X, S, q = _toy()
    rng = np.random.default_rng(1)
    folds = [{"fold": 1, "train": np.arange(0, 5_000), "val": np.arange(5_000, 8_000)}]
    params = {"rounds": 30, "depth": 3, "bins": 32, "learning_rate": 0.2, "lambda": 1.0, "min_rows_leaf": 100,
              "max_step": 1.0, "init_pseudocount": 0.5}
    cands = [{"name": "signal", "Z": S[:, None]}, {"name": "noise", "Z": rng.normal(size=(8_000, 1))}]
    r = selbake.shadow_selection(q, lambda _r: folds, X, cands, params, repeats=2, need=2, start=0,
                                 material={"t": "toy"}, chunk=100, shadows=2, log=lambda *a: None)
    assert r["final"] == [0]


def test_referee_sees_signal():
    X, S, q = _toy(6_000)
    p = dict(selbake_real.load_config()["real"]["referee_lightgbm"], max_rounds=40, num_threads=1)
    tr, es, ev = np.arange(0, 4_000), np.arange(4_000, 5_000), np.arange(5_000, 6_000)
    base = selbake_real.referee_fit(X, q, tr, es, ev, p)
    full = selbake_real.referee_fit(np.column_stack([X, S]), q, tr, es, ev, p)
    assert full["L_ev"] < base["L_ev"]
