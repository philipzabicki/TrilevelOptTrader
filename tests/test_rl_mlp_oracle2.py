"""rl_mlp_oracle_v2: 50/50 weighting in batches, change windows (v1 construction), eligibility without origin filter."""
import numpy as np
import pytest

from trilevel_v1.rl import mlp_oracle2 as M


def _v1_windows(side, n, near=5):
    """The v1 construction of rl_mlp_oracle_v1 (Data.__init__)."""
    ch = np.flatnonzero(side[1:] != side[:-1]) + 1
    mark = np.zeros(n + 2 * near + 2, np.int64)
    np.add.at(mark, ch - near + near, 1)
    np.add.at(mark, ch + near + 1 + near, -1)
    cover = np.cumsum(mark)[near:near + n] > 0
    return cover[1:n]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_weighted_batches_equal_direct_5050(seed):
    rng = np.random.default_rng(seed)
    N = 10_007
    near = rng.random(N) < 0.013
    ce = rng.gamma(2.0, 0.6, N)
    direct = 0.5 * ce[near].mean() + 0.5 * ce[~near].mean()
    w = M.group_weights(near).astype(np.float64)
    assert np.isclose((w * ce).mean(), direct, rtol=1e-6, atol=0)
    for B in (256, 1024):
        perm = rng.permutation(N)
        tot = 0.0
        for k in range(0, N, B):
            pos = perm[k:k + B]
            tot += (w[pos] * ce[pos]).mean() * len(pos)        # per-batch mean, re-weighted by the batch size
        assert np.isclose(tot / N, direct, rtol=1e-6, atol=0)
        # a single batch can have a different group mix: its plain mean differs, the set-level 50/50 holds
    assert np.isclose(w[near].sum() / N, 0.5, rtol=1e-6) and np.isclose(w[~near].sum() / N, 0.5, rtol=1e-6)


def test_group_weights_need_both_groups():
    with pytest.raises(RuntimeError):
        M.group_weights(np.zeros(10, bool))


def test_change_windows_match_v1_and_union():
    rng = np.random.default_rng(5)
    n = 5000
    side = np.zeros(n, np.int8)
    for a in sorted(rng.choice(n, 60, replace=False)):
        side[a:] = rng.choice([-1, 0, 1])
    side[100:103] = [1, -1, 1]                                   # overlapping windows
    assert np.array_equal(M.change_windows(side, n), _v1_windows(side, n))
    w = M.change_windows(side, n)
    # row t near <-> |label minute t + 1 - change minute| <= 5
    ch = np.flatnonzero(side[1:] != side[:-1]) + 1
    lab = np.arange(n - 1) + 1
    ref = (np.abs(lab[:, None] - ch[None, :]) <= 5).any(1)
    assert np.array_equal(w, ref)


def test_no_origin_filter_in_module():
    src = open(M.__file__, encoding="utf-8").read()
    elig = [ln for ln in src.splitlines() if "self.elig =" in ln]
    assert elig == ["        self.elig = (t >= WARM) & (t <= n - 2)"]
