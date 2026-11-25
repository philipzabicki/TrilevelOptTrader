"""Second meta-reward pilot driver (trilevel_v1.rl.meta_reward_v2): classification rule, MIX stratification, transfer
task list, and the static check that the meta update uses only the meta-gradient (no DeltaE term after init)."""
from __future__ import annotations

import inspect

import numpy as np
import pytest

pytest.importorskip("torch")
from trilevel_v1.rl import meta_reward_v2 as MR  # noqa: E402


def test_classify_thresholds():
    r = np.array([0.02, 0.01, 0.0099, -0.0099, -0.01, -0.03, 0.0])
    assert MR.classify(r, 0.01).tolist() == [0, 0, 2, 2, 1, 1, 2]


def test_mix_starts_balanced(monkeypatch):
    p = MR.Pool.__new__(MR.Pool)
    p.name, p.per, p.rpo = "mix", 256, {"start_seed": 9001}
    p.cand = [{g: np.arange(10) + 100 * m + 1000 * gi for gi, g in enumerate(MR.GROUPS)} for m in range(4)]
    for k in range(3):
        for ri in range(2):
            st = p.starts(k, 101 + ri, ri)
            assert [x.size for x in st] == [256] * 4
            for m, x in enumerate(st):
                cnt = [int(((x // 1000) == gi).sum()) for gi in range(3)]
                assert sum(cnt) == 256 and sorted(cnt) == [85, 85, 86]
                assert cnt[(k + ri) % 3] == 86
                assert all(((x % 1000) // 100) == m)


def test_transfer_tasks():
    t = MR.transfer_tasks()
    assert len(t) == 24 and len(set(t)) == 24
    assert not any(m in ("delta_usd", "log_return") and b in ("feb", "apr") for m, b, _ in t)
    assert MR.tdir("delta_usd", "feb", 37).parts[-4:] == ("s00_budget_v1", "runs", "s00", "feb_s37")


def test_meta_v2_uses_only_meta_gradient():
    src = inspect.getsource(MR.Meta.run)
    assert "M.meta_gradient(" in src and "p.grad = -x" in src
    assert "delta_usd\"] -" not in src and "mse" not in src.lower() and "** 2).mean()" not in src
