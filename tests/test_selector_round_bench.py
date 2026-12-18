"""Shortlisting must preserve pool order on ties and reuse the original columns."""
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.bench_selector_round import screen_pool
from trilevel_v1.featgen import rounds6


@pytest.mark.parametrize("workers", [1, 3])
def test_screen_reuses_leaders(monkeypatch, workers):
    seen = []

    def generate(_, value):
        seen.append(value)
        return SimpleNamespace(run=lambda cols: np.array([[value]], dtype=float))

    monkeypatch.setattr(rounds6.gen3, "make", generate)
    monkeypatch.setattr(rounds6, "fold_codes", lambda stage, z: [(z, None)])
    monkeypatch.setattr(rounds6, "fold_from_codes", lambda stage, i, z, _: z[0, 0])
    screen = SimpleNamespace(assemble=lambda parts: {"score": parts[0]})
    full = SimpleNamespace(folds=[{}], assemble=lambda parts: {"score": -parts[0]})
    pool = [{"key": str(i), "family": "test", "params": v} for i, v in enumerate([1, 3, 3, 4])]
    with ThreadPoolExecutor(workers) as executor:
        _, keys, scores = screen_pool(screen, full, {}, executor, workers, pool, 2)
    assert sorted(seen) == [1, 3, 3, 4]
    assert keys == ["3", "1"]
    assert scores == {"3": -4, "1": -3}


@pytest.mark.parametrize("keys,limit", [([], 1), (["a"], 0), (["a"], 2), (["a", "a"], 1)])
def test_invalid_pool(keys, limit):
    with pytest.raises(ValueError):
        screen_pool(None, None, {}, None, 1, [{"key": key} for key in keys], limit)
