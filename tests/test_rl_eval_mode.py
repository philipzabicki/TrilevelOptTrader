"""Evaluation-mode diagnosis (trilevel_v1.rl.eval_mode): 4 h windows with the tail rule, seeded uniforms, and the
inverse-CDF draw from masked categoricals (never a masked element, right frequencies)."""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from trilevel_v1.rl import eval_mode as EM  # noqa: E402
from trilevel_v1.rl.train import FactoredMaskedCategorical  # noqa: E402


def test_windows_cover_segment_with_tail():
    seg = {"name": "s", "start": "2026-05-01T00:00:00+00:00", "end": "2026-05-01T09:30:00+00:00", "days": 9.5 / 24}
    w = EM.windows(seg, 4)
    assert [x["steps"] for x in w] == [240, 240, 90]
    assert [x["offset"] for x in w] == [0, 240, 480]
    assert w[-1]["end"] == seg["end"] and abs(sum(x["days"] for x in w) - seg["days"]) < 1e-12


def test_windows_whole_days():
    seg = {"name": "s", "start": "2026-06-01T00:00:00+00:00", "end": "2026-07-01T00:00:00+00:00", "days": 30.0}
    w = EM.windows(seg, 4)
    assert len(w) == 180 and all(x["steps"] == 240 for x in w)


def test_uniforms_seeded():
    a, b = EM.uniforms(3, 1, 0, 50), EM.uniforms(3, 1, 0, 50)
    assert np.array_equal(a, b) and not np.array_equal(a, EM.uniforms(4, 1, 0, 50))
    assert a.shape == (50, 4) and (a >= 0).all() and (a < 1).all()


def test_icdf_masks_and_frequencies():
    g = torch.Generator().manual_seed(0)
    n = 200_000
    lg = torch.tensor([[0.3, -1.0, 2.0, 0.5]]).repeat(n, 1)
    mk = torch.tensor([[True, False, True, True]]).repeat(n, 1)
    ll = torch.tensor([[1.0, 0.0]]).repeat(n, 1)
    lm = torch.ones(n, 2, dtype=torch.bool)
    d = FactoredMaskedCategorical(lg, mk, ll, lm)
    u = torch.rand(n, 4, generator=g, dtype=torch.float64)
    a = EM.icdf(d, u)
    assert not (a[:, 0] == 1).any()
    p = torch.softmax(torch.tensor([0.3, -1e9, 2.0, 0.5]), 0)
    f = torch.bincount(a[:, 0], minlength=4).double() / n
    assert torch.allclose(f, p.double(), atol=4e-3)
    edge = EM.icdf(d, torch.full((n, 4), 1 - 1e-17, dtype=torch.float64))
    assert (edge[:, 0] == 3).all()
