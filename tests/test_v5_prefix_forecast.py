"""Tests of the trial "v5 with the correction learned on forecasts of earlier minutes" (featgen/v5pf.py,
featgen/v5pf_run.py; config configs/v5_prefix_forecast_v1.json). Synthetic data only."""
from __future__ import annotations

import numpy as np
import pytest

from trilevel_v1.featgen import mch, select5, v5pf, v5pf_run


@pytest.fixture(scope="module")
def synth():
    rng = np.random.default_rng(5)
    n, kx = 12_000, 4
    X = rng.standard_normal((n, kx))
    X[rng.random((n, kx)) < 0.01] = np.nan
    logits = np.column_stack([np.zeros(n), 0.8 * np.nan_to_num(X[:, 0]), -0.6 * np.nan_to_num(X[:, 1])])
    p = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    q = 0.7 * p + 0.3 * rng.dirichlet(np.ones(3), n)
    train = np.sort(rng.choice(9000, 8192, replace=False))
    a, b = 9000, 12000
    val = np.sort(rng.choice(np.arange(a, b), 2048, replace=False))
    fold = {"fold": 1, "a": a, "b": b, "n_val": b - a, "train": train, "val": val}
    cfg = select5.load_config()
    z = np.where(rng.standard_normal(n).cumsum() > 0, 1.0, -1.0)
    return {"X": X, "q": q, "fold": fold, "cfg": cfg, "z": z, "xh": [str(j) for j in range(kx)]}


def test_groups_sorted_equal():
    tr = np.random.default_rng(1).permutation(np.arange(0, 80, 2))
    G = v5pf.groups(tr)
    assert [g.size for g in G] == [10] * 4
    assert all(G[i].max() < G[i + 1].min() for i in range(3))
    with pytest.raises(ValueError):
        v5pf.groups(np.arange(10))


def test_full_path_equals_existing_v5(synth):
    s = synth
    f, cfg = s["fold"], s["cfg"]
    shifts = [400, 1300, 2500]
    old = mch.V5Fold(s["X"], ["c0", "c1", "c2", "c3"], s["xh"], s["q"], f, shifts, cfg, "t", None)
    base = v5pf.BaseFold(s["X"], s["xh"], s["q"], f, cfg["reference"], "t", "tk", None)
    new = v5pf.PathFold(s["X"], base, "full", s["q"], s["q"][f["val"]], f, shifts, cfg["correction"])
    Z = s["z"][:, None]
    r0, r1 = old.eval(Z), new.eval(Z)
    assert r0["res"][0]["L"] == r1["res"][0]["L"]
    assert r0["res"][0]["L_control"] == r1["res"][0]["L_control"]
    assert np.array_equal(r0["res"][0]["g"], r1["res"][0]["g"])


def test_prefix_forecasts_do_not_see_later_targets(synth):
    s = synth
    f, cfg = s["fold"], s["cfg"]
    ref = v5pf.BaseFold(s["X"], s["xh"], s["q"], f, cfg["reference"], "a", "tk", None)
    q2 = s["q"].copy()
    q2[np.concatenate(ref.G[2:])] = 1.0 / 3.0
    alt = v5pf.BaseFold(s["X"], s["xh"], q2, f, cfg["reference"], "b", "tk", None)
    assert np.array_equal(ref.P[0], alt.P[0])
    assert not np.array_equal(ref.P[1], alt.P[1]) or not np.array_equal(ref.P[2], alt.P[2])
    for p in ref.diag["prefix"]:
        assert p["first_predicted_row"] > p["last_fit_row"]


def test_paths_share_validation_base_and_rows(synth, tmp_path):
    s = synth
    f, cfg = s["fold"], s["cfg"]
    base = v5pf.BaseFold(s["X"], s["xh"], s["q"], f, cfg["reference"], "c", "tk", tmp_path)
    pfs = {p: v5pf.PathFold(s["X"], base, p, s["q"], s["q"][f["val"]], f, [400, 1300, 2500], cfg["correction"])
           for p in v5pf.PATHS}
    assert len({v5pf._hb(pf.f["F0_v"]) for pf in pfs.values()}) == 1
    assert pfs["ctl6144"].rows_hash == pfs["prefix"].rows_hash
    assert pfs["full"].f["train"].size == 8192 and pfs["prefix"].f["train"].size == 6144
    assert np.array_equal(pfs["ctl6144"].f["F0_tr"], base.Fs[2048:])
    # cache: a resume reproduces the base forecasts and the evaluation bitwise
    again = v5pf.BaseFold(s["X"], s["xh"], s["q"], f, cfg["reference"], "c", "tk", tmp_path)
    assert again.cached and all(np.array_equal(a, b) for a, b in zip(base.P, again.P))
    pf2 = v5pf.PathFold(s["X"], again, "prefix", s["q"], s["q"][f["val"]], f, [400, 1300, 2500], cfg["correction"])
    Z = s["z"][:, None]
    assert pfs["prefix"].eval(Z)["res"][0]["L"] == pf2.eval(Z)["res"][0]["L"]


def test_unit_table_and_bootstrap():
    def unit(real, scores):
        recs = []
        for (sc, fn, p), v in scores.items():
            recs.append({"scenario": sc, "feature": fn, "path": p, "native": {"score": v, "raw": v, "penalty": 0.0},
                         "folds": [{"z_splits": 1}]})
        return {"real": real, "records": recs}
    us = []
    for r in range(4):
        sc = {}
        for p in v5pf.PATHS:
            sc[("Ps", "sig", p)] = 0.01 if (p == "prefix" or r % 2) else -0.01
            sc[("Ps", "ctl", p)] = 0.0 if r != 3 else (0.01 if p == "prefix" else -0.02)
        us.append(unit(r, sc))
    rows = v5pf_run.unit_table(us)
    w = {(r["real"], r["path"]): r["w"] for r in rows}
    assert w[(0, "full")] == 0.0 and w[(0, "prefix")] == 1.0 and w[(3, "prefix")] == 0.5
    pb = v5pf_run.PairBoot(4, 2000, {"rule": "t"})
    lo, hi = pb.ci([1, 1, 1, 1])
    assert lo == hi == 1.0


def test_config_frozen_values():
    cfg = v5pf_run.load_config()
    assert cfg["known_answer"]["process"]["realizations"] == 96
    assert [s["id"] for s in cfg["known_answer"]["scenarios"]] == ["N", "Pw", "Ps", "Rs"]
    assert cfg["known_answer"]["process"]["rule"] != "mchoice-proc-1.0"
    assert v5pf_run.process_material("v5pf-proc-1.0", "a", 0, "sig") != \
        v5pf_run.process_material("v5pf-proc-1.0", "b", 0, "sig")
