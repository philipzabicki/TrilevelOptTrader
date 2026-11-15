"""Rule-witness gain trial (instruction TRILEVELOPTTRADER_PROBA_METRYKI_NA_72_KONFIGURACJACH.md): the port reproduces
the delivered prototype, the market adapter, zero blocks, shifts, aggregation, shared vs separate evaluation and
resume. Synthetic data only (the market run is checked by the driver itself: costs.json / checks.json)."""
from __future__ import annotations

import json

import numpy as np
import pytest

from trilevel_v1.featgen import mcmp, rwg, rwg_adapter, rwg_real, rwg_ref


# ------------------------------------------------------------------------------------------------ reference
def test_port_reproduces_reference_prototype():
    r = rwg_ref.compare(log=lambda *a: None)
    assert r["n_cases"] == 111                                  # 13 cases x 2 regimes x 3 seeds + 11 cases x 3 seeds
    assert not r["rule_or_h_mismatches"]
    assert max(r["max_abs_diff"].values()) <= 1e-12
    by = {(c["suite"], c["regime"], c["seed"], c["case"]): c for c in r["cases"]}
    assert by[("repo", "iid", 37, "signal")]["port_score"] > 0.02          # known signal
    assert abs(by[("repo", "iid", 37, "noise")]["port_score"]) < 1e-3      # noise
    assert by[("repo", "iid", 37, "t_flip")]["port_score"] < -0.1          # dependence reversed on validation
    assert by[("repo", "iid", 37, "pair")]["port_rule"]["kind"] == "zz"    # signal visible only in a pair of columns
    assert abs(by[("repo", "iid", 37, "pair_single")]["port_score"]) < 5e-3


def test_reference_files_are_the_delivered_archive():
    assert set(rwg_ref.check_files()) == set(rwg_ref.FILE_SHA256)


# ------------------------------------------------------------------------------------------------ adapter
def test_adapter_scaling_missing_and_constants():
    rng = np.random.default_rng(1)
    n = 400
    x = rng.standard_normal(n) * 3 + 5
    miss = x.copy()
    miss[::7] = np.nan
    zero_iqr = np.zeros(n)
    zero_iqr[:40] = 2.0                                          # IQR 0, std > 0
    const = np.full(n, 4.0)
    empty = np.full(n, np.nan)
    dow = np.arange(n) % 3
    R = np.column_stack([x, miss, zero_iqr, const, empty, dow])
    names = ["x", "miss", "zero_iqr", "const", "empty", "day_of_week"]
    a = rwg_adapter.Adapter(R, names)
    assert a.names == ["x", "miss", "miss#miss", "zero_iqr", "day_of_week#=0", "day_of_week#=1", "day_of_week#=2"]
    assert a.stats == {"raw": 6, "empty_train": 1, "constant_dropped": 1, "indicators": 1, "zero_iqr": 2}   # zero_iqr + const
    E = a.transform(R)
    q1, q3 = np.quantile(x, [0.25, 0.75])
    assert np.allclose(E[:, 0], (x - np.median(x)) / (q3 - q1))
    assert np.all(E[::7, 1] == 0.0) and np.all(E[::7, 2] == 1.0) and E[1, 2] == 0.0
    assert np.allclose(E[:, 3], zero_iqr / np.std(zero_iqr))     # median 0, scale = population std
    assert E[:, 4:].sum(axis=1).tolist() == [1.0] * n
    # new missing values (no indicator): coded 0 = discovery median, counted; unseen level -> zeros
    R2 = R.copy()
    R2[0, 0] = np.nan
    R2[1, 5] = 9
    R2[2, 4] = 1.0                                               # a later value of the empty column is ignored
    E2 = a.transform(R2)
    assert E2[0, 0] == 0.0 and a.new_missing(R2) == 1 and E2[1, 4:].sum() == 0.0 and E2.shape == E.shape
    # the same column gets the same treatment as X and as Z
    b = rwg_adapter.Adapter(R[:, [1]], ["miss"], ())
    assert np.array_equal(b.transform(R2[:, [1]]), E2[:, 1:3])


def _toy(seed=3, n=6000, p=6, flip=False):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p))
    s = rng.standard_normal(n)
    sg = np.where(np.arange(n) >= 4000, -1.0, 1.0) if flip else 1.0
    u = 0.6 * X[:, 0] + 0.9 * sg * s
    z = np.stack([np.zeros(n), u, -u], 1)
    q = np.exp(z - z.max(1, keepdims=True))
    q /= q.sum(1, keepdims=True)
    return X, s, q


class _Src:
    """Minimal source of a Trial: two 'teachers' (different targets), two contexts, three folds."""
    categorical = ()
    warmup = 0

    def __init__(self):
        self.Xf, self.s, q1 = _toy(5)
        u = -0.4 * self.Xf[:, 1] + 0.7 * self.s                 # second teacher: other target, same new signal
        z = np.stack([np.zeros_like(u), u, -u], 1)
        q2 = np.exp(z - z.max(1, keepdims=True))
        self.qs = {"t1": q1, "t2": q2 / q2.sum(1, keepdims=True)}
        self.n = len(self.Xf)

    def X(self, sid, cx):
        k = {"c3": 3, "c6": 6}[cx]
        return self.Xf[:, :k].copy(), [f"x{i}" for i in range(k)]

    def q(self, sid):
        return self.qs[sid]

    def folds(self, sid, seed, size):
        rng = np.random.default_rng([seed, int(sid[1])])
        out = []
        for k, (a, b) in enumerate([(3000, 4000), (4000, 5000), (5000, 6000)], 1):
            out.append({"fold": k, "a": a, "b": b, "n_val": b - a,
                        "train": np.sort(rng.choice(a, 1024, replace=False)),
                        "val": np.sort(a + rng.choice(b - a, 256, replace=False))})
        return out

    def shifts(self, sid, cx):
        return {1: [200, 500, 800], 2: [150, 450, 850], 3: [300, 600, 900]}

    def block_ids(self):
        return [(s, c) for s in ("t1", "t2") for c in ("c3", "c6")]


def _items(src):
    rng = np.random.default_rng(11)
    Z = {"signal": src.s[:, None], "noise": rng.standard_normal((src.n, 4)),
         "wide": np.column_stack([src.s, rng.standard_normal((src.n, 5))]), "const": np.full((src.n, 2), 3.0),
         "empty": np.empty((src.n, 0))}
    return [{"id": k, "family": "T", "kind": "pool",
             "z": (lambda blk, fc, k=k: (Z[k], [f"{k}{i}" for i in range(Z[k].shape[1])]))} for k in Z]


PLAN = {"controls": {"repr_picks": {}}}


def test_zero_blocks_signal_and_no_constant_times_x(tmp_path):
    src = _Src()
    tr = rwg_real.Trial(src, tmp_path, PLAN, log=lambda *a: None)
    tr.run("main", _items(src), (37, "main"))
    R = {(r["teacher"], r["context"], r["config"]): r for r in rwg_real.bank_read(tmp_path, "main")}
    assert len(R) == 20
    for b in src.block_ids():
        assert R[(*b, "empty")]["status"] == "EMPTY_Z" and R[(*b, "empty")]["G"] == [0.0] * 4
        assert R[(*b, "const")]["status"] == "NO_TRAIN_VARIATION" and R[(*b, "const")]["score"] == 0.0
        assert R[(*b, "signal")]["score"] > 0.01                                # the known new signal
        assert abs(R[(*b, "noise")]["score"]) < R[(*b, "signal")]["score"] / 3
        assert all(f["rule"]["kind"] == "z" for f in R[(*b, "signal")]["folds"])
    # a constant column next to a varying one is never part of the rule
    Zc = np.column_stack([np.full(src.n, 2.0), src.s])
    fc = tr.block("t1", "c3", (37, "main"))["folds"][0]
    r = fc.eval(Zc, ["const", "s"])
    assert r["z_encoded"] == 1 and r["rule"]["z_names"] == ["s"]
    assert r["g_sum"] == fc.eval(src.s[:, None], ["s"])["g_sum"]


def test_shift_is_a_roll_of_z_inside_the_validation_block():
    src = _Src()
    X, names = src.X("t1", "c6")
    f = src.folds("t1", 37, "main")[0]
    fc = rwg_real.FoldCtx(X, names, src.q("t1"), f, [200, 500, 800], ())
    Z = src.s[:, None]
    r = fc.eval(Z, ["s"])
    for j, d in enumerate([200, 500, 800], 1):
        Zr = Z.copy()
        Zr[f["a"]:f["b"]] = np.roll(Z[f["a"]:f["b"]], d, axis=0)   # the whole block rolled, then rows taken
        assert np.array_equal(Zr[fc.c], Z[mcmp.shifted_rows(fc.c, f["a"], f["n_val"], d)])
        # thresholds / amplitude / m / h frozen: the shifted value equals an evaluation whose validation Z is rolled
        # while the discovery / estimation rows are untouched
        rs = fc.eval(Zr, ["s"])
        assert rs["rule"] == r["rule"] and rs["amp"] == r["amp"]
        assert rs["g_sum"][0] == r["g_sum"][j]
    assert r["g_mean"][0] > 0.05 and max(r["g_mean"][1:]) < 0          # a shifted true signal is only a cost


def test_reversed_dependence_is_negative():
    X, s, q = _toy(9, flip=True)
    f = {"fold": 1, "a": 4000, "b": 6000, "n_val": 2000, "train": np.arange(0, 4000, 2), "val": np.arange(4000, 6000, 4)}
    fc = rwg_real.FoldCtx(X, [f"x{i}" for i in range(6)], q, f, [300, 900, 1500], ())
    assert fc.eval(s[:, None], ["s"])["g_mean"][0] < -0.01


def test_split_rows_and_combine():
    r = rwg_real.split_rows(np.arange(8192)[::-1], np.arange(9000, 11048))
    assert (r["a"].size, r["b"].size, r["c"].size) == (4096, 4096, 2048) and r["a"].max() < r["b"].min()
    r = rwg_real.split_rows(np.arange(32768), np.arange(8192))
    assert (r["a"].size, r["b"].size) == (16384, 16384)
    assert rwg_real.split_rows(np.arange(10), np.arange(3))["b"].size == 4      # odd rest: last row dropped
    per = [{"status": "OK", "n": 10, "g_sum": [1.0, 0.5, -0.2, 0.0]},
           {"status": "OK", "n": 30, "g_sum": [-0.2, -0.9, 0.6, 0.0]}]
    c = rwg.combine(per)
    assert np.allclose(c["G"], [0.02, -0.01, 0.01, 0.0]) and np.isclose(c["score"], 0.01) and c["n_eval"] == 40
    # not the mean of per-fold penalised values: the subtraction is applied once, after the aggregation
    assert not np.isclose(c["score"], (10 * (0.1 - 0.05) + 30 * (-0.2 / 30 - 0.02)) / 40)
    neg = rwg.combine([{"status": "OK", "n": 5, "g_sum": [-1.0, -2.0, -3.0, -4.0]}])
    assert neg["score"] == -0.2 and neg["penalty"] == 0.0                       # negative results are kept


def test_shared_resume_and_separate_evaluation_agree(tmp_path):
    src = _Src()
    items = _items(src)
    tr = rwg_real.Trial(src, tmp_path / "a", PLAN, log=lambda *a: None)
    with pytest.raises(KeyboardInterrupt):
        tr.run("main", items, (37, "main"), stop_after=6)
    with open(rwg_real.bank_path(tmp_path / "a", "main"), "a", encoding="utf-8") as fh:
        fh.write('{"teacher": "t1", "context": "c3", "config"')              # a line cut by the interruption
    assert 6 <= len(rwg_real.bank_done(tmp_path / "a", "main")) < 20
    first = (tmp_path / "a" / "bank" / "main.jsonl").read_text().splitlines()[:6]
    tr2 = rwg_real.Trial(src, tmp_path / "a", PLAN, log=lambda *a: None)       # fresh caches
    tr2.run("main", items, (37, "main"))
    lines = (tmp_path / "a" / "bank" / "main.jsonl").read_text().splitlines()
    assert lines[:6] == first                                                 # finished lines are not recomputed
    got = {(r["teacher"], r["context"], r["config"]): r for r in rwg_real.bank_read(tmp_path / "a", "main")}
    assert len(got) == 20
    for (sid, cx, k), r in got.items():                                        # one evaluation, nothing shared
        solo = rwg_real.Trial(_Src(), tmp_path / "solo", PLAN, log=lambda *a: None)
        it = next(i for i in _items(solo.src) if i["id"] == k)
        s = solo.eval_item(solo.block(sid, cx, (37, "main")), it, "main")
        assert s["G"] == r["G"] and s["score"] == r["score"]
        assert [f["g_sum"] for f in s["folds"]] == [f["g_sum"] for f in r["folds"]]
    # another sample gives other minutes, hence another value
    tr2.run("seed38", items[:1], (38, "main"))
    alt = rwg_real.bank_read(tmp_path / "a", "seed38")
    assert alt[0]["G"] != got[(alt[0]["teacher"], alt[0]["context"], "signal")]["G"]


def test_noise_blocks_are_deterministic_nested_and_scaled():
    a = rwg_real.noise_block("arday", 3, 20000, 6)
    assert np.array_equal(a, rwg_real.noise_block("arday", 3, 20000, 6))
    assert not np.array_equal(a, rwg_real.noise_block("arday", 4, 20000, 6))
    i = rwg_real.noise_block("iid", 0, 50000, 4)
    assert abs(i.std() - 1) < 0.02 and abs(np.corrcoef(i[1:, 0], i[:-1, 0])[0, 1]) < 0.02
    r = rwg_real.noise_block("ar98", 0, 50000, 4)
    assert abs(np.corrcoef(r[1:, 0], r[:-1, 0])[0, 1] - 0.98) < 0.01 and abs(r.std() - 1) < 0.1
    p1 = rwg_real.repr_picks(["b", "a", "c", "d"], [0, 1, 2, 3], 4)
    assert p1 == rwg_real.repr_picks(["b", "a", "c", "d"], [0, 1, 2, 3], 4) and all(len(set(p)) == 3 for p in p1)


def test_config_scope_and_frozen_plan_inputs():
    cfg = rwg_real.load_config()
    assert cfg["frozen_before_results"] and cfg["repair_seed"] == 37
    assert cfg["teachers"] == ["f0.25_h0__tau0.001__W15__tev2", "funl_h0__tau0.001__W15__tev2"]
    assert cfg["source_plan"]["expected_pool"] == {"MA": 24, "ADX": 24, "RP": 24}
    assert cfg["variants"]["main"] == {"seed": 37, "size": "main", "scope": "all"}
    assert json.dumps(cfg).count("TPE") == 1                                   # only in the scope statement
    c = cfg["method"]["constants"]
    assert (c["ridge_rel"], c["amp_max"], c["pi_eps"], c["bins"], c["bin_prior"], c["x_interactions"]) == \
        (rwg.RIDGE, rwg.AMP_MAX, rwg.PI_EPS, rwg.N_BINS, rwg.BIN_PRIOR, rwg.TOP_XX)
