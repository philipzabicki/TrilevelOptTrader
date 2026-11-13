"""Soft teacher family soft_oracle_family_v1 (docs/soft_oracle_family_contract.md): grid, identifiers and keys,
parameters reaching the kernel, independent enumeration at non-central tau, W semantics, metadata invariance,
alignment, cache / resume, reuse, loader contract and horizon guard, legacy feature-generator boundary.

Synthetic periods for the mechanics; the real-data checks run only when the local family export exists."""
from __future__ import annotations

import copy
import json
import types
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from trilevel_v1.market import horizon
from trilevel_v1.target_eng import costs_v1 as CV
from trilevel_v1.target_eng import family as F
from trilevel_v1.target_eng import joint_shift as JS
from trilevel_v1.target_eng import run as R
from trilevel_v1.target_eng import shift_profiles as SP
from trilevel_v1.target_eng import soft_labels as SL
from trilevel_v1.target_eng import soft_targets as ST

from test_target_engineering_joint import FAM_A, FAM_B, brute_force
from test_target_engineering_soft_position import BASE_TRADES, NS_MIN, mk_market, trades

ROOT = Path(__file__).resolve().parents[1]


def cfg0():
    return F.load_config()


# ------------------------------------------------------------------------------------------------ grid
def test_grid_is_exact_cartesian_product_without_control_and_w0():
    cfg = cfg0()
    dec = F.validate_family(cfg)
    cs = F.grid_configs(dec)
    assert len(cs) == 216
    combos = {(c["source_oracle_id"], c["tau_str"], c["W"]) for c in cs}
    assert combos == {(o, t, w) for o in F.SOURCES_24 for t in ("0.0003", "0.001", "0.003") for w in (5, 15, 30)}
    assert all(c["source_oracle_id"] != "f0_h0" for c in cs) and all(c["W"] > 0 for c in cs)
    assert all(c["d_min"] == -c["W"] and c["d_max"] == c["W"] for c in cs)
    for o in F.SOURCES_24:
        assert sum(c["source_oracle_id"] == o for c in cs) == 9
    g = cfg["decision_registry"]["grid"]
    assert g["tuned"] is False and g["selected_optimum"] is False
    assert g["provenance"] == "user_approved_planning_grid" and g["approved_on"] == "2026-11-13"


@pytest.mark.parametrize("mut", [
    lambda c: c["decision_registry"]["grid"]["tau_values"].append(0.01),
    lambda c: c["decision_registry"]["grid"].__setitem__("tau_values", [0.0003, 0.001]),
    lambda c: c["decision_registry"]["grid"].__setitem__("tau_values", ["0.0003", "0.001", "0.003"]),
    lambda c: c["decision_registry"]["grid"]["W_values"].insert(0, 0),
    lambda c: c["decision_registry"]["grid"].__setitem__("W_values", [5, 15, True]),
    lambda c: c["decision_registry"]["grid"].__setitem__("tuned", True),
    lambda c: c["decision_registry"]["grid"].__setitem__("selected_optimum", True),
    lambda c: c["sources"]["oracles"].append("f0_h0"),
    lambda c: c["sources"]["oracles"].pop(),
    lambda c: c["semantics"].__setitem__("funding_policy", "funding_boundary_never_avoided_v1"),
    lambda c: c["decision_registry"].__setitem__("default_target_kind", "hard"),
])
def test_family_refuses_any_other_grid(mut, tmp_path, capsys):
    c = copy.deepcopy(cfg0())
    mut(c)
    with pytest.raises((F.FamilyDecisionError, TypeError)):
        F.validate_family(c)
    p = tmp_path / "c.json"
    p.write_text(json.dumps(c), encoding="utf-8")
    assert F.main(["--plan", "--config", str(p)]) == 2
    assert "REFUSED" in capsys.readouterr().out


def test_check_product_detects_missing_and_duplicate():
    dec = F.validate_family(cfg0())
    cs = F.grid_configs(dec)
    with pytest.raises(F.FamilyDecisionError):
        F.check_product(cs[:-1], dec)
    with pytest.raises(F.FamilyDecisionError):
        F.check_product(cs[:-1] + [cs[0]], dec)


def test_single_point_guard_of_the_historical_cli_is_kept():
    te = R.load_config()
    assert R.validate_decisions(te)["tau"] == 0.001
    assert R.APPROVED_TAU["value"] == 0.001 and R.APPROVED_SHIFT == {"d_min": -15, "d_max": 15,
                                                                     "provenance": "user_planning_assumption"}


# ------------------------------------------------------------------------------------------------ ids / keys
def test_canonical_tau_and_ids_do_not_collide():
    assert ST.canon_tau(3e-4) == ST.canon_tau(0.00030) == "0.0003"
    assert ST.canon_tau(0.001) == "0.001" and ST.canon_tau(3e-3) == "0.003"
    assert ST.canon_tau(0.0003) != ST.canon_tau(0.00030000000000000003)
    for bad in (True, "0.001", None):
        with pytest.raises(TypeError):
            ST.canon_tau(bad)
    for bad in (0.0, -1e-3, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            ST.canon_tau(bad)
    cs = F.grid_configs(F.validate_family(cfg0()))
    ids = [c["soft_teacher_id"] for c in cs]
    assert len(set(ids)) == 216
    for c in cs:
        p = ST.parse_id(c["soft_teacher_id"])
        assert (p["source_oracle_id"], p["tau"], p["W"], p["semantics"]) == (
            c["source_oracle_id"], c["tau_str"], c["W"], ST.SEMANTICS)
    assert ST.soft_teacher_id("f1_h30", 0.001, 5) != ST.soft_teacher_id("f1_h3", 0.001, 5)


@pytest.fixture(scope="module")
def syn():
    m = mk_market(gap=(12, 13))
    L = int(horizon(m).L)
    ca = CV.build_cost_arrays(m, L)
    return m, L, ca, trades(BASE_TRADES)


def _src(tr, sha="a" * 64, f=0.25, h_min=0):
    return {"source_oracle_id": "f0.25_h0", "sha256": sha, "teacher_code_key": "6216a67952f4dea9", "status": "EXACT",
            "terminal": "mtm_v2", "trades": tr, "n_trades": int(len(tr)), "f": f, "h_min": h_min, "K": 3,
            "mode": "budget", "path": "x.parquet"}


def test_keys_separate_source_and_soft_dimensions(syn):
    m, L, ca, tr = syn
    rng = (int(ca.t_ns[0]), int(ca.t_ns[-1]) + NS_MIN)
    s = _src(tr)
    sk, _ = F.source_key(s, ca, rng)
    keys = set()
    for t in (3e-4, 1e-3, 3e-3):
        for W in (5, 15, 30):
            c = {"tau_str": ST.canon_tau(t), "W": W, "d_min": -W, "d_max": W}
            keys.add(F.content_key(sk, ca, c, rng, 30)[0])
    assert len(keys) == 9
    c = {"tau_str": "0.001", "W": 15, "d_min": -15, "d_max": 15}
    k_full = F.content_key(sk, ca, c, rng, 30)[0]
    rng2 = (rng[0], rng[1] - 60 * NS_MIN)
    sk2, _ = F.source_key(s, ca, rng2)
    assert F.content_key(sk2, ca, c, rng2, 30)[0] != k_full          # horizon enters the key
    # the source key does not depend on tau / W, the f / h_min metadata do not enter either key
    assert F.source_key(_src(tr, f=99.0, h_min=480), ca, rng)[0] == sk
    k, kf = F.content_key(sk, ca, c, rng, 30)
    assert kf["label_dependency_end"] == ST.ns_iso(rng[1]) and "f" not in kf and "h_min" not in kf


# ------------------------------------------------------------------------------------------------ export mechanics
def _ctx(ca, tmp_path, warm=30):
    cfg = copy.deepcopy(cfg0())
    cfg["run"] = {"root": str(tmp_path / "fam"), "family_id": "t"}
    rng = (int(ca.t_ns[0]), int(ca.t_ns[-1]) + NS_MIN)
    return types.SimpleNamespace(cfg=cfg, ca=ca, range_ns=rng, warm=warm)


def _srec(s, ca, rng):
    sk, skf = F.source_key(s, ca, rng)
    return {"source_key": sk, "source_key_fields": skf, "support_rows": [30, int(ca.L)], "replay_rel_check": 0.0}


def test_each_tau_and_w_reach_the_kernel(syn, tmp_path, monkeypatch):
    m, L, ca, tr = syn
    ctx = _ctx(ca, tmp_path)
    s = _src(tr)
    srec = _srec(s, ca, ctx.range_ns)
    seen = []
    real = JS.joint_inference

    def spy(ca_, tr_, dmin, dmax, tau, **k):
        seen.append((tau, dmin, dmax))
        return real(ca_, tr_, dmin, dmax, tau, **k)
    monkeypatch.setattr(F.JS, "joint_inference", spy)
    for t in (3e-4, 1e-3, 3e-3):
        for W in (5, 15, 30):
            c = {"source_oracle_id": "f0.25_h0", "tau": t, "tau_str": ST.canon_tau(t), "W": W, "d_min": -W,
                 "d_max": W, "soft_teacher_id": ST.soft_teacher_id("f0.25_h0", t, W)}
            res = F.export_one(ctx, s, srec, c, log=lambda *_: None)
            assert res["status"] == "COMPLETE"
            man = res["manifest"]
            assert man["family_dims"]["tau"] == t and man["family_dims"]["W"] == W and man["B"] == 2 * W + 1
    assert seen == [(t, -W, W) for t in (3e-4, 1e-3, 3e-3) for W in (5, 15, 30)]


@pytest.mark.parametrize("tau", [3e-4, 3e-3])
@pytest.mark.parametrize("fam_rows,n,d", [(FAM_A, 120, 3), (FAM_B, 80, 2)])
def test_enumeration_matches_joint_at_noncentral_tau(tau, fam_rows, n, d):
    m = mk_market(n=n, seed=11, settle_every=2)
    L = len(m) - 1
    ca = CV.build_cost_arrays(m, L)
    tr = trades(fam_rows)
    r = JS.joint_inference(ca, tr, -d, d, tau)
    bf = brute_force(m, L, tr, -d, d, tau)
    assert abs(r["logZ"] - bf["logZ"]) < 1e-8
    assert np.max(np.abs(r["rho"] - bf["rho"])) < 1e-9
    assert np.max(np.abs(r["q"] - bf["q"])) < 1e-9


def test_w0_is_the_source_one_hot_and_positive_w_need_not_reproduce_the_source():
    m = mk_market(n=120, seed=11, settle_every=2)
    L = len(m) - 1
    ca = CV.build_cost_arrays(m, L)
    tr = trades(FAM_A)
    r0 = JS.joint_inference(ca, tr, 0, 0, 3e-4)
    oh = np.eye(3)[SL.side_class(SP.side_after(tr, len(m))[1:L + 1])]
    assert np.array_equal(r0["q"], oh)
    r = JS.joint_inference(ca, tr, -3, 3, 3e-4)
    bf = brute_force(m, L, tr, -3, 3, 3e-4)
    best = bf["S"][np.argmax(bf["P"])]
    assert not np.array_equal(best, r["events"]["u"])                # the most probable schedule is not the source
    assert np.max(np.abs(r["q"] - oh)) > 0.5


def test_smaller_w_is_a_new_inference_not_a_cut_of_the_larger():
    m = mk_market(n=120, seed=11, settle_every=2)
    L = len(m) - 1
    ca = CV.build_cost_arrays(m, L)
    tr = trades(FAM_A)
    r4 = JS.joint_inference(ca, tr, -4, 4, 1e-3)
    r2 = JS.joint_inference(ca, tr, -2, 2, 1e-3)
    bf2 = brute_force(m, L, tr, -2, 2, 1e-3)
    assert np.max(np.abs(r2["rho"] - bf2["rho"])) < 1e-9 and np.max(np.abs(r2["q"] - bf2["q"])) < 1e-9
    cut = r4["rho"][:, 2:7]
    cut = cut / cut.sum(axis=1, keepdims=True)
    assert np.max(np.abs(cut - r2["rho"])) > 1e-3                    # truncating the W = 4 marginals is wrong


def test_kernel_takes_no_teacher_parameters_and_metadata_do_not_change_labels(syn, tmp_path):
    import inspect
    pars = set(inspect.signature(JS.joint_inference).parameters)
    assert not pars & {"f", "K", "h_min", "epsilon", "budget", "mask", "oracle"}
    m, L, ca, tr = syn
    out = []
    for f_, h in ((0.25, 0), (97.4, 480)):
        ctx = _ctx(ca, tmp_path / f"m{h}")
        s = _src(tr, f=f_, h_min=h)
        c = {"source_oracle_id": "f0.25_h0", "tau": 1e-3, "tau_str": "0.001", "W": 15, "d_min": -15, "d_max": 15,
             "soft_teacher_id": ST.soft_teacher_id("f0.25_h0", 1e-3, 15)}
        res = F.export_one(ctx, s, _srec(s, ca, ctx.range_ns), c, log=lambda *_: None)
        out.append(res)
    assert out[0]["content_key"] == out[1]["content_key"]
    assert out[0]["manifest"]["files"]["labels"]["sha256"] == out[1]["manifest"]["files"]["labels"]["sha256"]
    assert out[0]["manifest"]["files"]["event_marginals"]["sha256"] == out[1]["manifest"]["files"]["event_marginals"]["sha256"]


def test_alignment_rows_classes_dtype(syn, tmp_path):
    m, L, ca, tr = syn
    ctx = _ctx(ca, tmp_path)
    s = _src(tr)
    c = {"source_oracle_id": "f0.25_h0", "tau": 3e-3, "tau_str": "0.003", "W": 5, "d_min": -5, "d_max": 5,
         "soft_teacher_id": ST.soft_teacher_id("f0.25_h0", 3e-3, 5)}
    res = F.export_one(ctx, s, _srec(s, ca, ctx.range_ns), c, log=lambda *_: None)
    d = ROOT / res["dir"]
    lab = pl.read_parquet(d / "labels.parquet")
    assert lab.columns == ["row", "decision_ns", "label_minute_ns", "in_support", "q_flat", "q_long", "q_short"]
    assert lab.height == L and np.array_equal(lab["row"].to_numpy(), np.arange(L))
    assert np.array_equal(lab["label_minute_ns"].to_numpy(), lab["decision_ns"].to_numpy() + NS_MIN)
    assert np.array_equal(lab["decision_ns"].to_numpy(), ca.t_ns[:L])
    assert np.array_equal(lab["in_support"].to_numpy(), np.arange(L) >= 30)
    q = np.column_stack([lab[k].to_numpy() for k in ("q_flat", "q_long", "q_short")])
    assert q.dtype == np.float32 and np.abs(q.astype(np.float64).sum(axis=1) - 1).max() < 1e-6
    r = JS.joint_inference(ca, tr, -5, 5, 3e-3)
    assert np.array_equal(q, r["q"].astype(np.float32))                 # q[t] = position after the open of t + 1
    assert res["manifest"]["labels_alignment"]["classes"] == ["FLAT", "LONG", "SHORT"]


def test_cache_requires_manifest_key_and_hashes_and_resume_recomputes_only_damaged(syn, tmp_path):
    m, L, ca, tr = syn
    ctx = _ctx(ca, tmp_path)
    s = _src(tr)
    srec = _srec(s, ca, ctx.range_ns)
    cs = [{"source_oracle_id": "f0.25_h0", "tau": t, "tau_str": ST.canon_tau(t), "W": 5, "d_min": -5, "d_max": 5,
           "soft_teacher_id": ST.soft_teacher_id("f0.25_h0", t, 5)} for t in (3e-4, 1e-3)]
    r1 = [F.export_one(ctx, s, srec, c, log=lambda *_: None) for c in cs]
    assert all(not x["cached"] for x in r1)
    r2 = [F.export_one(ctx, s, srec, c, log=lambda *_: None) for c in cs]
    assert all(x["cached"] for x in r2)
    d0 = ROOT / r1[0]["dir"]
    p = d0 / "event_marginals.parquet"
    b = bytearray(p.read_bytes())
    b[len(b) // 2] ^= 0xFF
    p.write_bytes(bytes(b))
    assert F.verified_complete(d0, r1[0]["content_key"]) is None
    (ROOT / r1[1]["dir"] / "manifest.json").unlink()                    # partial: files without a manifest
    assert F.verified_complete(ROOT / r1[1]["dir"], r1[1]["content_key"]) is None
    r3 = [F.export_one(ctx, s, srec, c, log=lambda *_: None) for c in cs]
    assert all(not x["cached"] for x in r3)
    assert r3[0]["manifest"]["files"] == r1[0]["manifest"]["files"]    # deterministic recomputation
    r4 = [F.export_one(ctx, s, srec, c, log=lambda *_: None) for c in cs]
    assert all(x["cached"] for x in r4)


def test_reuse_includes_old_export_without_touching_it(syn, tmp_path):
    m, L, ca, tr = syn
    ctx = _ctx(ca, tmp_path)
    te = R.load_config()
    dec_te = R.validate_decisions(te)
    s = _src(tr)
    jkey, _ = R.joint_key({"source_sha256": s["sha256"], "range_ns": list(ctx.range_ns)}, ca, dec_te, te)
    old = tmp_path / "old" / f"f0.25_h0__development__{jkey}"
    old.mkdir(parents=True)
    r = JS.joint_inference(ca, tr, -15, 15, 1e-3)
    pl.DataFrame({"row": np.arange(L, dtype=np.int32), "decision_ns": ca.t_ns[:L], "label_minute_ns": ca.t_ns[1:L + 1],
                  "in_support": np.arange(L) >= 30, "q_flat": r["q"][:, 0].astype(np.float32),
                  "q_long": r["q"][:, 1].astype(np.float32), "q_short": r["q"][:, 2].astype(np.float32),
                  "source_class": np.zeros(L, np.int8)}).write_parquet(old / "labels.parquet")
    pl.DataFrame({"event_id": [0]}).write_parquet(old / "event_marginals.parquet")
    pl.DataFrame({"event_id": [0]}).write_parquet(old / "events.parquet")
    man = {"complete": True, "key": jkey, "export_status": {"status": "COMPLETE"}, "source": {"source_sha256": s["sha256"]},
           "protocol_version": "target_engineering_soft_position_v2", "checks": {}, "float32": {}, "n_events": 9,
           "n_trades": 6, "diagnostics": {"labels_support": {}, "pair_counts": {}}, "timing": {}}
    (old / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    before = {f.name: ST.sha256_file(f) for f in old.iterdir()}
    ctx.cfg["reuse"]["root"] = str(tmp_path / "old")
    c = {"source_oracle_id": "f0.25_h0", "tau": 1e-3, "tau_str": "0.001", "W": 15, "d_min": -15, "d_max": 15,
         "soft_teacher_id": ST.soft_teacher_id("f0.25_h0", 1e-3, 15)}
    assert F.reuse_candidate(ctx.cfg, c)
    res = F.reuse_one(ctx, s, _srec(s, ca, ctx.range_ns), c, log=lambda *_: None)
    assert res["status"] == "COMPLETE" and res["origin"] == "reused"
    assert {f.name: ST.sha256_file(f) for f in old.iterdir()} == before
    assert res["record"]["files"]["labels"]["sha256"] == before["labels.parquet"]
    # another source sha -> another joint key -> not reusable
    res2 = F.reuse_one(ctx, _src(tr, sha="b" * 64), _srec(_src(tr, sha="b" * 64), ca, ctx.range_ns), c,
                       log=lambda *_: None)
    assert res2["status"] == "NOT_REUSABLE"


def test_logical_duplicates_are_all_kept():
    arts = [{"soft_teacher_id": f"x{i}", "status": "COMPLETE", "files": {"labels": {"sha256": "s" if i < 2 else f"t{i}"}}}
            for i in range(4)]
    g = F.alias_groups(arts)
    assert g == [["x0", "x1"]] and len(arts) == 4
    assert arts[0]["alias_group"] == ["x0", "x1"] and arts[3]["alias_group"] is None


# ------------------------------------------------------------------------------------------------ loader
@pytest.fixture()
def mini_registry(syn, tmp_path):
    m, L, ca, tr = syn
    ctx = _ctx(ca, tmp_path)
    s = _src(tr)
    srec = _srec(s, ca, ctx.range_ns)
    c = {"source_oracle_id": "f0.25_h0", "tau": 1e-3, "tau_str": "0.001", "W": 5, "d_min": -5, "d_max": 5,
         "soft_teacher_id": ST.soft_teacher_id("f0.25_h0", 1e-3, 5)}
    res = F.export_one(ctx, s, srec, c, log=lambda *_: None)
    d = ROOT / res["dir"]
    sro = tmp_path / "sro.parquet"
    pl.DataFrame({"row": np.arange(L, dtype=np.int32), "source_class": np.ones(L, np.int8)}).write_parquet(sro)
    end = ST.ns_iso(ctx.range_ns[1])
    e = {"soft_teacher_id": c["soft_teacher_id"], "source_oracle_id": "f0.25_h0", "status": "COMPLETE",
         "target_kind": ST.TARGET_KIND, "label_dependency_end": end, "dir": d.as_posix(),
         "content_key": res["content_key"], "files": res["manifest"]["files"],
         "manifest_sha256": ST.sha256_file(d / "manifest.json"),
         "source_reference_only": {"path": sro.as_posix(), "sha256": ST.sha256_file(sro)}}
    reg = {"target_kind": ST.TARGET_KIND, "family_id": "t", "semantics": ST.SEMANTICS, "artifacts": [e],
           "periods": {"holdout_start": ST.ns_iso(ctx.range_ns[1] + 3600 * NS_MIN // 60),
                       "history_start": ST.ns_iso(ctx.range_ns[0])}}
    return reg, e, d, L


def test_loader_returns_float_soft_targets(mini_registry):
    reg, e, d, L = mini_registry
    st = ST.load(e["soft_teacher_id"], label_dependency_end=e["label_dependency_end"], registry=reg)
    assert st.q.shape == (L, 3) and st.q.dtype == np.float32 and st.target_kind == "soft_position_probabilities"
    assert st.decision_row.dtype == np.int32 and st.in_support.dtype == bool
    assert np.array_equal(st.label_minute_ns, st.decision_ns + NS_MIN)
    qs, rows = st.support()
    assert qs.dtype == np.float32 and len(rows) == int(st.in_support.sum())
    sig = ST.signature(st)
    assert sig["content_key"] == e["content_key"] and sig["labels_sha256"] == e["files"]["labels"]["sha256"]
    part = ST.load(e["soft_teacher_id"], label_dependency_end=e["label_dependency_end"], registry=reg, rows=(10, 20))
    assert part.q.shape == (10, 3) and part.label_dependency_end == st.label_dependency_end
    diag = ST.load_source_class_diagnostic(e["soft_teacher_id"], label_dependency_end=e["label_dependency_end"],
                                           registry=reg)
    assert diag["role"] == "source_reference_only"


def test_loader_refuses_other_kinds_horizons_and_missing(mini_registry):
    reg, e, d, L = mini_registry
    sid = e["soft_teacher_id"]
    with pytest.raises(ST.UnsupportedTargetKind):
        ST.load(sid, label_dependency_end=e["label_dependency_end"], registry=reg, target_kind="hard_position")
    with pytest.raises(ST.HorizonError):
        ST.load(sid, label_dependency_end=None, registry=reg)
    earlier = ST.ns_iso(ST.iso_ns(e["label_dependency_end"]) - 100 * NS_MIN)
    with pytest.raises(ST.NotAvailable, match="must not be cut"):
        ST.load(sid, label_dependency_end=earlier, registry=reg)
    with pytest.raises(ST.HorizonError):
        ST.load(sid, label_dependency_end="2030-01-01T00:00:00Z", registry=reg)
    with pytest.raises(ST.NotAvailable):
        ST.load(ST.soft_teacher_id("f0.25_h0", 3e-3, 5), label_dependency_end=e["label_dependency_end"], registry=reg)
    spec = ST.required_artifact(sid, earlier, registry=reg)
    assert spec["status"] == "NOT_AVAILABLE" and spec["computed_on_read"] is False
    assert spec["source_range"][1] == earlier
    assert ST.required_artifact(sid, e["label_dependency_end"], registry=reg)["status"] == "AVAILABLE"


def test_loader_rejects_corrupted_or_partial(mini_registry):
    reg, e, d, L = mini_registry
    sid, end = e["soft_teacher_id"], e["label_dependency_end"]
    p = d / "labels.parquet"
    good = p.read_bytes()
    b = bytearray(good)
    b[len(b) // 3] ^= 0x55
    p.write_bytes(bytes(b))
    with pytest.raises(ST.IntegrityError):
        ST.load(sid, label_dependency_end=end, registry=reg)
    p.write_bytes(good)
    ST.load(sid, label_dependency_end=end, registry=reg)
    (d / "manifest.json").rename(d / "m.bak")
    with pytest.raises(ST.IntegrityError):
        ST.load(sid, label_dependency_end=end, registry=reg)
    (d / "m.bak").rename(d / "manifest.json")
    bad = copy.deepcopy(reg)
    bad["artifacts"][0]["status"] = "INCOMPLETE"
    with pytest.raises(ST.IntegrityError):
        ST.load(sid, label_dependency_end=end, registry=bad)


# ------------------------------------------------------------------------------------------------ legacy featgen
def test_legacy_featgen_refuses_soft_semantics():
    from trilevel_v1.featgen import common, data, soft_guard
    with pytest.raises(soft_guard.UnsupportedTargetSemantics):
        data.load_targets("calibration", ST.soft_teacher_id("f0.25_h0", 1e-3, 15))
    with pytest.raises(soft_guard.UnsupportedTargetSemantics):
        data.load_targets("calibration", "f0.25_h0", target_kind="soft_position_probabilities")
    # the guard sits outside the hashed v4 score modules (data.py bytes unchanged)
    assert "soft_guard.py" not in common.V4_SCORE_MODULES and "soft_guard.py" not in common.COMPUTE_MODULES
    assert "soft" not in (ROOT / "src/trilevel_v1/featgen/data.py").read_text(encoding="utf-8")


# ------------------------------------------------------------------------------------------------ real data
FAM = ROOT / "data/results/target_engineering/soft_oracle_family_v1/family_20261113"


@pytest.mark.skipif(not (FAM / "verify.json").exists(), reason="family export not present locally")
def test_real_family_registry_and_loader():
    reg = ST.load_registry()
    assert reg["n_logical"] == 216 and len(reg["artifacts"]) == 216
    v = json.loads((FAM / "verify.json").read_text(encoding="utf-8"))
    assert v["family_status"] == "COMPLETE" and v["n_verified_ok"] == 216
    assert v["historical_reuse_hashes_unchanged"] and v["source_hashes_unchanged"]
    for sid in (ST.soft_teacher_id("f0.25_h0", 3e-4, 30), ST.soft_teacher_id("funl_h480", 3e-3, 5)):
        st = ST.load(sid, label_dependency_end="2026-08-01T00:00:00Z")
        assert st.q.shape == (715031, 3) and st.q.dtype == np.float32
        with pytest.raises(ST.NotAvailable):
            ST.load(sid, label_dependency_end="2026-01-03T00:00:00Z")     # a fold end: never the full export
    plan = json.loads((FAM / "plan.json").read_text(encoding="utf-8"))
    for p, h in plan["reuse"]["old_export_hashes_before"].items():
        assert {f.name: ST.sha256_file(f) for f in (ROOT / p).iterdir() if f.is_file()} == h
