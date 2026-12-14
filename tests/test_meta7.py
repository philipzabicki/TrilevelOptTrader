"""Meta-study v7 driver: start list = the top 10 of v6 (exact parameters and teacher ids), plan built through the
configured v6 driver, configure() leaves meta6 restorable."""
from __future__ import annotations

import pytest

from trilevel_v1.extopt import common as C
from trilevel_v1.extopt import meta6 as M6
from trilevel_v1.extopt import meta7 as M7
from trilevel_v1.extopt import space as S

NAMES = ("CONFIG", "MODULE", "VERSION", "own", "startup", "seed_trials", "code_files", "plan", "prepare")


@pytest.fixture
def configured():
    saved = {n: getattr(M6, n) for n in NAMES}
    M7.configure()
    try:
        yield
    finally:
        for n, v in saved.items():
            setattr(M6, n, v)


def test_start_list_is_v6_top10(configured):
    o = M7.own()
    if not (C.ROOT / o["startup"]["seed_trials"]["ledger"]).exists():
        pytest.skip("v6 ledger not on this machine")
    cfg = M6.config()
    st = M7.startup(cfg)
    top = C.jread(C.ROOT / "reports/meta6_top10.json")["top10"]
    seed, lhs = st[:10], st[10:]
    assert [c["source_trial"] for c in seed] == [x["trial"] for x in top]
    assert [S.teacher_id(S.from_record(c["params"])) for c in seed] == [x["teacher_id"] for x in top]
    assert all(c["origin"] == "seed" for c in seed)
    assert len(lhs) == 20 and all(c["origin"] == "lhs" for c in lhs)
    assert len({S.teacher_id(S.from_record(c["params"])) for c in st}) == 30


def test_plan_through_v6_driver(configured):
    if not (C.ROOT / M7.own()["startup"]["seed_trials"]["ledger"]).exists():
        pytest.skip("v6 ledger not on this machine")
    cfg = M6.config()
    assert cfg["run"]["run_label"] == "trilevel_meta_v7"
    p = M6.plan(cfg)
    assert p["protocol_version"] == "trilevel_meta_v7" and p["driver_version"] == M7.VERSION
    assert p["startup_evaluations"] == 30 and p["oracle"]["solver"] == "lagrange"
    assert "src/trilevel_v1/oracle_lagrange.py" in p["code"] and "src/trilevel_v1/extopt/meta7.py" in p["code"]
    assert p["tell_amendments"][0]["from_trial"] == 0


def test_configure_is_restorable(configured):
    assert M6.MODULE == M7.MODULE and M6.prepare is M7.prepare
