"""HISTORICAL resume test of the 2026-11-08 pilot search (formerly tests/test_featgen_search.py); not collected
by pytest any more: the pilot flow validates on holdout rows. The resume contract of the current sequential
search is tested in tests/test_featgen_seqsearch.py.

Resumable search on the real data (small budget): an interrupted run resumed later gives the same candidate
records as an uninterrupted run, never re-evaluates a stored candidate, and a changed configuration is refused.
Skipped when the local Oracle targets / BASE are absent."""
from __future__ import annotations

import copy
import json

import pytest

from trilevel_v1.featgen import data, registry
from trilevel_v1.featgen.experiments import lgbm_pilot_search as search

pytestmark = pytest.mark.skipif(not data.TARGETS_MANIFEST.exists() or not (data.BASE_ROOT / "manifest.json").exists(),
                                reason="local Oracle targets / BASE not available")


def _cfg():
    c = copy.deepcopy(registry.config())
    c["search"].update(rounds=1, column_budget_per_family=3, finalists_per_round=1,
                       families=["MA", "BB", "STOCH", "VP"])
    return c


def _strip(cands):
    out = []
    for c in cands:
        c = {k: v for k, v in c.items() if not k.endswith("_s")}
        out.append(json.dumps(c, sort_keys=True))
    return out


def test_resume_equals_uninterrupted(tmp_path, monkeypatch):
    cfg = _cfg()
    a = search.Search("f4_h0", cfg, root=tmp_path / "a", log=lambda m: None)
    st_a = a.run()
    assert st_a["status"] == "COMPLETE"
    b = search.Search("f4_h0", cfg, root=tmp_path / "b", log=lambda m: None)
    st_b1 = b.run(stop_after_candidates=4)
    assert st_b1["status"] == "PARTIAL"
    n_first = st_b1["candidates_evaluated"]
    calls = []
    orig = search.Search.evaluate

    def spy(self, ctx, fam, params, *rest):
        calls.append(registry.key(fam, params))
        return orig(self, ctx, fam, params, *rest)
    monkeypatch.setattr(search.Search, "evaluate", spy)
    b2 = search.Search("f4_h0", cfg, root=tmp_path / "b", log=lambda m: None)
    st_b = b2.run()
    assert st_b["status"] == "COMPLETE"
    first_keys = [c["key"] for c in json.loads((b2.dir / "candidates_r1.json").read_text())][:n_first]
    assert not set(calls) & set(first_keys)                      # nothing evaluated twice
    ca = json.loads((a.dir / "candidates_r1.json").read_text())
    cb = json.loads((b2.dir / "candidates_r1.json").read_text())
    assert _strip(ca) == _strip(cb)
    assert st_a["accepted"] == st_b["accepted"]
    assert json.loads((a.dir / "validation.json").read_text())["variants"] == \
        json.loads((b2.dir / "validation.json").read_text())["variants"]
    # a changed configuration with the same run directory is refused
    st = json.loads((b2.dir / "state.json").read_text())
    st["versions"]["config"] = "something-else"
    (b2.dir / "state.json").write_text(json.dumps(st))
    with pytest.raises(RuntimeError, match="other versions"):
        search.Search("f4_h0", cfg, root=tmp_path / "b", log=lambda m: None).run()
