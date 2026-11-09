"""Sequential search on the real development data (small budget): the same configuration gives the same records and
decisions for an uninterrupted run, an interrupted + resumed run and another number of worker threads; nothing
is evaluated twice; another configuration is refused in the same directory. Skipped without local targets / BASE."""
from __future__ import annotations

import copy
import json

import pytest

from trilevel_v1.featgen import data, registry, seqsearch

pytestmark = pytest.mark.skipif(not data.TARGETS_MANIFEST.exists() or not (data.BASE_ROOT / "manifest.json").exists(),
                                reason="local Oracle targets / BASE not available")


def _cfg():
    c = copy.deepcopy(registry.config())
    c["search"]["order"] = ["MA", "STOCH", "VP"]
    c["search"]["per_generator"].update(n_random=6, refine_rounds=1, refine_top=2, refine_per_top=2)
    c["search"]["acceptance"]["null_shifts"] = 4
    c["reference"]["params"].update(rounds=8)
    return c


def _strip(recs):
    return [json.dumps({k: v for k, v in r.items() if not k.endswith("_s")}, sort_keys=True) for r in recs]


def _records(s):
    return {p.name: _strip(json.loads(p.read_text())) for p in sorted(s.dir.glob("stage*.json"))}


def _decisions(st):
    return {k: (v["status"], v.get("best", {}).get("key")) for k, v in st["stages"].items()}, st["accepted"]


def test_resume_order_and_workers_invariance(tmp_path, monkeypatch):
    cfg = _cfg()
    a = seqsearch.SeqSearch("f4_h0", cfg, root=tmp_path / "a", log=lambda m: None, workers=4)
    st_a = a.run()
    assert st_a["status"] == "COMPLETE"
    b = seqsearch.SeqSearch("f4_h0", cfg, root=tmp_path / "b", log=lambda m: None, workers=1)
    st_b1 = b.run(stop_after_candidates=7)
    assert st_b1["status"] == "PARTIAL"
    first = {r["key"] for p in b.dir.glob("stage*.json") for r in json.loads(p.read_text())}
    calls = []
    orig = seqsearch.SeqSearch.evaluate

    def spy(self, ctx, fam, params, *rest):
        calls.append(registry.key(fam, params))
        return orig(self, ctx, fam, params, *rest)
    monkeypatch.setattr(seqsearch.SeqSearch, "evaluate", spy)
    b2 = seqsearch.SeqSearch("f4_h0", cfg, root=tmp_path / "b", log=lambda m: None, workers=3)
    st_b = b2.run()
    assert st_b["status"] == "COMPLETE"
    assert not set(calls) & first                                   # nothing evaluated twice
    assert _records(a) == _records(b2)
    assert _decisions(st_a) == _decisions(st_b)
    st = json.loads((b2.dir / "state.json").read_text())
    st["versions"]["config"] = "something-else"
    (b2.dir / "state.json").write_text(json.dumps(st))
    with pytest.raises(RuntimeError, match="other versions"):
        seqsearch.SeqSearch("f4_h0", cfg, root=tmp_path / "b", log=lambda m: None).run()
