"""v3 sequential search on the real development data (small budget): uninterrupted run == run stopped inside a
batch and resumed with another number of workers (same trials, decisions, shift replica); nothing evaluated twice;
other versions refused; only development rows / the calibration table are read. Skipped without local data."""
from __future__ import annotations

import copy
import json

import numpy as np
import pytest

from trilevel_v1.featgen import common, data, gen3, search3

pytestmark = pytest.mark.skipif(not data.TARGETS_MANIFEST.exists() or not (data.BASE_ROOT / "manifest.json").exists(),
                                reason="local Oracle targets / BASE not available")


def _cfg():
    c = copy.deepcopy(gen3.config_v3())
    c["search"]["order"] = ["MA", "RP"]
    c["search"]["per_generator"].update(unique_valid=6, n_startup=3, batch=4, max_asks=40)
    c["reference"]["params"].update(rounds=6)
    c["shift_control"]["technical"] = {"oracle": "f4_h0", "family": "RP", "replicas": 1}
    return c


def _trials(s):
    out = {}
    for p in sorted(s.dir.glob("stage*.json")):
        r = json.loads(p.read_text())
        out[p.name] = [(t["number"], t["key"], t["state"], t["value"], t["status"]) for t in r["trials"]]
    return out


def _dec(st):
    return ({k: (v["status"], v.get("best", {}).get("key"), v.get("shift_control", {}).get("M_b"))
             for k, v in st["stages"].items()}, [a["key"] for a in st["accepted"]])


def test_v3_resume_workers_versions_and_dev_only(tmp_path, monkeypatch):
    calls_t = []
    orig_t = data.load_targets

    def spy_t(period, oracle, *a, **k):
        calls_t.append(period)
        return orig_t(period, oracle, *a, **k)
    monkeypatch.setattr(data, "load_targets", spy_t)
    cfg = _cfg()
    a = search3.Search3("f4_h0", cfg, root=tmp_path / "a", log=lambda m: None, workers=4)
    st_a = a.run()
    assert st_a["status"] == "COMPLETE"
    assert set(calls_t) == {"calibration"}
    assert st_a["data_ranges_read"]["holdout_read"] is False
    assert st_a["data_ranges_read"]["ohlcv_base_rows"] == [0, data.dev_end_index()]
    b = search3.Search3("f4_h0", cfg, root=tmp_path / "b", log=lambda m: None, workers=1)
    st_b1 = b.run(stop_after=5)                                    # inside the 2nd batch of stage 0
    assert st_b1["status"] == "PARTIAL"
    pend = json.loads((b.dir / "stage0_MA.json").read_text())
    first = set(pend["evals"]) | set((pend["pending"] or {}).get("results", {}))
    calls = []
    orig = search3.Search3.evaluate

    def spy(self, ctx, sm, fam, params, shift=0):
        if fam == "MA":
            calls.append(gen3.key(fam, params))
        return orig(self, ctx, sm, fam, params, shift)
    monkeypatch.setattr(search3.Search3, "evaluate", spy)
    b2 = search3.Search3("f4_h0", cfg, root=tmp_path / "b", log=lambda m: None, workers=3)
    st_b = b2.run()
    assert st_b["status"] == "COMPLETE"
    assert not set(calls) & first                                  # nothing evaluated twice
    assert _trials(a) == _trials(b2)
    assert _dec(st_a) == _dec(st_b)
    rp = st_a["stages"]["1"]
    assert rp["shift_control"]["replicas"] == 1 and len(rp["best"]["columns"]) == 28
    st = json.loads((b2.dir / "state.json").read_text())
    st["versions"]["metric"] = "something-else"
    (b2.dir / "state.json").write_text(json.dumps(st))
    with pytest.raises(RuntimeError, match="other versions"):
        search3.Search3("f4_h0", cfg, root=tmp_path / "b", log=lambda m: None).run()
    # dev arrays end before the holdout
    ctx = common.DevContext("f4_h0", cfg)
    end_ns = int(np.datetime64("2026-08-01T00:00:00", "ns").astype(np.int64))
    assert ctx.ohlcv["minute_start_ns"].max() < end_ns and ctx.n == data.dev_end_index()
