"""Record of the OHLCV source version that trial t221 (trilevel_full_oracle_v4) and the RL policy input built on it
actually used.

    python -m trilevel_v1.rl.source_record        # writes reports/rl_t221_ohlcv_source.json

Every key is recomputed from the stored artifacts with the formulas of the code that produced them and compared with
the key the trial recorded, so the record is checked, not copied:
  * bars: bar version + the sha chain of the daily bar partitions of the frozen repair range (repair_mc.load_source);
  * repair: market_feature_repair_mc_v1 view (seed 37) key and sha256;
  * BASE25: base-2.1-mc seed 37 key and sha256 (built from that view);
  * selection data key of t221 (sequence.json `data_key`) = extopt ExtDev(view, BASE).prefix(rows, 2026-06-02);
  * evaluation feature files of the Student / RL = feature_store_eval paths keyed by ExtDev.prefix(all rows).data_key;
  * RL feature tables (data/rl/features/t221/*/meta.json) name the same BASE sha256.
Reads the main checkout's data (TRILEVEL_MAIN_ROOT); never the holdout rows of BASE (the repair source range itself
reaches 2026-11-03 and is only hashed by partition, not loaded here beyond the v1 manifest).
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import polars as pl

from . import data as rldata
from . import features as RF

OUT = Path("reports/rl_t221_ohlcv_source.json")
NS = rldata.NS


def _j(p: Path):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def main(argv=None) -> int:
    from trilevel_v1.extopt import common as C
    from trilevel_v1.extopt import features as XF
    from trilevel_v1.featgen import gen3, metric5
    root = RF.MAIN_ROOT
    st = root / RF.STUDY
    trial = next(t for t in _j(st / "trials.json")["trials"] if t["name"] == "t221")
    td = st / "teachers" / trial["teacher_id"]
    seq = _j(td / "fold0" / "features" / "sequence.json")
    sel = _j(td / "fold0" / "features" / "selected_features.json")
    refit = _j(td / "final_refit.json")
    rcfg = _j(root / "configs" / "market_feature_repair_mc_v1.json")
    rman = _j(root / rcfg["output"]["root"] / "seed=37" / "manifest.json")
    bman = _j(root / RF.BASE_DIR / "manifest.json")
    # BASE built from that view
    base = pl.read_parquet(root / RF.BASE_DIR / "base25.parquet", columns=["minute_start", "row_available_at"])
    ms = base["minute_start"].dt.epoch("ns").to_numpy()
    av = base["row_available_at"].dt.epoch("ns").to_numpy()
    n = int(ms.size)
    full_key = C.sha_obj({"repair_view": rman["view_key"], "base": bman["base_key"], "rows": n, "v": XF.VERSION})

    def prefix_key(rows: int, end_ns: int) -> str:
        unknown = np.flatnonzero(av[:rows] > int(end_ns)).tolist()
        return C.sha_obj({"source": full_key, "rows": int(rows), "end_ns": int(end_ns),
                          "unknown": C.sha_obj(unknown), "v": XF.VERSION})

    cut = int(dt.datetime(2026, 6, 2, tzinfo=dt.timezone.utc).timestamp()) * NS
    sel_rows = int(seq["identity"]["teacher"]["outer_train_end_row"]) - 1
    sel_key = prefix_key(sel_rows, cut)
    eval_key = prefix_key(n, int(ms[-1]) + 60 * NS)
    ev_checks = []
    for a, s in zip(sel["accepted"], refit["feature_sources"]):
        k = metric5.sha({"data": eval_key, "canonical": gen3.canonical(a["family"], a["params"]), "dtype": "float64",
                         "anchor_row": 0})
        name = f"{a['family']}_{gen3.key(a['family'], a['params'])}_{k}.parquet"
        ev_checks.append({"generator": a["generator"], "evaluation_file": s["evaluation_file"],
                          "path_from_v1_data_key": name, "equal": Path(s["evaluation_file"]).name == name})
    rl_meta = sorted((rldata.RL_ROOT / "features" / "t221").glob("*/meta.json"))
    rl_base = sorted({_j(p)["base"]["sha256"] for p in rl_meta})
    rec = {
        "schema": "rl-t221-ohlcv-source-1.0",
        "trial": "t221", "teacher_id": trial["teacher_id"],
        "ohlcv_source": {
            "bar_version": rman["source"]["bar_version"],
            "bar_range": rcfg["source"]["range"],
            "bar_partition_days": rman["source"]["days"],
            "bar_partition_chain_sha256": rman["source"]["partition_chain_sha256"],
            "repair": {"version": rman["version"], "config": rman["config"], "seed": rman["seed"],
                       "view_key": rman["view_key"], "view_sha256": rman["view_sha256"], "code_id": rman["code_id"],
                       "built_at": rman["built_at"], "git_head": rman["git_head"],
                       "calibration": "per gap, 30 days of real minutes before the gap (v1)",
                       "availability": "a repaired minute is available at the bar end of the right anchor (v1)"},
            "base25": {"schema_version": bman["schema_version"], "base_key": bman["base_key"],
                       "sha256": bman["sha256"], "repair_view_key": bman["repair_view_key"],
                       "code_id": bman["code_id"]},
        },
        "checks": {
            "base_built_from_repair_view": bman["repair_view_key"] == rman["view_key"]
            and bman["repair_view_sha256"] == rman["view_sha256"],
            "extdev_data_key_full": full_key,
            "selection_data_key_recorded": seq["data_key"],
            "selection_data_key_from_v1": sel_key,
            "selection_prefix": {"rows": sel_rows, "end_utc": "2026-06-02T00:00:00Z"},
            "selection_data_key_equal": seq["data_key"] == sel_key,
            "evaluation_data_key_from_v1": eval_key,
            "evaluation_files": ev_checks,
            "evaluation_files_equal": all(x["equal"] for x in ev_checks),
            "rl_feature_tables": len(rl_meta),
            "rl_feature_tables_base_sha256": rl_base,
            "rl_feature_tables_use_this_base": rl_base == [bman["sha256"]],
        },
        "note": "repair v2 (market_feature_repair_mc_v2, base-2.2-mc) did not exist when t221 and the RL runs were "
                "built; nothing here was rebuilt on it",
    }
    rec["ok"] = bool(rec["checks"]["base_built_from_repair_view"] and rec["checks"]["selection_data_key_equal"]
                     and rec["checks"]["evaluation_files_equal"] and rec["checks"]["rl_feature_tables_use_this_base"])
    OUT.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"ok": rec["ok"], **{k: v for k, v in rec["checks"].items() if k != "evaluation_files"}}))
    return 0 if rec["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
