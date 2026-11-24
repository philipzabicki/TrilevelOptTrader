"""Late stages of the window study (rl_window_hpo_v1): dense-mark day check of the runoff configurations and the
holdout test of the frozen final policies (with FLAT)."""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np

from . import data as rldata
from . import hpo_data as HD
from .hpo_run import STUDY, _j, _jw, block_table, device, run_dir, runoff_table

DENSE_DAYS = {"feb": "2026-02-01", "apr": "2026-04-01", "jul": "2026-07-01"}
HOLDOUT_DENSE_DAYS = ["2026-08-01", "2026-09-01", "2026-10-01", "2026-11-01"]


def _ckpt_path(d: Path, ck: dict) -> Path:
    return Path(ck["from_screening"]) if "from_screening" in ck else d / ck["path"]


def best_budgets(cfg: dict) -> dict:
    tab = runoff_table(cfg)
    best = {}
    for c in tab["candidates"]:
        if c["complete"] and (c["trial"] not in best or c["mean_score"] > best[c["trial"]]["mean_score"]):
            best[c["trial"]] = c
    return best


def dense_day_eval(log=print) -> None:
    """Runoff configurations at their best budget on the Tardis dense-mark day of each block: one-day account from
    100 USDC with the archive minute mark, the Tardis series read once per minute and the dense Tardis series."""
    from . import densemark as DM
    from . import hpo_eval as EV
    from . import hpo_models as HM
    from .hpo_train import load_eval_actor
    cfg = HD.load_cfg()
    best = best_budgets(cfg)
    sel = _j(STUDY / "runoff" / "selection.json")["selected"]
    out_p = STUDY / "runoff" / "dense_days.json"
    res = _j(out_p) if out_p.exists() else {"rows": []}
    have = {(r["trial"], r["block"], r["seed"], r["variant"]) for r in res["rows"]}
    for block, day in DENSE_DAYS.items():
        fs, X = block_table(cfg, block)
        fw = HM.FeatureWindow(X)
        d0 = dt.date.fromisoformat(day)
        seg = {"name": f"dense_{block}", "start": f"{day}T00:00:00+00:00",
               "end": f"{(d0 + dt.timedelta(days=1)).isoformat()}T00:00:00+00:00", "days": 1.0}
        pols, keys = [], []
        for s in sel:
            for seed in (37, 38, 39):
                it = best[s["name"]]["iterations"]
                d = run_dir("runoff", s["name"], block, seed)
                ck = _j(d / "run.json")["checkpoints"][str(it)]
                pols.append(load_eval_actor(_ckpt_path(d, ck), fw, device())[0])
                keys.append((s["name"], seed, it))
        for variant in ("archive", "minute", "dense"):
            if all((k[0], block, k[1], variant) in have for k in keys):
                continue
            market, info = DM.day_market(d0, variant, end_ns=True)
            r = EV.run_segment(cfg, seg, pols, fs, "central", 14, device(), market=market)
            for (name, seed, it), x in zip(keys, r["per_policy"]):
                res["rows"].append({"trial": name, "block": block, "day": day, "seed": seed, "iterations": it,
                                    "variant": variant, "log_growth": x["log_growth"], "pnl_usd": x["pnl_usd"],
                                    "exhausted": x["exhausted"], "sl_exits": x["sl_exits"], "tp_exits": x["tp_exits"],
                                    "turnover_usd": x["turnover_usd"], "marks_in_day": info["marks_in_day"]})
            _jw(res, out_p)
            log(json.dumps({"dense_day": day, "variant": variant, "policies": len(keys)}))


def holdout(log=print) -> None:
    """Frozen final policies (seeds 37 / 38 / 39) and FLAT on the holdout segments: central (archive minute mark),
    central with the Tardis dense mark spliced in on the free days inside the segments, and adverse."""
    import hlsim
    from . import densemark as DM
    from . import hpo_eval as EV
    from . import hpo_models as HM
    from .hpo_train import load_eval_actor
    cfg = HD.load_cfg()
    ch = _j(STUDY / "final" / "frozen_choice.json")
    fs, X = block_table(cfg, "final")
    fw = HM.FeatureWindow(X)
    actors, names = [], []
    for seed in (37, 38, 39):
        d = run_dir("final", ch["trial"], "final", seed)
        ck = _j(d / "run.json")["checkpoints"][str(ch["iterations"])]
        actors.append(load_eval_actor(d / ck["path"], fw, device())[0])
        names.append(f"seed{seed}")
    actors.append(None)
    names.append("FLAT")
    segs = HD.segments(cfg, "holdout")
    for sgm in segs:
        HD.build_eval_fragment(sgm, holdout=True)
    out_p = STUDY / "holdout" / "results.json"
    res = _j(out_p) if out_p.exists() else {"policies": names, "variants": {}, "segments": segs}
    env = HD.env_config(cfg)["env"]
    for variant in ("central", "dense_mixed", "adverse"):
        if variant in res["variants"]:
            continue
        per = {n: [] for n in names}
        curves = {}
        dense_used = []
        for sgm in segs:
            market = None
            if variant == "dense_mixed":
                days = [x for x in HOLDOUT_DENSE_DAYS if sgm["start"][:10] <= x < sgm["end"][:10]]
                if days:
                    arrays, meta = rldata.load_fragment(sgm["name"])
                    for x in days:
                        arrays = DM.splice_dense(arrays, dt.date.fromisoformat(x))
                    market = hlsim.HlMarket(arrays, meta)
                    dense_used += days
            r = EV.run_segment(cfg, sgm, actors, fs, "adverse" if variant == "adverse" else "central", 14, device(),
                               market=market)
            for n, x in zip(names, r["per_policy"]):
                curves[f"{n}__{sgm['name']}"] = x.pop("equity_curve")
                per[n].append(x)
        res["variants"][variant] = {
            n: {"segments": v, "score": EV.block_score(v, float(env["min_equity_terminate_usd"]), float(env["equity0_usd"])),
                "pnl_usd": sum(s["pnl_usd"] for s in v)} for n, v in per.items()}
        if variant == "dense_mixed":
            res["dense_days_used"] = dense_used
        (STUDY / "holdout").mkdir(parents=True, exist_ok=True)
        np.savez_compressed(STUDY / "holdout" / f"curves_{variant}.npz", **curves)
        _jw(res, out_p)
        log(json.dumps({"holdout": variant, **{n: res["variants"][variant][n]["score"] for n in names}}))
