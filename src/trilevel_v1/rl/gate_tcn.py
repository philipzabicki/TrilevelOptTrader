"""Feature-group gates x short market history for the PPO agent (configs/rl_gate_tcn_v1.json, user instruction
2026-11-25).

    python -m trilevel_v1.rl.gate_tcn groups                 # column -> group map of the 354 features
    python -m trilevel_v1.rl.gate_tcn freeze                 # plan.json before any training (+ March eval fragment)
    python -m trilevel_v1.rl.gate_tcn round1 [--worker k/n]  # A, B, C, D x Feb / Apr, seed 37, 49 iterations
    python -m trilevel_v1.rl.gate_tcn decide                 # replication rule on round-1 results (fixed once)
    python -m trilevel_v1.rl.gate_tcn round2 [--worker k/n]  # chosen + A (+ repeat control) at the rule's seeds / blocks
    python -m trilevel_v1.rl.gate_tcn report

Training / evaluation code is that of the window study (hpo_run.train_and_eval / evaluate_ckpt, hpo_train.Trainer)
with the v2 schedule (low-discrepancy, 1 iteration per visit); run directory data/rl/runs/gate_tcn_v1, one
sub-directory per (variant, block, seed). Only the market encoder differs (gate_models, family "enc").
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

from . import data as rldata
from . import hpo_data as HD
from . import hpo_run as R
from . import hpo_v2 as V2

CFG = Path("configs/rl_gate_tcn_v1.json")
STUDY = rldata.RL_ROOT / "runs" / "gate_tcn_v1"
REPORT = Path("reports/rl_gate_tcn_v1")
GROUPS = STUDY / "groups.json"
S00 = V2.V2 / "runs" / "s00"

BASE_GROUPS = {
    "base_1m": ["log_return_1m", "candle_body_log_return", "candle_range_relative", "candle_body_pressure",
                "candle_close_location", "log_volume_btc", "log_volume_change_1m", "signed_candle_streak",
                "log_trade_count_1m", "taker_imbalance_1m"],
    "base_calendar": ["time_of_day_sin", "time_of_day_cos", "day_of_week"],
    "base_funding": ["last_known_funding_rate", "time_to_next_funding_seconds"],
    **{f"base_htf_{h}": [f"htf_body_log_return_{h}", f"htf_range_log_{h}"] for h in ("5m", "15m", "1h", "4h", "1d")},
}
HORIZONS = ("short", "medium", "long", "all")


def activate() -> None:
    R.STUDY = STUDY


def cfg() -> dict:
    c = copy.deepcopy(V2.cfg())
    g = R._j(CFG)
    c["blocks"].update(g["blocks"])
    return c


# ------------------------------------------------------------------------------------------------ groups
def build_groups() -> dict:
    meta = R._j(rldata.RL_ROOT / "features2" / "meta.json")
    cols = meta["columns"]
    of: dict[str, str] = {}
    for g, names in BASE_GROUPS.items():
        for n in names:
            of[n] = g
    for conf in meta["configurations"]:
        fam = conf["family"]
        for n in conf["columns"]:
            if fam in ("RP", "VP"):
                h = n.split("_")[2]
                if h not in HORIZONS:
                    raise ValueError(f"{n}: no horizon label")
                g = f"{fam.lower()}_{h}"
            else:
                g = fam.lower()
            if of.get(n, g) != g:
                raise ValueError(f"{n}: two groups")
            of[n] = g
    missing = [n for n in cols if n not in of]
    extra = [n for n in of if n not in cols]
    if missing or extra:
        raise ValueError(f"group map: missing {missing[:5]}, not in table {extra[:5]}")
    order = list(dict.fromkeys(of[n] for n in cols))          # first appearance in the table order
    idx = {g: i for i, g in enumerate(order)}
    return {"schema": "rl-feature-groups-1.0", "features_sha256": meta["sha256"], "n_columns": len(cols),
            "rule": R._j(CFG)["research_parameters"]["group_rule"],
            "groups": [{"index": idx[g], "name": g, "n_columns": sum(of[n] == g for n in cols)} for g in order],
            "columns": [{"position": i, "column": n, "group": of[n], "group_index": idx[of[n]]}
                        for i, n in enumerate(cols)]}


def groups() -> tuple[str, str]:
    """(path, sha256) of the frozen group map (written once; later calls check it is unchanged)."""
    g = build_groups()
    if GROUPS.exists():
        old = R._j(GROUPS)
        if old["columns"] != g["columns"]:
            raise RuntimeError("groups.json exists with a different map")
    else:
        R._jw(g, GROUPS)
        R._jw(g, REPORT / "groups.json")
    return str(GROUPS).replace("\\", "/"), hashlib.sha256(GROUPS.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------------------------- variants
def s00_params() -> dict:
    return R._j(S00 / "feb_s37" / "run.json")["params"]


def variant_params(v: str) -> dict:
    """v in A, B, C, D, Cr, Dr (r = repeat control: TCN on 16 copies of the current minute)."""
    s0 = s00_params()
    path, sha = groups()
    tcn = {"A": None, "B": None, "C": "history", "D": "history", "Cr": "repeat", "Dr": "repeat"}[v]
    gate = v in ("B", "D", "Dr")
    p = {"family": "enc", "variant": v, "window": 16 if tcn == "history" else 1, "width": int(s0["width"]),
         "enc_hidden": 128, "enc_dim": 64, "gate": gate, "tcn_input": tcn,
         "lr": s0["lr"], "gamma": s0["gamma"], "entropy_coeff": s0["entropy_coeff"]}
    if gate:
        p["groups"], p["groups_sha256"] = path, sha
    if tcn is not None:
        p["tcn_steps"], p["tcn_kernel"] = 16, 2
    return p


def rd(v: str, block: str, seed: int) -> Path:
    return STUDY / "runs" / v / f"{block}_s{seed}"


# ------------------------------------------------------------------------------------------------ freeze
def freeze() -> dict:
    c = cfg()
    p2 = V2.R._j(V2.V2 / "plan.json")
    frags = HD.train_fragments(c)
    from .hpo_train import visit_sequence
    bud = int(R._j(CFG)["research_parameters"]["budget_iterations"])
    cover, segs = {}, {}
    for b in ("feb", "apr", "mar"):
        fr = HD.block_fragments(c, frags, b)
        seqs = {s: visit_sequence(fr, s, 1, bud, "lowdisc") for s in (37, 38)}
        cover[b] = {"fragments": len(fr), "last_fragment": fr[-1],
                    **{f"distinct_fragments_seed{s}": len({f for _, f, _ in q}) for s, q in seqs.items()},
                    "visit_sequence_seed37_sha256": hashlib.sha256(json.dumps(seqs[37]).encode()).hexdigest()}
        segs[b] = []
        for sg in HD.segments(c, b):
            fp = HD.build_eval_fragment(sg)
            m = R._j(fp / "meta.json")
            segs[b].append({**sg, "fragment_sha256": m["sha256"], "counts": m["counts"]})
    if segs["feb"] != [{k: v for k, v in s.items()} for s in p2["segments"]["feb"]] or \
            segs["apr"] != p2["segments"]["apr"]:
        raise RuntimeError("Feb / Apr segments differ from the v2 plan")
    variants = {v: variant_params(v) for v in ("A", "B", "C", "D", "Cr", "Dr")}
    from . import hpo_models as HM
    import torch
    env = HD.env_config(c, "central")["env"]
    sizes = [2 + 2 * len(env["size_fracs"]), len(env["leverages"]), 2 + len(env["sl_bps"]), 2 + len(env["tp_bps"])]
    n_par = {}
    for v, pv in variants.items():
        n_par[v] = {"actor": HM.n_params(HM.Net(pv, 354, sizes, HM._Holder(None))),
                    "critic": HM.n_params(HM.Net(pv, 354, [1], HM._Holder(None)))}
    p = {"schema": "rl-gate-tcn-plan-1.0", "config": str(CFG).replace("\\", "/"), "config_sha256": R._sha_file(CFG),
         "base_plan": "data/rl/runs/window_hpo_v1/v2/plan.json", "base_plan_config_sha256": p2["config_sha256"],
         "features": p2["features"], "precision": p2["precision"], "micro_batch": p2["micro_batch"],
         "criterion": p2["criterion"], "schedule": "lowdisc, 1 iteration per visit (v2)", "budget_iterations": bud,
         "decisions": bud * c["research_parameters"]["decisions_per_iteration"],
         "exec": {"base_config": c["base_config"], "variant": "central"},
         "segments": segs, "coverage": cover, "groups": {"path": str(GROUPS).replace("\\", "/"),
                                                          "sha256": groups()[1]},
         "variants": variants, "param_counts": n_par, "action_sizes": sizes,
         "round1": [{"variant": v, "block": b, "seed": 37} for v in ("A", "B", "C", "D") for b in ("feb", "apr")],
         "reference": {"s00": "data/rl/runs/window_hpo_v1/v2/runs/s00/{feb,apr}_s37 (v2 screening, 49 iterations)"},
         "git_head": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
         "torch": torch.__version__, "frozen_utc": dt.datetime.now(dt.timezone.utc).isoformat()}
    dst = STUDY / "plan.json"
    if dst.exists():
        old = R._j(dst)
        skip = ("frozen_utc", "git_head")
        if {k: v for k, v in old.items() if k not in skip} != {k: v for k, v in p.items() if k not in skip}:
            raise RuntimeError("plan.json exists with different content")
        return old
    R._jw(p, dst)
    R._jw(p, REPORT / "plan.json")
    return p


def _split(items, worker):
    k, n = (0, 1) if worker is None else map(int, worker.split("/"))
    return [x for i, x in enumerate(items) if i % n == k]


def run(v: str, block: str, seed: int, log=print) -> dict:
    pl_ = R.plan()
    bud = pl_["budget_iterations"]
    params = pl_["variants"][v]
    return R.train_and_eval(cfg(), params, block, seed, rd(v, block, seed), bud, [bud], log=log)


def round1(worker=None, log=print):
    for t in _split(R.plan()["round1"], worker):
        run(t["variant"], t["block"], t["seed"], log=log)


# ----------------------------------------------------------------------------------------------- results
def ev(v: str, block: str, seed: int) -> dict | None:
    """Evaluation summary of a run (None if missing). v may be 's00'."""
    p = (S00 / f"{block}_s{seed}" if v == "s00" else rd(v, block, seed)) / "run.json"
    if not p.exists():
        return None
    rec = R._j(p)
    e = rec["evals"].get("49")
    if e is None:
        return None
    segs = e["segments"]
    fees = sum(s["fees_usd"] for s in segs)
    return {"variant": v, "block": block, "seed": seed, "score": e["score"], "pnl_usd": e["pnl_usd"],
            "pnl_before_fees_usd": e["pnl_usd"] + fees, "fees_usd": fees,
            "funding_usd": sum(s["funding_usd"] for s in segs), "turnover_usd": sum(s["turnover_usd"] for s in segs),
            "days": sum(s["days"] for s in segs), "exhausted": any(s["exhausted"] for s in segs),
            "max_drawdown": max(s["max_drawdown"] for s in segs),
            "minutes_in_position": sum(s["minutes_in_position"] for s in segs),
            "train_wall_s": sum(t["wall_s"] for t in rec.get("train", [])),
            "steps_per_s_median": (rec.get("train") or [{}])[-1].get("steps_per_s_median"),
            "eval_s": e.get("eval_s")}


DIFFS = [("B-A", "B", "A", "gates"), ("D-C", "D", "C", "gates"), ("C-A", "C", "A", "time branch"),
         ("D-B", "D", "B", "time branch")]


def diffs(seed: int, blocks=("feb", "apr")) -> list[dict]:
    out = []
    for name, x, y, what in DIFFS:
        row = {"diff": name, "effect": what, "seed": seed}
        vals = []
        for b in blocks:
            ex, ey = ev(x, b, seed), ev(y, b, seed)
            d = None if ex is None or ey is None else ex["score"] - ey["score"]
            row[b] = d
            row[f"{b}_pnl_usd"] = None if d is None else ex["pnl_usd"] - ey["pnl_usd"]
            vals.append(d)
        row["mean"] = None if None in vals else float(np.mean(vals))
        out.append(row)
    return out


def decide() -> dict:
    """User rule: variants improving A's daily net result in both Feb and Apr (seed 37); the largest mean improvement."""
    p = STUDY / "decision.json"
    if p.exists():
        return R._j(p)
    a = {b: ev("A", b, 37) for b in ("feb", "apr")}
    if any(x is None for x in a.values()):
        raise RuntimeError("round 1 incomplete")
    cand = []
    for v in ("B", "C", "D"):
        e = {b: ev(v, b, 37) for b in ("feb", "apr")}
        if any(x is None for x in e.values()):
            raise RuntimeError("round 1 incomplete")
        imp = {b: e[b]["score"] - a[b]["score"] for b in ("feb", "apr")}
        cand.append({"variant": v, "improvement": imp, "mean_improvement": float(np.mean(list(imp.values()))),
                     "both_months": all(x > 0 for x in imp.values())})
    ok = [x for x in cand if x["both_months"]]
    chosen = max(ok, key=lambda x: x["mean_improvement"])["variant"] if ok else None
    tasks = []
    if chosen is not None:
        tasks += [{"variant": v, "block": b, "seed": 38} for v in (chosen, "A") for b in ("feb", "apr", "mar")]
        if chosen in ("C", "D"):
            ctl = chosen + "r"
            tasks += [{"variant": ctl, "block": b, "seed": 37} for b in ("feb", "apr")]
            tasks += [{"variant": ctl, "block": b, "seed": 38} for b in ("feb", "apr", "mar")]
    d = {"rule": R._j(CFG)["user_decisions"]["replication_rule"], "candidates": cand, "chosen": chosen,
         "round2": tasks, "stop": chosen is None, "fixed_utc": dt.datetime.now(dt.timezone.utc).isoformat()}
    R._jw(d, p)
    R._jw(d, REPORT / "decision.json")
    return d


def round2(worker=None, log=print):
    d = decide()
    if d["stop"]:
        log(json.dumps({"round2": "not run: no variant improves A in both months"}))
        return
    for t in _split(d["round2"], worker):
        run(t["variant"], t["block"], t["seed"], log=log)


def table() -> dict:
    rows = []
    for v in ("s00", "A", "B", "C", "D", "Cr", "Dr"):
        for s in (37, 38):
            for b in ("feb", "apr", "mar"):
                e = ev(v, b, s)
                if e is not None:
                    rows.append(e)
    out = {"rows": rows, "diffs_seed37": diffs(37)}
    if (STUDY / "decision.json").exists():
        d = R._j(STUDY / "decision.json")
        out["decision"] = d
        if d["chosen"]:
            ch = d["chosen"]
            rep = []
            for s, blocks in ((37, ("feb", "apr")), (38, ("feb", "apr", "mar"))):
                for b in blocks:
                    x, a = ev(ch, b, s), ev("A", b, s)
                    rep.append({"seed": s, "block": b, f"{ch}-A": None if x is None or a is None else
                                x["score"] - a["score"]})
            out["replication"] = rep
            if ch in ("C", "D"):
                ctl = []
                for s, blocks in ((37, ("feb", "apr")), (38, ("feb", "apr", "mar"))):
                    for b in blocks:
                        x, r = ev(ch, b, s), ev(ch + "r", b, s)
                        ctl.append({"seed": s, "block": b, f"{ch}-{ch}r": None if x is None or r is None else
                                    x["score"] - r["score"]})
                out["history_control"] = ctl
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m trilevel_v1.rl.gate_tcn")
    ap.add_argument("cmd", choices=["groups", "freeze", "round1", "decide", "round2", "table", "report"])
    ap.add_argument("--worker", default=None)
    a = ap.parse_args(argv)
    from trilevel_v1.featgen.campaign4 import high_qos
    high_qos()
    activate()
    log = lambda m: print(m, flush=True)  # noqa: E731
    if a.cmd == "groups":
        path, sha = groups()
        g = R._j(GROUPS)
        print(json.dumps({"path": path, "sha256": sha, "groups": [(x["name"], x["n_columns"]) for x in g["groups"]]}))
    elif a.cmd == "freeze":
        p = freeze()
        print(json.dumps({"coverage": p["coverage"], "params": p["param_counts"]}, indent=1))
    elif a.cmd in ("round1", "round2"):
        globals()[a.cmd](a.worker, log=log)
    elif a.cmd == "decide":
        print(json.dumps(decide(), indent=1))
    elif a.cmd == "table":
        t = table()
        R._jw(t, STUDY / "table.json")
        R._jw(t, REPORT / "table.json")
        print(json.dumps(t, indent=1))
    elif a.cmd == "report":
        from . import gate_tcn_report
        gate_tcn_report.main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
