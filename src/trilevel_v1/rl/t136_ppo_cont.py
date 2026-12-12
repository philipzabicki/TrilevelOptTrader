"""t136 -> PPO A/B pilot repeated on the continuous action space (configs/rl_t136_ppo_cont_v1.json).

    python -m trilevel_v1.rl.t136_ppo_cont check                # checks before training (checks.json)
    python -m trilevel_v1.rl.t136_ppo_cont freeze               # plan.json
    python -m trilevel_v1.rl.t136_ppo_cont train [--worker k/n] # 6 trainings (A / B x 37 / 38 / 39) + replays
    python -m trilevel_v1.rl.t136_ppo_cont report

Everything except the action space is the frozen plan of the first pilot (trilevel_v1.rl.t136_ppo, plan
data/rl/runs/t136_ppo_pilot_v1/plan.json): same feature tables (jul scaler + 87 columns, the stored t136 vectors of the
first pilot, sha-checked), PPO, schedule, budget, checkpoints and replays. The first pilot's directory is only read.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import subprocess
from pathlib import Path

import numpy as np

from . import cont_action as CA
from . import data as rldata
from . import hpo_data as HD
from . import hpo_run as R
from . import hpo_v2 as V2
from . import t136_ppo as T

CFG = Path("configs/rl_t136_ppo_cont_v1.json")
OUT = rldata.RL_ROOT / "runs" / "t136_ppo_cont_v1"
REPORT = Path("reports/rl_t136_ppo_cont_v1")
V1_OUT = rldata.RL_ROOT / "runs" / "t136_ppo_pilot_v1"
SEEDS, VARIANTS, TRAIN_BLOCK, TARGET, CKPTS, DIAG = T.SEEDS, T.VARIANTS, T.TRAIN_BLOCK, T.TARGET, T.CKPTS, T.DIAG
_j, _jw, _jo, _sha_file, now = T._j, T._jw, T._jo, T._sha_file, T.now


def pcfg() -> dict:
    return _j(CFG)


def cfg() -> dict:
    """Window-study v2 config (as the first pilot) + the continuous action domain."""
    c = copy.deepcopy(V2.cfg())
    c["research_parameters"]["continuous_actions"] = dict(pcfg()["user_decisions"]["engine_domain"])
    return c


def load_vectors_v1(seed: int) -> np.ndarray:
    """t136 vectors stored by the first pilot (read only, sha-checked against its vectors.json)."""
    rec = _j(V1_OUT / "vectors.json")["seeds"][str(seed)]
    with np.load(V1_OUT / "t136_vectors" / f"s{seed}.npz") as z:
        V = z["V"]
    if T.sha_arr(V) != rec["V_sha256"]:
        raise RuntimeError(f"t136 vectors s{seed}: sha differs from the first pilot's vectors.json")
    return V


def _plan() -> dict:
    p = OUT / "plan.json"
    return _j(p) if p.exists() else {"precision": _j(V2.V2 / "plan.json")["precision"]}


def activate() -> None:
    """t136_ppo machinery pointed at this run: own output directory, continuous config, the first pilot's vectors."""
    T.activate()
    T.OUT, T.REPORT, T.CFG = OUT, REPORT, CFG
    T.cfg = cfg
    T.load_vectors = load_vectors_v1
    R.STUDY = OUT
    R.plan = _plan
    T._plan = _plan


def rd(variant: str, seed: int) -> Path:
    return OUT / "runs" / variant / f"{TRAIN_BLOCK}_s{seed}"


# ============================================================================================ evaluation
def action_stats(actions: np.ndarray, rec: dict, n: int, sp: dict) -> dict:
    """Chosen actions (as sent, before engine rounding) and outcomes over the first n steps of a segment."""
    a = actions[:n]
    v = CA.values(a, sp)
    k = v["kind"]
    out = {"steps": int(n), "order_kind": {CA.ORDER[i]: int((k == i).sum()) for i in range(4)},
           "sl_kind": {CA.TPSL[i]: int((v["sl_kind"] == i).sum()) for i in range(3)},
           "tp_kind": {CA.TPSL[i]: int((v["tp_kind"] == i).sum()) for i in range(3)},
           "lev_chosen": np.bincount(v["lev"], minlength=41)[1:].tolist(),
           "lev_after": np.bincount(rec["lev_after"][:n].astype(np.int64), minlength=41)[1:].tolist()}
    tr = (k == CA.BUY) | (k == CA.SELL)
    out["size_frac_trades"] = v["frac"][tr].tolist()
    out["sl_bps_set"] = v["sl_bps"][v["sl_kind"] == CA.SET].tolist()
    out["tp_bps_set"] = v["tp_bps"][v["tp_kind"] == CA.SET].tolist()
    st = rec["act_status"][:n].astype(np.int64)
    lr = rec["last_reject"][:n].astype(np.int64)
    out["order_rejects"] = {str(c): int(((st == 4) & (lr == c)).sum()) for c in np.unique(lr[st == 4])}
    out["order_no_fill"] = int((st == 3).sum())
    out["lev_rejects"] = {str(c): int((rec["lev_reject"][:n] == c).sum()) for c in np.unique(rec["lev_reject"][:n]) if c}
    out["sl_rejects"] = {str(c): int((rec["sl_reject"][:n] == c).sum()) for c in np.unique(rec["sl_reject"][:n]) if c}
    out["tp_rejects"] = {str(c): int((rec["tp_reject"][:n] == c).sum()) for c in np.unique(rec["tp_reject"][:n]) if c}
    out["sl_sets"], out["tp_sets"] = int(rec["sl_set"][:n].sum()), int(rec["tp_set"][:n].sum())
    return out


def evaluate_ckpt(c: dict, block: str, ckpt: Path, store: Path) -> dict:
    """hpo_run.evaluate_ckpt + per-segment actions and outcomes (actions / records stored as compressed npz)."""
    import time
    from . import hpo_eval as EV
    from . import hpo_models as HM
    from .hpo_train import load_eval_actor
    fs, X = R.block_table(c, block)
    actor, st = load_eval_actor(ckpt, HM.FeatureWindow(X), R.device())
    sp = st["cont_spec"]
    env = HD.env_config(c, "central")["env"]
    t0 = time.perf_counter()
    segs, arrays = [], {}
    for seg in HD.segments(c, block):
        r = EV.run_segment(c, seg, [actor], fs, "central", R.threads(), R.device(), record_actions=True)
        x = r["per_policy"][0]
        n = x["steps"]
        last = n if not x["exhausted"] else int(np.asarray(r["records"]["terminated"][0]).astype(bool).argmax()) + 1
        x["actions"] = action_stats(r["actions"][0], {f: v[0] for f, v in r["records"].items()}, last, sp)
        arrays[f"{seg['name']}__actions"] = r["actions"][0]
        for f in ("equity_after", "pos_after", "fees", "funding", "turnover", "act_status", "last_reject",
                  "lev_after", "sl_px_set", "tp_px_set", "mark_before"):
            arrays[f"{seg['name']}__{f}"] = r["records"][f][0]
        segs.append(x)
    np.savez_compressed(store, **arrays)
    out = {"segments": segs, "score": EV.block_score(segs, float(env["min_equity_terminate_usd"]),
                                                     float(env["equity0_usd"])),
           "pnl_usd": sum(s["pnl_usd"] for s in segs)}
    out = EV.strip_curves(out)
    out["eval_s"] = round(time.perf_counter() - t0, 1)
    out["variant"] = "central"
    return out


def run(variant: str, seed: int, log=print) -> dict:
    activate()
    T._CUR.update(variant=variant, seed=seed)
    d = rd(variant, seed)
    c = cfg()
    rec = R.train_and_eval(c, T.params(variant), TRAIN_BLOCK, seed, d, TARGET, CKPTS, log=log, evaluate=False)
    todo = [(TRAIN_BLOCK, it) for it in CKPTS] + [(b, it) for b, its in DIAG.items() for it in its]
    for b, it in todo:
        key = str(it) if b == TRAIN_BLOCK else f"{b}:{it}"
        if key in rec["evals"]:
            continue
        path = d / rec["checkpoints"][str(it)]["path"]
        name = f"eval_{it:04d}_central.npz" if b == TRAIN_BLOCK else f"eval_{b}_{it:04d}_central.npz"
        rec["evals"][key] = evaluate_ckpt(c, b, path, d / name)
        _jw(rec, d / "run.json")
        log(json.dumps({"run": f"{variant}/{seed}", "replay": key, "score": rec["evals"][key]["score"],
                        "pnl_usd": rec["evals"][key]["pnl_usd"]}))
    rec["table"] = R._FEAT.get("t136_info")
    _jw(rec, d / "run.json")
    return rec


def train(worker: str | None = None, log=print) -> None:
    if not (OUT / "plan.json").exists():
        raise RuntimeError("plan.json missing: run check and freeze first")
    k, n = (0, 1) if worker is None else map(int, worker.split("/"))
    for i, (v, s) in enumerate(T.tasks()):
        if i % n == k:
            log(json.dumps({"task": i, "variant": v, "seed": s, "t": now()}))
            run(v, s, log=log)


# ================================================================================================ freeze
CODE = ["src/trilevel_v1/rl/t136_ppo_cont.py", "src/trilevel_v1/rl/cont_action.py", "src/trilevel_v1/rl/cont_check.py",
        "src/trilevel_v1/rl/t136_ppo.py", "src/trilevel_v1/rl/hpo_run.py", "src/trilevel_v1/rl/hpo_train.py",
        "src/trilevel_v1/rl/hpo_models.py", "src/trilevel_v1/rl/hpo_eval.py", "src/trilevel_v1/rl/hpo_data.py",
        "src/trilevel_v1/rl/hpo_v2.py", "rust/hlsim/src/engine.rs", "rust/hlsim/src/lib.rs"]


def freeze() -> dict:
    chk = _jo(OUT / "checks.json")
    if not chk or not chk.get("all_passed"):
        raise RuntimeError("checks.json missing or not passed: run check first")
    v1 = _j(V1_OUT / "plan.json")
    c = cfg()
    env = HD.env_config(c)["env"]
    same = {k: v1[k] for k in ("train_block", "train_fragments", "train_fragment_ranges", "scaler_range_utc",
                               "segments", "excluded_days", "target_iterations", "checkpoints", "diagnostic_replays",
                               "tasks", "vectors", "t136_params", "ppo_config", "precision", "params")}
    env_v1 = dict(v1["env_config"])
    for k in ("size_fracs", "leverages", "sl_bps", "tp_bps"):
        env_v1.pop(k)
    diff = {k: (env_v1.get(k), env.get(k)) for k in set(env_v1) | set(env) if env_v1.get(k) != env.get(k)}
    if set(diff) - {"action_mode", *CA.SPEC_KEYS}:
        raise RuntimeError(f"env differs from the first pilot beyond the action space: {sorted(diff)}")
    import hlsim
    p = {"schema": "rl-t136-ppo-cont-plan-1.0", "config": str(CFG).replace("\\", "/"), "config_sha256": _sha_file(CFG),
         "base_plan": str(V1_OUT / "plan.json"), "base_plan_sha256": _sha_file(V1_OUT / "plan.json"),
         "code_sha256": {f: _sha_file(f) for f in CODE}, "hlsim_module": hlsim.__file__,
         "hlsim_sha256": _sha_file(Path(hlsim.__file__).parent / next(x.name for x in Path(hlsim.__file__).parent.iterdir()
                                                                       if x.suffix == ".pyd")),
         "env_config": env, "env_diff_vs_first_pilot": diff, **same,
         "checks_sha256": _sha_file(OUT / "checks.json"),
         "git_head": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
         "frozen_utc": now()}
    dst = OUT / "plan.json"
    if dst.exists():
        old = _j(dst)
        skip = ("frozen_utc", "git_head")
        if {k: v for k, v in old.items() if k not in skip} != json.loads(json.dumps({k: v for k, v in p.items() if k not in skip})):
            raise RuntimeError("plan.json exists with different content")
        return old
    _jw(p, dst)
    _jw(p, REPORT / "plan.json")
    return p


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m trilevel_v1.rl.t136_ppo_cont")
    ap.add_argument("cmd", choices=["check", "freeze", "train", "report"])
    ap.add_argument("--worker")
    ap.add_argument("--only")
    a = ap.parse_args(argv)
    from trilevel_v1.featgen.campaign4 import high_qos
    high_qos()
    if a.cmd == "check":
        from .cont_check import check
        print(json.dumps(check(only=a.only), indent=1, default=str)[:8000])
    elif a.cmd == "freeze":
        freeze()
    elif a.cmd == "train":
        train(a.worker)
    else:
        from .t136_ppo_cont_report import report
        report()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
