"""Oracle partitions of the architecture study (configs/rl_arch_study_v1.json): exact paths of t221 and t68 on the
solve ranges of the two splits, the check that the worktree solver reproduces the stored full-development path, and
the alignment of the stored path with the stored labels.

    python -m trilevel_v1.rl.arch_oracle solve      # verify + split partitions (cached, resumable)
    python -m trilevel_v1.rl.arch_oracle table      # summary json

Solver and parameters are those of trilevel_full_oracle_v4 (extopt.teacher.reference / fold_references: exact mtm_v2
optimum of (K = floor(f * D) of the range, h_min) from FLAT / 10 000 USDC, replay-checked). Only the output root
changes (data/rl/runs/arch_study_v1/oracle); the v4 study directory is read, never written.

Per (teacher, split, part) the partition file holds, for every decision row t of its solve range [a, b) (global
development rows): side before the decision side[t] (after the fills at the open of t), side after side[t + 1], and
the entry fill price of the position held before the decision (NaN when flat).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from . import data as rldata
from . import features as RF

CFG = Path("configs/rl_arch_study_v1.json")
OUT = rldata.RL_ROOT / "runs" / "arch_study_v1" / "oracle"
NS_MIN = 60 * 10 ** 9


def _j(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def _jw(obj, p: Path) -> None:
    from hlhist.io import atomic_write_json
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(obj, p)


def save_npz(p: Path, arrays: dict) -> None:
    """Compressed NPZ, written atomically (result file: an I/O error propagates)."""
    import os
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, p)


def cfg_study() -> dict:
    return _j(CFG)


def ns(s: str) -> int:
    return int(np.datetime64(s.replace("Z", ""), "ns").astype(np.int64))


def solver_cfg() -> dict:
    from trilevel_v1.extopt import next_study as NX
    c = NX.config()
    c["run"] = {"root": "data/rl/runs/arch_study_v1", "run_label": "oracle", "shared_subdir": "oracle"}
    return c


def trial_params(name: str) -> tuple[dict, str]:
    from trilevel_v1.extopt import space as S
    tr = {t["name"]: t for t in _j(RF.MAIN_ROOT / RF.STUDY / "trials.json")["trials"]}[name]
    return S.from_record(tr["params"]), tr["teacher_id"]


def _side_entry(g, m, trades, a: int) -> tuple[np.ndarray, np.ndarray]:
    """side[t] for t in [0, n_sub] (n_sub + 1 values: the last one = after the final open) and the entry price of
    the position held at t (sub-grid rows; global row = a + t)."""
    from trilevel_v1.oracle_action_targets import reference_states
    st = reference_states(g, trades)
    side = st["side"].astype(np.int8)
    ent = st["entry"].astype(np.int64)
    opn = np.asarray(m.open, np.float64)
    px = np.where(ent >= 0, opn[a + np.maximum(ent, 0)], np.nan)
    return side, px


def verify_full(c, grid, p: dict, tid: str, log=print) -> dict:
    """Solve the full-development reference again with the worktree code (separate cache) and compare its trades
    with the stored v4 path; then check the stored path against the stored labels' source_class."""
    import polars as pl
    from trilevel_v1.extopt import teacher as T
    from trilevel_v1.target_eng.soft_labels import side_class
    man = _j(RF.MAIN_ROOT / RF.STUDY / "teachers" / tid / "fold0" / "labels" / "manifest.json")
    src = man["source"]
    K = T.fold_K(p, grid.history_ns, grid.holdout_ns)
    t0 = time.perf_counter()
    r = T.reference(c, grid, 0, grid.n, "verify_full", K, p["h_min"], 14, True, True, log)
    sec = time.perf_counter() - t0
    stored = pl.read_parquet(RF.MAIN_ROOT / src["cache_object"]["trades"])
    mine = pl.DataFrame({k: np.asarray([t[k] for t in r["trades"]]) for k in ("entry", "exit", "side")})
    same = (stored.height == mine.height
            and np.array_equal(stored["entry_idx"].to_numpy(), mine["entry"].to_numpy())
            and np.array_equal(stored["exit_idx"].to_numpy(), mine["exit"].to_numpy())
            and np.array_equal(stored["side"].to_numpy(), mine["side"].to_numpy()))
    side, _ = _side_entry(r["g"], grid.m, r["trades"], 0)
    lab = pl.read_parquet(RF.MAIN_ROOT / RF.STUDY / "teachers" / tid / "fold0" / "labels" / "labels.parquet")
    L = lab.height
    sc = lab["source_class"].to_numpy()
    align = bool(np.array_equal(side_class(side[1:L + 1]), sc))
    dec = lab["decision_ns"].to_numpy()
    time_ok = bool(np.array_equal(dec, grid.t_ns[:L]))
    # a change of side between rows t and t + 1 coincides with a trade entry / exit at the open of t + 1
    ch = np.flatnonzero(side[1:L + 1] != side[:L]) + 1
    opens = set(stored["entry_idx"].to_list()) | {int(x) for x, term in zip(stored["exit_idx"].to_list(),
                                                                           stored["terminal"].to_list()) if not term}
    ev_ok = bool(set(ch.tolist()) <= opens)
    out = {"K": K, "h_min": p["h_min"], "status": r["status"], "n_trades": r["n_trades"],
           "objective": r["objective"], "stored_K": src["K"], "stored_n_trades": src["n_trades"],
           "stored_objective": src["objective"], "trades_identical": bool(same), "solve_s": round(sec, 1),
           "labels_rows": L, "labels_source_class_equals_path_side_t_plus_1": align,
           "labels_decision_ns_equals_minute_start_t": time_ok, "side_changes_at_trade_opens": ev_ok,
           "n_side_changes": int(len(ch))}
    log(json.dumps(out))
    return out


def solve(log=print) -> dict:
    from trilevel_v1.extopt import common as C
    from trilevel_v1.extopt import market as M
    from trilevel_v1.extopt import teacher as T
    sc = cfg_study()["research_parameters"]
    c = solver_cfg()
    t0 = time.perf_counter()
    grid = M.DevGrid(C.expanding_config(c))
    log(f"grid {grid.n} rows, {grid.seconds:.1f}s")
    res = {"schema": "rl-arch-oracle-1.0", "grid": {"n": grid.n, "history_ns": grid.history_ns,
                                                    "holdout_ns": grid.holdout_ns, "warm": grid.warm},
           "teachers": {}}
    for name in sc["teachers"]:
        p, tid = trial_params(name)
        if tid != sc["teachers"][name]["teacher_id"]:
            raise RuntimeError(f"{name}: teacher id {tid}")
        rec = {"teacher_id": tid, "params": {k: p[k] for k in ("f_mode", "f", "h_min", "tau", "W")},
               "verify_full": verify_full(c, grid, p, tid, log), "parts": {}}
        if not rec["verify_full"]["trades_identical"]:
            raise RuntimeError(f"{name}: worktree solver does not reproduce the stored path")
        for sname, sp in ((k, v) for k, v in sc["splits"].items() if not k.startswith("_")):
            fold = {"train": [ns(sp["train"][0]), ns(sp["train"][1])], "valid": [ns(sp["train"][1]),
                                                                                 ns(sp["valid"][1])]}
            tr, va = T.fold_references(c, grid, p, fold, threads=14, compute=True, with_grid=True, log=log)
            for part, r in (("train", tr), ("valid", va)):
                a, b = r["rows"]
                side, px = _side_entry(r["g"], grid.m, r["trades"], a)
                n_sub = b - a
                if len(side) < n_sub:
                    raise RuntimeError("reference_states length")
                # decision rows t = a .. b - 2 (label row t + 1 < b)
                f = OUT / "partitions" / f"{name}_{sname}_{part}.npz"
                arr = {"row": np.arange(a, b - 1, dtype=np.int64), "side_before": side[:n_sub - 1].astype(np.int8),
                       "side_after": side[1:n_sub].astype(np.int8), "entry_px_before": px[:n_sub - 1],
                       "close": np.asarray(grid.m.close, np.float64)[a:b - 1]}
                save_npz(f, arr)
                chg = arr["side_before"] != arr["side_after"]
                rec["parts"][f"{sname}_{part}"] = {
                    "rows": [int(a), int(b)], "utc": [str(np.datetime64(grid.history_ns + a * NS_MIN, "ns")),
                                                      str(np.datetime64(grid.history_ns + b * NS_MIN, "ns"))],
                    "K": r["requested_K"], "K_used": r["K"], "h_min": r["h_eff"], "status": r["status"],
                    "n_trades": r["n_trades"], "objective": r["objective"], "log_opt": r.get("log_opt"),
                    "alias_of": r.get("alias_of"), "solve_s": r.get("seconds"), "file": C.rel(f),
                    "source_file": r["file"], "source_sha256": r["source_sha256"], "n_changes": int(chg.sum())}
                log(json.dumps({"teacher": name, "part": f"{sname}_{part}", **{k: rec["parts"][f"{sname}_{part}"][k]
                                for k in ("K", "status", "n_trades", "n_changes")}}))
        res["teachers"][name] = rec
    res["wall_s"] = round(time.perf_counter() - t0, 1)
    _jw(res, OUT / "oracle.json")
    return res


def load_part(name: str, split: str, part: str) -> dict:
    z = np.load(OUT / "partitions" / f"{name}_{split}_{part}.npz")
    return {k: z[k] for k in z.files}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["solve", "table"])
    a = ap.parse_args(argv)
    if a.cmd == "solve":
        solve()
    else:
        print(json.dumps(_j(OUT / "oracle.json"), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
