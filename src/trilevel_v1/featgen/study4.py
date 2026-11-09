"""One generator study with one optimizer on one case (docs/feature_generators_contract.md §22): batches of proposals ->
parallel v4 evaluation of the new unique canonical configurations -> results told in proposal order, until `budget`
unique valid evaluations. Checkpoint (JSON, atomic): every batch with its proposals (written BEFORE evaluation), the
finished configuration records (s0..s3, penalty, score_v4, timings, order, completion time), the finished variants of
configurations still in progress (resume inside the four variants), cumulative wall time and the confirmation of the
winners. A restored run replays its batches through the optimizer (proposals compared key by key) and continues with
identical proposals; a larger budget continues the same history (128 -> 256 -> 512 -> 1024 are prefixes of one run).
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from hlhist.io import atomic_write_json

from . import eval4, metric4, opt4

STUDY4_VERSION = "study4-1.0"


def run_key(case, family, method, seed, cfg) -> str:
    return hashlib.sha1(json.dumps({"scope": case.scope, "family": family, "method": method, "seed": int(seed),
                                    "settings": opt4.settings(method, family, cfg),
                                    "space": cfg["domains"]["families"][family],
                                    "fixed": cfg["domains"].get("fixed", {}).get(family, {}),
                                    "version": STUDY4_VERSION}, sort_keys=True).encode()).hexdigest()[:16]


def _slim(p: dict) -> dict:
    return {k: p[k] for k in ("key", "raw", "params", "reject", "mode", "number", "dists", "batch", "parent",
                              "generation") if k in p}


def n_valid(rec) -> int:
    return sum(1 for e in rec["evals"].values() if e.get("score_v4") is not None)


def run_study(case, evaluator, family: str, method: str, seed: int, budget: int, path: Path, cfg: dict,
              stop_after_variants: int | None = None, log=print, confirm_at=(), save_every_s: float = 5.0,
              deadline: float | None = None, max_proposal_factor: float | None = None,
              progress: dict | None = None) -> dict:
    """`max_proposal_factor` (campaign rule: 20): when the proposals made reach factor x budget before the budget of
    unique valid evaluations is reached, the study stops with status STALLED (diagnosis; never a score, never a larger
    number of attempts). `deadline` (time.time() epoch): after it no new batch is proposed and no new evaluation starts; finished
    variants / configurations are checkpointed, status PARTIAL_TIME_LIMIT (resumable by a later explicit run;
    never resumed automatically), confirmations not yet computed are skipped (recorded in `confirm_skipped`)."""
    path = Path(path)
    key = run_key(case, family, method, seed, cfg)
    if path.exists():
        rec = json.loads(path.read_text())
        if rec["run_key"] != key:
            raise RuntimeError(f"{path}: run key {rec['run_key']} != {key} (other case / settings): refusing to mix")
    else:
        rec = {"run_key": key, "version": STUDY4_VERSION, "scope": case.scope, "oracle": case.oracle,
               "case": case.label, "base_plus_hash": case.bp_hash, "family": family, "method": method,
               "seed": int(seed), "settings": opt4.settings(method, family, cfg), "metric4": metric4.METRIC4_VERSION,
               "shifts": case.sm.shifts, "confirm_shifts": case.sm.confirm_shifts, "workers": evaluator.workers,
               "batches": [], "evals": {}, "partial": {}, "wall_s": 0.0, "propose_s": 0.0, "tell_s": 0.0,
               "sessions": 0, "status": "RUNNING", "confirm": {}, "winners": {}}
    rec["sessions"] += 1
    rec.setdefault("budget_history", []).append(int(budget))
    t_sess = time.perf_counter()
    wall0 = float(rec["wall_s"])
    last_save = [time.perf_counter()]

    def now():
        return wall0 + (time.perf_counter() - t_sess)

    def save(force=False):
        if force or time.perf_counter() - last_save[0] >= save_every_s:
            rec["wall_s"] = now()
            atomic_write_json(rec, path)
            last_save[0] = time.perf_counter()

    # ---- restore by replay
    m = opt4.make(method, family, cfg, seed)
    pending = None
    for b in rec["batches"]:
        t0 = time.perf_counter()
        props = m.propose()
        if [p["key"] for p in props] != [p["key"] for p in b["proposals"]]:
            raise RuntimeError(f"{path}: replay of batch {b['b']} proposes other configurations: refusing to continue")
        if b["status"] == "TOLD":
            m.tell(props, b["values"])
        else:
            pending = (b, props)
        rec.setdefault("replay_s", 0.0)
        rec["replay_s"] += time.perf_counter() - t0
    if progress is not None:                                 # live counter for the campaign status (read-only use)
        progress["n_valid"] = n_valid(rec)
    stopped = False
    time_limit = False
    n_sess = [0]                                             # variants finished in this session (interruption test)
    while True:
        if n_valid(rec) >= budget and pending is None:
            break
        if deadline is not None and time.time() >= deadline:
            stopped = time_limit = True
            break
        n_prop = sum(len(x["proposals"]) for x in rec["batches"])
        if pending is None and max_proposal_factor is not None and n_prop >= max_proposal_factor * budget:
            rec["status"] = "STALLED"
            rec["stalled"] = {"proposals": n_prop, "n_valid": n_valid(rec), "budget": int(budget),
                              "factor": max_proposal_factor}
            save(force=True)
            return rec
        if pending is None:
            t0 = time.perf_counter()
            props = m.propose()
            dt = time.perf_counter() - t0
            rec["propose_s"] += dt
            b = {"b": len(rec["batches"]), "proposals": [_slim(p) for p in props], "status": "PENDING",
                 "propose_s": dt, "t_proposed": now()}
            rec["batches"].append(b)
            save(force=True)                                 # plan stored before any evaluation
            pending = (b, props)
        b, props = pending
        earlier = {k for k, e in rec["evals"].items() if e["batch"] < b["b"]}
        n_eval_before = len(earlier)
        nv_before = sum(1 for k in earlier if rec["evals"][k].get("score_v4") is not None)
        cands, seen = [], set()                              # new unique configurations of the batch, proposal order
        for p in props:
            if p["reject"] or p["key"] in earlier or p["key"] in seen:
                continue
            seen.add(p["key"])
            cands.append(p)
        order = {p["key"]: n_eval_before + i for i, p in enumerate(cands)}
        over = []
        while True:
            # prefix of the candidates that can still reach the budget (generator failures do not count as valid)
            sel, cnt = [], nv_before
            for p in cands:
                if cnt >= budget:
                    break
                sel.append(p)
                e = rec["evals"].get(p["key"])
                cnt += 1 if (e is None or e.get("score_v4") is not None) else 0
            over = [p["key"] for p in cands[len(sel):]]
            need = [p for p in sel if p["key"] not in rec["evals"]]
            if not need:
                break
            items = [{"key": p["key"], "family": family, "params": p["params"],
                      "done": {int(v): r for v, r in rec["partial"].get(p["key"], {}).items()}} for p in need]

            def on_variant(k, v, r):
                rec["partial"].setdefault(k, {})[str(v)] = r
                n_sess[0] += 1
                save()

            def on_config(k, r):
                c = eval4.compact(r)
                c.update(order=order[k], batch=b["b"], t_done=now())
                rec["evals"][k] = c
                rec["partial"].pop(k, None)
                if progress is not None:
                    progress["n_valid"] = progress.get("n_valid", 0) + (1 if c.get("score_v4") is not None else 0)
                    progress["n_done_session"] = progress.get("n_done_session", 0) + 1
                save()
            left = None if stop_after_variants is None else stop_after_variants - n_sess[0]
            if left is not None and left <= 0:
                stopped = True
                break
            res = evaluator.run(items, on_variant=on_variant, on_config=on_config, stop_after_variants=left,
                                deadline=deadline)
            b.setdefault("eval", []).append(res["stats"])
            if res["stats"]["stopped"]:
                stopped = True
                time_limit = bool(res["stats"].get("time_limit"))
                break
        if stopped:
            break
        if over:
            b["over_budget"] = over                          # stays PENDING: a larger budget continues it
            break
        t0 = time.perf_counter()
        values = [None if p["reject"] else rec["evals"].get(p["key"], {}).get("score_v4") for p in props]
        m.tell(props, values)
        dt = time.perf_counter() - t0
        rec["tell_s"] += dt
        b.update(status="TOLD", values=values, tell_s=dt, t_told=now(),
                 duplicates=sum(1 for p in props if not p["reject"] and p["key"] not in order),
                 rejected=sum(1 for p in props if p["reject"]))
        pending = None
        save(force=True)
    if stopped:
        rec["status"] = "PARTIAL_TIME_LIMIT" if time_limit else "PARTIAL"
        if time_limit:
            rec.setdefault("time_limit_stops", []).append({"t": now(), "n_valid": n_valid(rec)})
        save(force=True)
        return rec
    rec["status"] = "BUDGET_REACHED"
    rec["n_valid"] = n_valid(rec)
    # ---- confirmation of the winners (never told to the optimizer)
    for c in confirm_at:
        if c > budget:
            continue
        ok = [e for e in rec["evals"].values() if e.get("score_v4") is not None and e["order"] < c]
        if not ok:
            continue
        w = max(ok, key=lambda e: (e["score_v4"], -e["order"]))
        rec["winners"][str(c)] = w["key"]
        if w["key"] not in rec["confirm"]:
            if deadline is not None and time.time() >= deadline:
                rec.setdefault("confirm_skipped", []).append(c)
                continue
            r = evaluator.run([{"key": w["key"], "family": family, "params": w["params"]}], confirm=True,
                              deadline=deadline)
            if r["stats"].get("time_limit") or r["records"][w["key"]].get("status") == "PENDING":
                rec.setdefault("confirm_skipped", []).append(c)
                continue
            rec["confirm"][w["key"]] = eval4.compact(r["records"][w["key"]])
    save(force=True)
    return rec


def curve(rec: dict, points=(32, 64, 128, 256, 512, 1024)) -> dict:
    """Best score_v4 after n unique evaluations (proposal order) and the cumulative wall time at which each was
    reached (completion times)."""
    ev = sorted(rec["evals"].values(), key=lambda e: e["order"])
    best, out, by_t = None, {}, []
    for i, e in enumerate(ev, 1):
        v = e.get("score_v4")
        if v is not None and (best is None or v > best):
            best = v
        if i in points:
            out[i] = best
    tb = None
    for e in sorted(ev, key=lambda e: e["t_done"]):
        v = e.get("score_v4")
        if v is not None and (tb is None or v > tb):
            tb = v
            by_t.append((e["t_done"], v))
    return {"by_n": out, "by_time": by_t}
