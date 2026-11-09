"""Optimizer comparison v4 (config `comparison_v4`, contract §22): for every (Oracle, generator) on the frozen BASE case,
random_refine vs tpe vs ga with seeds 37 / 38 / 39, each study up to 512 unique valid evaluations (128 / 256 / 512 are
prefixes of one run), the same score_v4, space, canonical form and fixed shifts; extension to 1024 only by the frozen
rule; then the larger BASE+ check on three representative generators (f4_h0, BASEPLUS_V3). One study at a time on the
whole worker pool; the order of studies rotates the methods so that none is always first / last.

Modes (2026-11-09): without arguments NOTHING runs (status only). `--short` = the short, time-limited comparison of
config comparison_v4.short_test (the only mode for routine use). `--reduced` runs only the non-optional steps of
reduced_plan; an optional step needs `--include-optional` or `--step N`. `--phase ...` = the original full plan
(superseded; explicit only). Larger plans need a user decision.

    PYTHONPATH=src .venv/Scripts/python.exe -m trilevel_v1.featgen.compare4 --short
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from hlhist.io import atomic_write_json

from . import data, eval4, gen3, opt4, study4

FAMILIES = ("MA", "MACD", "BB", "KC", "ADX", "STOCH", "CHAIKIN", "VP", "RP")


def root(cfg) -> Path:
    return data.ROOT / cfg["output"]["search_root_v4"] / "compare"


def study_path(cfg, oracle, case_label, fam, method, seed) -> Path:
    return root(cfg) / oracle / case_label / f"{fam}_{method}_s{seed}.json"


def plan(cfg, oracles, families, seeds, methods) -> list[tuple]:
    out = []
    for si, seed in enumerate(seeds):
        for oracle in oracles:
            for fi, fam in enumerate(families):
                r = (si + fi) % len(methods)
                for m in methods[r:] + methods[:r]:
                    out.append((oracle, fam, m, seed))
    return out


def run_list(cfg, case_kind, items, budget, workers, log, confirm_at):
    cases = {}
    done = 0
    for oracle, fam, method, seed in items:
        p = study_path(cfg, oracle, case_kind, fam, method, seed)
        if p.exists():
            r = json.loads(p.read_text())
            if r["status"] == "BUDGET_REACHED" and r.get("n_valid", 0) >= budget and \
                    all(str(c) in r["winners"] for c in confirm_at if c <= budget):
                done += 1
                continue
        if oracle not in cases:
            cases.clear()                                    # one case in memory at a time
            log(f"case {oracle}/{case_kind} ...")
            cases[oracle] = eval4.Case(oracle, cfg, eval4.base_plus_spec(oracle, case_kind), label=case_kind,
                                       log=lambda *a: None)
        case = cases[oracle]
        ev = eval4.Evaluator(case, workers)
        t0 = time.perf_counter()
        r = study4.run_study(case, ev, fam, method, seed, budget, p, cfg, confirm_at=confirm_at, log=log)
        done += 1
        c = study4.curve(r)
        log(f"[{done}/{len(items)}] {oracle} {case_kind} {fam} {method} s{seed}: {r['n_valid']} valid, best "
            f"{ {k: round(v, 5) if v is not None else None for k, v in c['by_n'].items()} }, "
            f"{time.perf_counter() - t0:.0f}s")


def run_grouped(cfg, case_kind, items, budget, workers, log, confirm_at):
    """Reduced plan: the three methods of one (Oracle, generator, seed) run CONCURRENTLY, each on its own pool of
    `workers` threads (measured 2026-11-09: 3 x 5 threads = 1.57x the completed evaluations per second of one study on
    8 threads, because TPE / GA batches leave workers idle); the three methods share the same machine load, so the
    time view stays comparable between them. Results are identical to the sequential mode (deterministic studies)."""
    import threading
    groups = {}
    for oracle, fam, method, seed in items:
        groups.setdefault((oracle, fam, seed), []).append(method)
    case = {"o": None, "c": None}
    for gi, ((oracle, fam, seed), methods) in enumerate(groups.items(), 1):
        if case["o"] != oracle:
            case["c"] = None
            log(f"case {oracle}/{case_kind} ...")
            case["c"] = eval4.Case(oracle, cfg, eval4.base_plus_spec(oracle, case_kind), label=case_kind,
                                   log=lambda *a: None)
            case["o"] = oracle
        c = case["c"]
        t0 = time.perf_counter()
        errs = []

        def one(m):
            try:
                study4.run_study(c, eval4.Evaluator(c, workers), fam, m, seed, budget,
                                 study_path(cfg, oracle, case_kind, fam, m, seed), cfg, confirm_at=confirm_at)
            except Exception as e:                           # surfaced after the group, never swallowed
                errs.append((m, e))
        th = [threading.Thread(target=one, args=(m,)) for m in methods]
        for x in th:
            x.start()
        for x in th:
            x.join()
        if errs:
            raise RuntimeError(f"group {oracle} {fam} s{seed}: {errs}")
        log(f"[{gi}/{len(groups)}] {oracle} {case_kind} {fam} s{seed} {methods}: {time.perf_counter() - t0:.0f}s")


def extension_cases(cfg, oracles, families, seeds, methods) -> list[dict]:
    """Frozen rule of comparison_v4.extend_rule applied to the 512 results."""
    out = []
    for oracle in oracles:
        for fam in families:
            med = {}
            rng_ = {}
            for m in methods:
                b256, b512 = [], []
                for s in seeds:
                    p = study_path(cfg, oracle, cfg["comparison_v4"]["case"], fam, m, s)
                    if not p.exists():
                        break
                    c = study4.curve(json.loads(p.read_text()), points=(256, 512))["by_n"]
                    b256.append(c.get(256))
                    b512.append(c.get(512))
                if len(b512) != len(seeds) or None in b512 or None in b256:
                    continue
                med[m] = (statistics.median(b256), statistics.median(b512))
                rng_[m] = max(b512) - min(b512)
            if len(med) != len(methods):
                continue
            ranked = sorted(methods, key=lambda m: -med[m][1])
            lead, second = ranked[0], ranked[1]
            grow = med[lead][1] - med[lead][0]
            a = grow > 0.10 * abs(med[lead][1]) and grow > 1e-4
            b = (med[lead][1] - med[second][1]) < max(rng_[lead], rng_[second])
            out.append({"oracle": oracle, "family": fam, "extend": bool(a or b), "growth_256_512": grow,
                        "lead": lead, "second": second, "median_512": {m: med[m][1] for m in methods},
                        "seed_range_512": rng_, "reason": ("growth" if a else "") + (" ambiguous" if b else "")})
    return out




# ------------------------------------------------------------------------------------------------ short test (2026-11-09)
def short_root(cfg, exec_id: str) -> Path:
    """Results of the short test: for the default arithmetic ('cpu-f64') the studies live in the ordinary compare
    tree (same scope / run keys as the earlier studies -> the finished MA runs are prefixes); any other execution id
    gets its own tree (never mixed with the float64 results)."""
    base = data.ROOT / cfg["output"]["search_root_v4"]
    return base / "compare" if exec_id == "cpu-f64" else base / f"compare_{exec_id}"


def _exec_args(exec_id: str) -> tuple[str, str]:
    if exec_id.endswith("+zf32"):
        return exec_id[:-5], "float32"
    return exec_id, "float64"


def study_stats(rec: dict, budget: int, points) -> dict:
    """Best score_v4 after the first n VALID evaluations (proposal order) for n in points, counts of failed
    generators inside the first `budget` valid evaluations, duplicates / rejected proposals of told batches, the
    cumulative study time at which the budget was reached."""
    ev = sorted(rec["evals"].values(), key=lambda e: e["order"])
    best, by_n, nv, t_at, winner = None, {}, 0, None, None
    failed = 0
    for e in ev:
        v = e.get("score_v4")
        if nv >= budget:
            break
        if v is None:
            failed += 1
            continue
        nv += 1
        if best is None or v > best:
            best, winner = v, e["key"]
        if nv in points:
            by_n[nv] = best
        if nv == budget:
            t_at = e.get("t_done")
    told = [b for b in rec["batches"] if b["status"] == "TOLD"]
    return {"n_valid": nv, "best_by_n": by_n, "best": best, "winner": winner, "failed_generator": int(failed),
            "duplicates": int(sum(b.get("duplicates", 0) for b in told)),
            "rejected": int(sum(b.get("rejected", 0) for b in told)), "batches_told": len(told),
            "t_at_budget_s": t_at, "status": rec["status"], "wall_s_record": rec.get("wall_s"),
            "workers": rec.get("workers"), "sessions": rec.get("sessions")}


def best_at(rec: dict, n: int):
    st = study_stats(rec, n, (n,))
    return st["best"] if st["n_valid"] >= n else None


def _reusable(r: dict, key: str, budget: int) -> bool:
    """A finished LONGER run with the same run key whose @budget winner is already confirmed: read only."""
    w = r.get("winners", {}).get(str(budget))
    return (r["run_key"] == key and r["status"] == "BUDGET_REACHED" and study4.n_valid(r) > budget
            and w is not None and w in r.get("confirm", {}))


def run_short(cfg, log, limit_s: float | None = None, families=None) -> dict:
    """Short optimizer comparison (config comparison_v4.short_test): one Oracle, frozen BASE, the listed generators in
    the listed order, the three methods of one generator CONCURRENTLY (3 x workers_per_study threads), one seed, a
    budget of unique valid evaluations per study (comparison points = prefixes), confirmation of the @budget winner
    only. One common wall-clock limit for everything (case preparation, studies, confirmations): after it no new
    batch / evaluation starts, checkpoints are written and the remaining studies are reported as not run; nothing
    is resumed automatically. Finished longer studies with the same run key are reused read-only (prefix)."""
    import threading
    st = cfg["comparison_v4"]["short_test"]
    limit = float(limit_s if limit_s is not None else st["time_limit_s"])
    exec_id = st["exec_id"]
    prec, fdt = _exec_args(exec_id)
    fams = list(families or st["families"])
    methods, seed, budget = list(st["methods"]), int(st["seed"]), int(st["budget"])
    points = tuple(int(x) for x in st["points"])
    W = int(st["workers_per_study"])
    oracle, kind = st["oracle"], st["case"]
    t_start = time.time()
    deadline = t_start + limit
    rroot = short_root(cfg, exec_id)
    out_dir = data.ROOT / cfg["output"]["search_root_v4"] / "short_test" / exec_id
    out_dir.mkdir(parents=True, exist_ok=True)
    plan_rec = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "time_limit_s": limit, "exec_id": exec_id,
                "oracle": oracle, "case": kind, "families": fams, "methods": methods, "seed": seed, "budget": budget,
                "points": list(points), "workers_per_study": W,
                "results_root": rroot.relative_to(data.ROOT).as_posix(),
                "cases": [{"family": f, "method": m,
                           "path": (rroot / oracle / kind / f"{f}_{m}_s{seed}.json").relative_to(data.ROOT).as_posix()}
                          for f in fams for m in methods]}
    atomic_write_json(plan_rec, out_dir / "plan.json")            # written BEFORE any evaluation
    log(f"short test {exec_id}: {fams} x {methods}, seed {seed}, budget {budget}, limit {limit:.0f}s")
    t0 = time.perf_counter()
    case = eval4.Case(oracle, cfg, eval4.base_plus_spec(oracle, kind), label=kind, log=lambda *a: None,
                      precision=prec, feature_dtype=fdt)
    summary = {"plan": plan_rec, "case_prepare_s": time.perf_counter() - t0, "case_scope": case.scope,
               "metric_exec": case.sm.exec_id, "families": {}, "not_run": []}
    log(f"case ready {summary['case_prepare_s']:.1f}s scope {case.scope}")
    for fam in fams:
        if time.time() >= deadline:
            summary["not_run"] += [[fam, m] for m in methods]
            continue
        paths = {m: rroot / oracle / kind / f"{fam}_{m}_s{seed}.json" for m in methods}
        reused, todo = {}, []
        for m in methods:
            p = paths[m]
            if p.exists():
                r = json.loads(p.read_text())
                if _reusable(r, study4.run_key(case, fam, m, seed, cfg), budget):
                    reused[m] = r
                    continue
            todo.append(m)
        tg = time.perf_counter()
        errs, recs = [], dict(reused)

        def one(m):
            try:
                recs[m] = study4.run_study(case, eval4.Evaluator(case, W), fam, m, seed, budget, paths[m], cfg,
                                           confirm_at=(budget,), deadline=deadline, log=lambda *a: None)
            except Exception as e:                            # surfaced after the group, never swallowed
                errs.append((m, repr(e)))
        th = [threading.Thread(target=one, args=(m,)) for m in todo]
        for x in th:
            x.start()
        for x in th:
            x.join()
        group_wall = time.perf_counter() - tg
        if errs:
            raise RuntimeError(f"short test {fam}: {errs}")
        fr = {"group_wall_s": group_wall, "concurrent_methods": todo, "reused_methods": sorted(reused),
              "methods": {}}
        for m in methods:
            r = recs[m]
            s = study_stats(r, budget, points)
            w = r.get("winners", {}).get(str(budget))
            s.update(reused=m in reused, winner_at_budget=w, confirm=r.get("confirm", {}).get(w) if w else None,
                     confirm_skipped=r.get("confirm_skipped"), settings=r["settings"],
                     best_at_512_info=best_at(r, 512) if m in reused else None,
                     time_limit_stops=r.get("time_limit_stops"))
            if m == "ga":
                s["ga_pop_size"] = r["settings"].get("pop_size")
                s["ga_generations_told"] = s["batches_told"]
            fr["methods"][m] = s
        ncom = min(fr["methods"][m]["n_valid"] for m in methods)
        fr["common_n"] = ncom
        fr["best_at_common_n"] = {m: best_at(recs[m], ncom) if ncom else None for m in methods}
        summary["families"][fam] = fr
        atomic_write_json(summary, out_dir / "summary.json")
        log(f"{fam}: {group_wall:.0f}s, common n {ncom}, best@n "
            f"{ {m: (round(v, 5) if v is not None else None) for m, v in fr['best_at_common_n'].items()} }, "
            f"reused {sorted(reused)}")
    for fam in st.get("extra_reused_info", []):
        ex = {}
        for m in methods:
            p = data.ROOT / cfg["output"]["search_root_v4"] / "compare" / oracle / kind / f"{fam}_{m}_s{seed}.json"
            if p.exists():
                r = json.loads(p.read_text())
                s = study_stats(r, budget, points)
                w = r.get("winners", {}).get(str(budget))
                s.update(confirm=r.get("confirm", {}).get(w) if w else None, best_at_512_info=best_at(r, 512),
                         note="earlier run (one study at a time, 8 workers, float64); information only, not recomputed")
                ex[m] = s
        summary.setdefault("extra_info", {})[fam] = ex
    summary["total_wall_s"] = time.time() - t_start
    summary["limit_exceeded_s"] = max(0.0, summary["total_wall_s"] - limit)
    summary["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    atomic_write_json(summary, out_dir / "summary.json")
    log(f"short test done in {summary['total_wall_s']:.0f}s (limit {limit:.0f}s); not run: {summary['not_run']}")
    return summary


def reduced_steps(rp: dict, include_optional: bool, steps=None) -> list[dict]:
    """Steps of comparison_v4.reduced_plan to run: explicit step numbers (1-based) if given, else every step that is
    not `optional: true`; optional steps only with include_optional (explicit choice)."""
    all_ = list(rp["steps"])
    if steps:
        bad = [i for i in steps if not 1 <= i <= len(all_)]
        if bad:
            raise SystemExit(f"unknown reduced-plan step(s) {bad}")
        return [all_[i - 1] for i in steps]
    return [s for s in all_ if include_optional or not s.get("optional", False)]


def status_text(cfg) -> str:
    c = cfg["comparison_v4"]
    st = c.get("short_test", {})
    return ("featgen.compare4: nothing is started without an explicit mode.\n"
            f"  --short     short comparison (comparison_v4.short_test: {st.get('oracle')} {st.get('case')}, "
            f"{st.get('families')}, seed {st.get('seed')}, budget {st.get('budget')}, limit {st.get('time_limit_s')} s, "
            f"exec {st.get('exec_id')})\n"
            "  --reduced [--include-optional | --step N]   reduced plan (larger; needs a user decision)\n"
            "  --phase main|extend|baseplus|all             original full plan (superseded; needs a user decision)\n"
            f"reduced plan status: {c.get('reduced_plan', {}).get('status')}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="v4 optimizer comparison; without arguments only prints the status")
    ap.add_argument("--short", action="store_true", help="short test of comparison_v4.short_test (time-limited)")
    ap.add_argument("--limit-s", type=float, default=None, help="override of the short-test wall-clock limit")
    ap.add_argument("--families", default=None, help="comma list (short-test subset)")
    ap.add_argument("--reduced", action="store_true", help="reduced plan of config comparison_v4.reduced_plan")
    ap.add_argument("--include-optional", action="store_true", help="also run the optional reduced-plan steps")
    ap.add_argument("--step", type=int, action="append", default=None, help="only this reduced-plan step (1-based)")
    ap.add_argument("--phase", default=None, choices=["main", "extend", "baseplus", "all"],
                    help="original full plan (explicit only)")
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args(argv)
    cfg = gen3.config()
    c = cfg["comparison_v4"]
    log = lambda s: print(time.strftime("%H:%M:%S"), s, flush=True)     # noqa: E731
    if not (a.short or a.reduced or a.phase):
        print(status_text(cfg))
        return None
    if sum(bool(x) for x in (a.short, a.reduced, a.phase)) > 1:
        raise SystemExit("choose exactly one of --short / --reduced / --phase")
    if a.short:
        return run_short(cfg, log, a.limit_s, a.families.split(",") if a.families else None)
    W = int(a.workers or c["workers"])
    fams = list(FAMILIES)
    if a.reduced:
        rp = c["reduced_plan"]
        for step in reduced_steps(rp, a.include_optional, a.step):
            items = plan(cfg, step["oracles"], fams, step["seeds"], c["methods"])
            run_grouped(cfg, c["case"], items, int(step["budget"]), int(rp["workers_per_study"]), log,
                        confirm_at=tuple(b for b in (128, 256) if b <= int(step["budget"])))
        return None
    if a.phase in ("main", "all"):
        items = plan(cfg, c["oracles"], fams, c["seeds"], c["methods"])
        run_list(cfg, c["case"], items, max(c["budgets"]), W, log, confirm_at=tuple(c["budgets"]))
    if a.phase in ("extend", "all"):
        ext = extension_cases(cfg, c["oracles"], fams, c["seeds"], c["methods"])
        atomic_write_json({"rule": c["extend_rule"], "cases": ext}, root(cfg) / "extension.json")
        sel = [(e["oracle"], e["family"]) for e in ext if e["extend"]]
        log(f"extension to {c['extend_to']}: {sel}")
        items = [x for x in plan(cfg, c["oracles"], fams, c["seeds"], c["methods"]) if (x[0], x[1]) in sel]
        run_list(cfg, c["case"], items, int(c["extend_to"]), W, log,
                 confirm_at=tuple(c["budgets"]) + (int(c["extend_to"]),))
    if a.phase in ("baseplus", "all"):
        bp = c["baseplus_check"]
        items = plan(cfg, [bp["oracle"]], list(bp["families_selected"]), bp["seeds"], c["methods"])
        run_list(cfg, bp["case"], items, max(bp["budgets"]), W, log, confirm_at=tuple(bp["budgets"]))
    return None


if __name__ == "__main__":
    main()
