"""Optimizer comparison v4 (config `comparison_v4`, contract §22): for every (Oracle, generator) on the frozen BASE case,
random_refine vs tpe vs ga with seeds 37 / 38 / 39, each study up to 512 unique valid evaluations (128 / 256 / 512 are
prefixes of one run), the same score_v4, space, canonical form and fixed shifts; extension to 1024 only by the frozen
rule; then the larger BASE+ check on three representative generators (f4_h0, BASEPLUS_V3). One study at a time on the
whole worker pool; the order of studies rotates the methods so that none is always first / last.

    PYTHONPATH=src .venv/Scripts/python.exe -m trilevel_v1.featgen.compare4 [--phase main|extend|baseplus|all]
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


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="all", choices=["main", "extend", "baseplus", "all"])
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--reduced", action="store_true", help="reduced plan of config comparison_v4.reduced_plan")
    a = ap.parse_args(argv)
    cfg = gen3.config()
    c = cfg["comparison_v4"]
    W = int(a.workers or c["workers"])
    log = lambda s: print(time.strftime("%H:%M:%S"), s, flush=True)     # noqa: E731
    fams = list(FAMILIES)
    if a.reduced:
        rp = c["reduced_plan"]
        for step in rp["steps"]:
            items = plan(cfg, step["oracles"], fams, step["seeds"], c["methods"])
            run_grouped(cfg, c["case"], items, int(step["budget"]), int(rp["workers_per_study"]), log,
                        confirm_at=tuple(b for b in (128, 256) if b <= int(step["budget"])))
        return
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


if __name__ == "__main__":
    main()
