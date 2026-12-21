"""Integrated Stage-1 v2 selector candidate: rp-2.2 + dynamic budget + diverse top-8 + split val + full-pool rounds.

Leaves all frozen v5 / v8 modules (`profiles.py`, `gen3.py`, `mcmp.py`, `rounds6.py`, `adaptive_rounds.py`)
completely untouched so archived plan hashes and legacy contracts remain bit-identical.
"""
from __future__ import annotations

import copy
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ..extopt import common as C
from . import adaptive_rounds, budget_replay, gen3, mcmp, metric5, opt4, pool_diversity, rounds6, rp_norm, select5, shared_codes

VERSION = "stage1_v2_rp22-1.0"


def split_val_samples(ctx, dev, seed: int, train_small: int, train_large: int, val: int):
    """Build Phase-1 (`train_small`, `val_1`) and Phase-2 (`train_large`, `val_2`) teachers with strictly disjoint val."""
    small = adaptive_rounds.sample(ctx, dev, int(seed), int(train_small), int(val))
    large = adaptive_rounds.sample(ctx, dev, int(seed), int(train_large), int(val))

    audit = []
    for fi, (f1, f2) in enumerate(zip(small.folds, large.folds, strict=True)):
        a, b = f1["val_block"]
        if (a, b) != f2["val_block"] or f1["fold"] != f2["fold"]:
            raise ValueError("mismatched fold calendar between Phase 1 and Phase 2")
        v_all = np.flatnonzero(large.mask[a:b]) + a
        v1 = f1["val"]
        if len(v1) != val:
            raise ValueError(f"fold {f1['fold']}: Phase-1 val size {len(v1)} != {val}")
        keep = ~np.isin(v_all, v1)
        v_rem = v_all[keep]
        if len(v_rem) < val:
            raise ValueError(f"fold {f1['fold']}: only {len(v_rem)} disjoint val rows left for Phase 2 (need {val})")
        material = {
            "rule": "stage1-split-val-v1",
            "seed": int(seed),
            "teacher": "extopt_outer_fold0",
            "fold": int(f1["fold"]),
            "part": "phase2_val",
            "size": int(val),
        }
        v2 = mcmp.strat_sample(v_rem, int(val), mcmp.rng_from(material))
        if len(v2) != val or np.intersect1d(v1, v2).size != 0:
            raise RuntimeError(f"fold {f1['fold']}: Phase-1 and Phase-2 validation rows overlap")
        if not (f2["train"].max() < a <= v2.min() <= v2.max() < b):
            raise RuntimeError(f"fold {f1['fold']}: Phase-2 validation rows outside chronological block")
        f2["val"] = v2
        large.inner[fi].update(
            val_rows=int(len(v2)),
            val_allowed_disjoint=int(len(v_rem)),
            first_val_row=int(v2.min()),
            last_val_row=int(v2.max()),
        )
        audit.append({
            "fold": int(f1["fold"]),
            "val_allowed": int(len(v_all)),
            "phase1_val": int(len(v1)),
            "phase2_val": int(len(v2)),
            "overlap": 0,
        })

    sample_sig = C.sha_obj([
        [metric5.col_hash(f["train"].astype(np.float64)), metric5.col_hash(f["val"].astype(np.float64))]
        for f in large.folds
    ])
    large.signature = dict(large.signature, sample=sample_sig, split_validation="stage1-split-val-v1")
    return small, large, audit


class SharedCodesV2:
    """Compact-layout code builder using one-pass `rp-2.2` (`ReactionBatchV2.run_selected`) for RP."""

    def __init__(self, stage, cols, items, pool, *, key_fn=gen3.key):
        self.bins = stage.cc["bins"]
        self.layout = [(f["fold"], f["train"].copy(), f["a"], f["b"]) for f in stage.folds]
        self.items = [(c["family"], c["key"]) for c in items]
        if len(set(self.items)) != len(items):
            raise ValueError("duplicate candidate")
        rows, local = shared_codes.compact_layout(stage, len(cols["close"]))

        def encode(c):
            family, params = c["family"], c["params"]
            if key_fn(family, params) != c["key"]:
                raise ValueError(f"candidate key mismatch for {family}")
            if family == "RP":
                z = rp_norm.ReactionBatchV2(params).run_selected(cols, rows)
                return rounds6.fold_codes(local, z)
            return rounds6.fold_codes(stage, gen3.make(family, params).run(cols))

        self.codes = list(pool.map(encode, items))

    def check(self, stage):
        if self.bins != stage.cc["bins"]:
            raise ValueError("bin count changed")
        for (k, tr, a, b), f in zip(self.layout, stage.folds, strict=True):
            if (k, a, b) != (f["fold"], f["a"], f["b"]) or not np.array_equal(tr, f["train"]):
                raise ValueError("incompatible training rows or calendar")

    def score(self, stages, pool):
        for stage in stages.values():
            self.check(stage)
        jobs = [
            [pool.submit(rounds6.fold_from_codes, stages[family], i, *pair) for i, pair in enumerate(parts)]
            for (family, _), parts in zip(self.items, self.codes, strict=True)
        ]
        return [
            stages[family].assemble([j.result() for j in job])["score"]
            for (family, _), job in zip(self.items, jobs, strict=True)
        ]


def search_phase1(ctx, stage, dev, spec, seed: int, pool, exp: dict, path):
    """Dynamic-budget Phase-1 TPE search under `rp-2.2`, selecting diverse top-K per family."""
    families = list(ctx.order)
    opt = spec["flow"]["optimizer"]
    if (opt["n_startup"], opt["batch"]) != (exp["startup"], exp["batch"]):
        raise ValueError("unexpected TPE settings")
    gc = copy.deepcopy(ctx.gc)
    gc["optimizers"]["shared_start"] = opt["n_startup"]
    gc["optimizers"]["tpe"].update(n_startup=opt["n_startup"], batch=opt["batch"])
    stages, searches = {}, {}
    for f in families:
        st = stages[f] = copy.copy(stage)
        st.set_shifts(dict(base_seed=seed, generation=1, generator=f))
        identity = dict(
            teacher=ctx.tid,
            generation=1,
            generator=f,
            base_plus_hash=st.bp_hash,
            metric_key=st.key,
            bakeoff="selbake-real-1.0",
            mode="rounds",
        )
        sampler = opt4.make("tpe", f, gc, select5.study_seed(seed, identity))
        searches[f] = adaptive_rounds.Search(sampler, f, opt["stall_factor"] * exp["budget"])

    targets = dict.fromkeys(families, exp["pilot"])
    waves = []
    while True:
        while True:
            items = []
            for f, s in searches.items():
                need = targets[f] - len(s.evals)
                if need > 0:
                    items.extend(s.ask(need))
            if not items:
                break
            batch = SharedCodesV2(stage, dev.cols, items, pool, key_fn=gen3.key)
            values = batch.score(stages, pool)
            del batch
            if not np.all(np.isfinite(values)):
                raise ValueError("nonfinite generator score")
            for item, value in zip(items, values, strict=True):
                searches[item["family"]].evals[item["key"]] = dict(item, score=float(value))
        counts = {f: len(s.evals) for f, s in searches.items()}
        if counts != targets or sum(counts.values()) > exp["budget"]:
            raise RuntimeError("invalid wave allocation")
        waves.append(counts)
        select5.atomic_json(
            dict(
                rp_semantics=rp_norm.RP4_V2_SEMANTICS,
                waves=waves,
                evaluations={f: list(s.evals.values()) for f, s in searches.items()},
            ),
            path / "search.json",
        )
        ctx.log(f"evaluations {sum(counts.values())}/{exp['budget']} {counts}")
        if sum(counts.values()) == exp["budget"]:
            break
        extra = budget_replay.next_batches(
            [s.scores() for s in searches.values()], exp["budget"], exp["pilot"], exp["batch"], exp["top"]
        )
        targets = {f: counts[f] + n for f, n in zip(families, extra, strict=True)}

    domains = ctx.gc["domains"]["families"]
    alpha = float(exp.get("diverse_alpha", 1.0))
    phase1 = {}
    for f, s in searches.items():
        # Remap RP keys to rp-2.2 canonical keys before pool selection and Phase 2
        recs = [
            dict(r, key=rp_norm.key_v2(f, r["params"]))
            for r in s.evals.values()
        ]
        chosen = pool_diversity.diverse_top(f, recs, domains, limit=int(exp["top"]), alpha=alpha)
        phase1[f] = dict(count=len(s.evals), top=chosen)
    return phase1


def run(ctx, sel: dict, seed: int, out, exp: dict) -> dict:
    """Run full integrated Stage-1 v2 selection (rp-2.2, dynamic budget, diverse_top, split val, full-pool rounds)."""
    if (sel["top_k"], sel["threshold"]) != (exp["top"], exp["threshold"]):
        raise ValueError("changed reference settings")
    if exp.get("rp_semantics") != rp_norm.RP4_V2_SEMANTICS:
        raise ValueError(f"unexpected rp_semantics {exp.get('rp_semantics')!r}")
    if not exp.get("split_validation", True) or not exp.get("full_pool_rounds", True):
        raise ValueError("stage1_v2 requires split_validation=true and full_pool_rounds=true")

    out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    dev = ctx.selection_dev()
    spec = ctx.v5(sel, seed)
    small, large, split_audit = split_val_samples(
        ctx, dev, int(seed), int(exp["train_small"]), int(exp["train_large"]), int(exp["validation"])
    )
    bp = select5.BasePlusColumns(dev.base_x, list(dev.base_names))
    rec = dict(
        engine=VERSION,
        experiment=exp["name"],
        rp_semantics=rp_norm.RP4_V2_SEMANTICS,
        pool_selection=f"diverse_top(alpha={float(exp.get('diverse_alpha', 1.0))})",
        split_validation=split_audit,
        full_pool_rounds=True,
        rounds=[],
        accepted=[],
        timing={},
        complete=False,
    )

    with ThreadPoolExecutor(max_workers=ctx.workers) as pool:
        def prepare(teacher):
            return metric5.Stage(teacher, bp, bp.names, spec, pool=pool, x_hashes=list(bp.hashes), log=ctx.log)

        base = prepare(small)
        rec["phase1"] = search_phase1(ctx, base, dev, spec, int(seed), pool, exp, out)
        rec["timing"]["phase1_s"] = time.perf_counter() - start

        items = [c for f in ctx.order for c in rec["phase1"][f]["top"]]
        candidates = {c["key"]: c for c in items}
        if len(candidates) != len(items):
            raise ValueError("duplicate key in Phase-2 pool")

        first = prepare(large)
        codes = SharedCodesV2(first, dev.cols, items, pool, key_fn=rp_norm.key_v2)
        pc = rounds6.PoolCodes(first, dev.cols, pool, ctx.workers)
        pc.codes = dict(zip(candidates, codes.codes, strict=True))
        del codes

        t0 = time.perf_counter()
        rec["timing"]["setup_s"] = t0 - start - rec["timing"]["phase1_s"]

        while candidates:
            r = len(rec["rounds"]) + 1
            t = time.perf_counter()
            shifts = dict(base_seed=int(seed), generation=1, generator=f"round{r}")
            keys = list(candidates)
            st = first if r == 1 else prepare(large)
            st.set_shifts(shifts)
            scores = pc.score(st, keys)
            best = adaptive_rounds.rank(scores)[0]
            item = candidates.pop(best)
            rec["rounds"].append(dict(
                round=r,
                n_candidates=len(keys),
                scores=scores,
                context_columns=st.kx,
                best=best,
                best_family=item["family"],
                best_score=scores[best],
                wall_s=time.perf_counter() - t,
            ))
            ctx.log(f"round {r}: {item['family']} score={scores[best]:.6f} (of {len(keys)})")
            if scores[best] <= float(exp["threshold"]):
                rec["stop"] = "threshold"
                break
            cols = rp_norm.column_names_v2(item["family"], item["params"])
            z = np.ascontiguousarray(rp_norm.make_v2(item["family"], item["params"]).run(dev.cols), dtype=np.float64)
            bp.append(z, cols)
            rec["accepted"].append(dict(item, columns=cols, score=scores[best], round=r))
            select5.atomic_json(rec, out / "rounds.json")
        else:
            rec["stop"] = "pool empty"

    rec["timing"]["rounds_s"] = time.perf_counter() - t0
    rec.update(complete=True, wall_s_session=time.perf_counter() - start)
    select5.atomic_json(rec, out / "rounds.json")
    return rec
