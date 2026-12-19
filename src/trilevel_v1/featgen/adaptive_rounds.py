"""Isolated stage-1 experiment. Keep meta8's sampler, measure and Student unchanged."""
import copy
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import budget_replay, gen3, metric5, opt4, profile_batch, rounds6, select5, shared_codes


class Search:
    """Keep unfinished proposal batches across grants, including duplicates and rejected proposals."""

    def __init__(self, sampler, family, max_proposals):
        self.sampler = sampler
        self.family = family
        self.max_proposals = max_proposals
        self.pending = None
        self.proposed = 0
        self.evals = {}

    def ask(self, need):
        while True:
            if self.pending is None:
                if self.proposed >= self.max_proposals:
                    raise RuntimeError(f"stalled optimizer for {self.family}")
                self.pending = self.sampler.propose()
                if not self.pending:
                    raise RuntimeError("empty proposal batch")
                self.proposed += len(self.pending)
            unseen = {}
            for p in self.pending:
                if not p["reject"] and p["key"] not in self.evals:
                    unseen.setdefault(p["key"], dict(key=p["key"], family=self.family, params=p["params"],
                                                     mode=p["mode"]))
            if unseen:
                return list(unseen.values())[:need]
            self.sampler.tell(self.pending, [None if p["reject"] else self.evals[p["key"]]["score"]
                                              for p in self.pending])
            self.pending = None

    def scores(self):
        return [v["score"] for v in self.evals.values()]


def search(ctx, stage, dev, spec, seed, pool, exp, path):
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
        identity = dict(teacher=ctx.tid, generation=1, generator=f, base_plus_hash=st.bp_hash,
                        metric_key=st.key, bakeoff="selbake-real-1.0", mode="rounds")
        sampler = opt4.make("tpe", f, gc, select5.study_seed(seed, identity))
        searches[f] = Search(sampler, f, opt["stall_factor"] * exp["budget"])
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
            batch = shared_codes.SharedCodes(stage, dev.cols, items, pool, optimized=True)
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
        select5.atomic_json(dict(waves=waves, evaluations={f: list(s.evals.values()) for f, s in searches.items()}),
                            path / "search.json")
        ctx.log(f"evaluations {sum(counts.values())}/{exp['budget']} {counts}")
        if sum(counts.values()) == exp["budget"]:
            break
        extra = budget_replay.next_batches([s.scores() for s in searches.values()], exp["budget"],
                                           exp["pilot"], exp["batch"], exp["top"])
        targets = {f: counts[f]+n for f, n in zip(families, extra, strict=True)}
    return {f: dict(count=len(s.evals), top=[s.evals[k] for k in
                    budget_replay.distinct_top(s.evals.values(), exp["top"])]) for f, s in searches.items()}


def sample(ctx, dev, seed, train, val):
    from ..extopt import features
    cfg = copy.deepcopy(ctx.cfg)
    settings = cfg["features"]["inner_cv"]["sample"]
    settings.pop("sequence_minutes")
    settings.update(train=train, val=val, seed=seed)
    return features.fold_teacher(cfg, dev, ctx.tid, 0, ctx.q, ctx.warm, ctx.labels_key, edges=ctx.edges)


def rank(scores):
    if any(v is None or not np.isfinite(v) for v in scores.values()):
        raise ValueError("invalid round score")
    return sorted(scores, key=scores.get, reverse=True)


def run(ctx, sel, seed, out, exp):
    if (sel["top_k"], sel["threshold"]) != (exp["top"], exp["threshold"]):
        raise ValueError("changed reference settings")
    out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    dev = ctx.selection_dev()
    spec = ctx.v5(sel, seed)
    small, large = [sample(ctx, dev, seed, exp[k], exp["validation"]) for k in ("train_small", "train_large")]
    for a, b in zip(small.folds, large.folds, strict=True):
        if not np.array_equal(a["val"], b["val"]) or len(a["val"]) != exp["validation"]:
            raise ValueError("different validation samples")
    bp = select5.BasePlusColumns(dev.base_x, list(dev.base_names))
    rec = dict(engine=exp["name"], rounds=[], accepted=[], timing={}, complete=False)
    with ThreadPoolExecutor(max_workers=ctx.workers) as pool:
        def prepare(teacher):
            return metric5.Stage(teacher, bp, bp.names, spec, pool=pool, x_hashes=list(bp.hashes), log=ctx.log)

        base = prepare(small)
        rec["phase1"] = search(ctx, base, dev, spec, seed, pool, exp, out)
        rec["timing"]["phase1_s"] = time.perf_counter()-start
        items = [c for f in ctx.order for c in rec["phase1"][f]["top"]]
        candidates = {c["key"]: c for c in items}
        if len(candidates) != len(items):
            raise ValueError("duplicate key")
        first = prepare(large)
        caches = []
        for stage in (base, first):
            codes = shared_codes.SharedCodes(stage, dev.cols, items, pool, optimized=True)
            pc = rounds6.PoolCodes(stage, dev.cols, pool, ctx.workers)
            pc.codes = dict(zip(candidates, codes.codes, strict=True))
            caches.append(pc)
        t0 = time.perf_counter()
        rec["timing"]["setup_s"] = t0-start-rec["timing"]["phase1_s"]
        while candidates:
            r = len(rec["rounds"]) + 1
            t = time.perf_counter()
            shifts = dict(base_seed=seed, generation=1, generator=f"round{r}")
            keys = list(candidates)
            initial = None
            if r > 1:
                st = prepare(small)
                st.set_shifts(shifts)
                initial = caches[0].score(st, keys)
                keys = rank(initial)[:exp["finalists"]]
                del st
            st = first if r == 1 else prepare(large)
            st.set_shifts(shifts)
            scores = caches[1].score(st, keys)
            best = rank(scores)[0]
            item = candidates.pop(best)
            rec["rounds"].append(dict(round=r, initial=initial, scores=scores, context_columns=st.kx,
                                      best=best, best_family=item["family"], best_score=scores[best],
                                      wall_s=time.perf_counter()-t))
            ctx.log(f"round {r}: {item['family']} {item['params']} score={scores[best]}")
            if scores[best] <= exp["threshold"]:
                rec["stop"] = "threshold"
                break
            cols = gen3.column_names(item["family"], item["params"])
            bp.append(profile_batch.make(item["family"], item["params"]).run(dev.cols), cols)
            rec["accepted"].append(dict(item, columns=cols, score=scores[best], round=r))
            select5.atomic_json(rec, out / "rounds.json")
        else:
            rec["stop"] = "pool empty"
    rec["timing"]["rounds_s"] = time.perf_counter()-t0
    rec.update(complete=True, wall_s_session=time.perf_counter()-start)
    select5.atomic_json(rec, out / "rounds.json")
    return rec
