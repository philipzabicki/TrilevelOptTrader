"""Reusable market inputs for an initial generator batch. Labels and models never enter the cache."""
from types import SimpleNamespace

import numpy as np

from . import gen3, profile_batch, rounds6


def compact_layout(stage, n):
    """Keep training rows and complete validation blocks (including sources for circular shifts)."""
    used = np.zeros(n, dtype=bool)
    for f in stage.folds:
        tr, a, b = f["train"], f["a"], f["b"]
        if not (0 <= a < b <= n) or not np.all((0 <= tr) & (tr < a)):
            raise ValueError("invalid chronological split")
        used[tr] = True
        used[a:b] = True
    rows = np.flatnonzero(used).astype(np.int64)
    folds = [dict(train=np.searchsorted(rows, f["train"]), a=np.searchsorted(rows, f["a"]),
                  b=np.searchsorted(rows, f["b"])) for f in stage.folds]
    return rows, SimpleNamespace(cc=stage.cc, folds=folds)


class SharedCodes:
    """One market, one ordered candidate batch and one set of fold boundaries per instance."""

    def __init__(self, stage, cols, items, pool, *, optimized):
        self.bins = stage.cc["bins"]
        self.layout = [(f["fold"], f["train"].copy(), f["a"], f["b"]) for f in stage.folds]
        self.items = [(c["family"], c["key"]) for c in items]
        if len(set(self.items)) != len(items):
            raise ValueError("duplicate candidate")
        if optimized:
            rows, local = compact_layout(stage, len(cols["close"]))

        def encode(c):
            family, params = c["family"], c["params"]
            if gen3.key(family, params) != c["key"]:
                raise ValueError("candidate key mismatch")
            if optimized and family == "RP":
                z = profile_batch.ReactionBatch(params).run_selected(cols, rows)
                return rounds6.fold_codes(local, z)
            return rounds6.fold_codes(stage, gen3.make(family, params).run(cols))

        # Only worker-local raw columns. Keep uint8 codes in RAM until the batch has been scored.
        self.codes = list(pool.map(encode, items))

    def check(self, stage):
        if self.bins != stage.cc["bins"]:
            raise ValueError("bin count changed")
        for (k, tr, a, b), f in zip(self.layout, stage.folds, strict=True):
            if (k, a, b) != (f["fold"], f["a"], f["b"]) or not np.array_equal(tr, f["train"]):
                raise ValueError("incompatible training rows or calendar")

    def score(self, stages, pool):
        """Each family has its own shifts. Call again for another Oracle on the same market."""
        for stage in stages.values():
            self.check(stage)
        jobs = [[pool.submit(rounds6.fold_from_codes, stages[family], i, *pair)
                 for i, pair in enumerate(parts)] for (family, _), parts in zip(self.items, self.codes, strict=True)]
        return [stages[family].assemble([j.result() for j in job])["score"]
                for (family, _), job in zip(self.items, jobs, strict=True)]
