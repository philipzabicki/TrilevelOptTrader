"""Alternative training coverage with all eligible validation rows before holdout."""
import copy

import numpy as np


def full_teacher(ctx, dev, seed):
    from . import features

    cfg = copy.deepcopy(ctx.cfg)
    n = len(ctx.q)
    # No sequence sampling. strat_sample returns all rows when the cap covers the fold.
    cfg["features"]["inner_cv"]["sample"] = dict(seed=seed, train=n, val=n)
    teacher = features.fold_teacher(cfg, dev, ctx.tid, 0, ctx.q, ctx.warm, ctx.labels_key, edges=ctx.edges)
    for f in teacher.inner:
        if f["train_rows"] != f["train_allowed"] or f["val_rows"] != f["val_allowed"]:
            raise ValueError("incomplete fold")
    return teacher


def with_full_validation(sample, full):
    from . import common as C
    from ..featgen import metric5

    if sample.sid != full.sid or sample.mask_hash != full.mask_hash:
        raise ValueError("teacher mismatch")
    for f, target, meta, ref in zip(sample.folds, full.folds, sample.inner, full.inner, strict=True):
        if f["val_block"] != target["val_block"] or f["fold"] != target["fold"]:
            raise ValueError("fold mismatch")
        f["val"] = target["val"]
        for field in ("val_rows", "first_val_row", "last_val_row"):
            meta[field] = ref[field]
        meta.pop("val_sequences", None)
    sample.signature["sample"] = C.sha_obj([[metric5.col_hash(f[k].astype(np.float64))
                                              for k in ("train", "val")] for f in sample.folds])
    return sample
