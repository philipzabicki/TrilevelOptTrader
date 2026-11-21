"""Measure reusing immutable CUDA inputs for the nine GRU folds of a completed v3 trial."""

import argparse
import json
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from profile_trilevel_trials import RUN_V3, read
from trilevel_v1.extopt import common as C, features as F, market as M, ninefold, student as ST, teacher as T
from trilevel_v1.featgen import select5
from trilevel_v1.students.market_only import labels as LB, prep
from trilevel_v1.students.market_only.train import SOFT, TrainData


original_store_get = select5.FeatureStore5.get


def read_feature_block(store, family, params, cols):
    if not store.path(family, params).is_file():
        raise FileNotFoundError(store.path(family, params))
    return original_store_get(store, family, params, cols)


def inputs_for(name):
    trial = next(t for t in read(RUN_V3 / "trials.json")["trials"] if t["name"] == name and t["state"] == "COMPLETE")
    plan = read(RUN_V3 / "plan.json")["fixed"]
    outer, inner = plan["selection_horizon"], plan["student_cv"]
    cfg = ninefold.config()
    grid, data = M.DevGrid(C.expanding_config(cfg)), F.ExtDev(cfg)
    tid = trial["teacher_id"]
    sel = F.load_selected(cfg, tid, outer["fold"])
    with patch.object(select5.FeatureStore5, "get", read_feature_block):
        x, names = F.assemble(cfg, sel, data.base_names, data.base_x, grid.row(outer["train"][1]))
    x[np.isinf(x)] = np.nan
    length = ST.recipe_of(cfg)["L"]
    result = []
    for fold in inner:
        k = fold["fold"]
        te, ve = T.fold_rows(grid, fold)
        lab = T.load_labels(cfg, tid, k)
        rows = LB.support_rows(te, len(lab["q"]), grid.warm)
        rows = rows[data.available[rows]]
        counts = np.r_[0, (data.available_at[:te] > fold["train"][1]).cumsum()]
        rows = rows[counts[rows + 1] == counts[rows - length + 1]]
        artifact = read(RUN_V3 / "teachers" / tid / f"fold{k}/preprocessing.json")
        pp = prep.from_json(artifact)
        if (len(rows) != artifact["n_rows"] or names != artifact["columns"] or
                prep.sha(pp) != artifact["sha"] or not LB.check_label_end(grid.minutes, rows, fold["train"][1])):
            raise ValueError(f"Inputs differ from the archived fold {k}")
        result.append((x[:ve], rows, lab["q"][rows], pp))
    return result


def build(args):
    x, rows, q, pp = args
    return TrainData(prep.apply(x, pp), rows, q, "cuda", target_kind=SOFT)


def sweep(inputs, cache=None):
    torch.cuda.synchronize()
    t0 = perf_counter()
    for k, args in enumerate(inputs):
        data = build(args) if cache is None else cache[k]
        del data
    torch.cuda.synchronize()
    return perf_counter() - t0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", default="t57")
    parser.add_argument("--repeat", type=int, default=5)
    args = parser.parse_args()
    torch.set_num_threads(1)
    inputs = inputs_for(args.trial)
    warm = sweep(inputs)
    torch.cuda.reset_peak_memory_stats()
    baseline = [sweep(inputs) for _ in range(args.repeat)]
    peak_build = torch.cuda.max_memory_allocated()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t0 = perf_counter()
    cache = [build(fold) for fold in inputs]
    torch.cuda.synchronize()
    cached_build = perf_counter() - t0
    cache_peak = torch.cuda.max_memory_allocated()
    cache_reserved = torch.cuda.max_memory_reserved()
    cached = [sweep(inputs, cache) for _ in range(args.repeat)]
    for fold, actual in zip(inputs, cache):
        expected = build(fold)
        for field in ("X", "rows", "y"):
            a, b = getattr(expected, field), getattr(actual, field)
            if a.dtype.is_floating_point:
                a, b = a.view(torch.int32), b.view(torch.int32)
            if not torch.equal(a, b):
                raise ValueError(f"Cached {field} changed")
        del expected
    print(json.dumps(dict(trial=args.trial, device=torch.cuda.get_device_name(), torch=torch.__version__,
                          shapes=[list(fold[0].shape) for fold in inputs], warm_s=warm, baseline_s=baseline,
                          baseline_peak_allocated_bytes=peak_build, cache_build_s=cached_build, cached_s=cached,
                          cache_peak_allocated_bytes=cache_peak, cache_peak_reserved_bytes=cache_reserved,
                          bitwise_equal=True), indent=2))


if __name__ == "__main__":
    main()
