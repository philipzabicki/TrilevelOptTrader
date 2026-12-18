"""Label reconstruction on pre-holdout folds. Shared Gram matrices for all random Oracles."""
import argparse
import os
import time

import numpy as np
import psutil


def errors(train, y, valid, target, groups):
    """Mean squared Euclidean distance to three soft labels per minute and Oracle.

    Unconstrained linear outputs are not probabilities. Only training data enter the fit.
    Use the numerical rank of the training Gram matrix. No hyperparameter search.
    """
    gram = train.T @ train
    rhs = train.T @ y
    result = {}
    for name, ix in groups.items():
        lhs = gram[np.ix_(ix, ix)]
        weights = np.linalg.lstsq(lhs, rhs[ix], rcond=None)[0]
        residual = (valid[:, ix] @ weights - target).reshape(len(valid), -1, 3)
        result[name] = np.einsum("ntc,ntc->t", residual, residual) / len(valid)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--workers", type=int, required=True)
    args = parser.parse_args()
    from trilevel_v1.extopt import common as C
    fc = C.jread(C.ROOT / args.config)
    os.environ["TRILEVEL_META_LADDER_CONFIG"] = fc["source"]
    from trilevel_v1.extopt import meta6 as B, meta_ladder as ML, run as R
    ML.configure()
    from trilevel_v1.extopt import market5, meta5 as M, teacher as T, student
    from trilevel_v1.extopt.shared_features import blocks, materialize
    from trilevel_v1.extopt.next_student import training_rows
    from trilevel_v1.students.market_only import prep
    started = time.perf_counter()
    cfg = B.config()
    trials = [t for t in R.load_ledger(cfg)["trials"] if t["origin"] == "random"]
    grid, data = market5.Grid(), M.ExtDev5(cfg)
    targets = []
    for trial in trials:
        tid = trial["teacher_id"]
        lab = T.load_labels(cfg, tid, M.SLOT)
        if not lab or lab["manifest"]["key"] != B.prepared(cfg, tid)["labels_key"]:
            raise ValueError("invalid archived labels")
        targets.append(lab["q"])
    q = np.column_stack(targets)
    items = blocks(fc["periods_minutes"], profiles=True)
    dev = data.prefix(len(q), grid.holdout_ns)
    x, names = materialize(dev, items, args.workers)
    base = np.arange(len(dev.base_names) + 1)
    profiles = np.array([i+1 for i, name in enumerate(names) if name.startswith(("vp_", "rp_"))])
    all_cols = np.arange(x.shape[1]+1)
    groups = {"base": base, "profiles": np.union1d(base, profiles),
              "scales": np.setdiff1d(all_cols, profiles), "all": all_cols}
    width = student.recipe_of(cfg)["L"]
    sums = {name: np.zeros(len(trials)) for name in groups}
    details = []
    total = 0
    for fold in B.calendar(cfg)["folds"]:
        end = grid.row(M.ns(fold["es_utc"][0]))
        train = training_rows(grid, data, end, width)
        a, b = [grid.row(M.ns(s)) for s in fold["valid_utc"]]
        valid = M._score_rows(grid, data, a, b, len(q))
        if not (train[-1] < end < a <= valid[0] <= valid[-1] < grid.n):
            raise ValueError("calendar mismatch")
        pp = prep.fit(x[:end], train)

        def design(ix):
            z = x[ix]
            z = np.where(np.isfinite(z), z, pp["median"])
            z -= pp["mean"]
            z /= pp["scale"]
            return np.column_stack((np.ones(len(ix)), z))

        values = errors(design(train), q[train].astype(np.float64), design(valid), q[valid], groups)
        for name, v in values.items():
            sums[name] += v * len(valid)
        total += len(valid)
        details.append(dict(fold=fold["fold"], rows=len(valid), mse={k: v.tolist() for k, v in values.items()}))
        print(fold["fold"], {k: round(float(np.mean(v)), 6) for k, v in values.items()})
    result = dict(trials=[t["name"] for t in trials], folds=details, total=total,
                  columns={k: len(v)-1 for k, v in groups.items()}, mse={k: (v/total).tolist() for k, v in sums.items()},
                  seconds=time.perf_counter()-started, peak_rss=psutil.Process().memory_info().peak_wset)
    print(result["columns"], result["seconds"], result["peak_rss"])
    for name, v in sums.items():
        if name == "base":
            continue
        print(name, "better than base", int((v < sums["base"]).sum()), "of", len(trials),
              "median %", round(float(100*np.median(1-v/sums["base"])), 3))
    C.jwrite(result, C.ROOT / "data/results/trilevel" / fc["name"] / "linear_signal.json")


if __name__ == "__main__":
    main()
