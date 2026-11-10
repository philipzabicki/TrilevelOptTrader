"""Regressors of the action advantage: weighted Ridge (closed form, scipy lstsq) and LightGBM, one head per action.

Prediction is ONE code path for the replay and for every offline check: Numba row functions (`ridge_row`,
`tree_row`) over a flat model representation. LightGBM boosters are compiled from `dump_model()` into node arrays
evaluated with LightGBM's numerical decision rule (missing types None / Zero / NaN, default_left, `<=` threshold,
float64 sum in tree order); `check_tree_compile` compares the compiled evaluator with `Booster.predict`."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from numba import njit

N_HEADS = 3                      # CLOSE, TO_LONG, TO_SHORT (KEEP = 0, no head)
HEAD_NAMES = ("close", "to_long", "to_short")
KIND_RIDGE, KIND_TREE, KIND_NONE = 0, 1, 2
K_ZERO = 1e-35                   # LightGBM kZeroThreshold


# ------------------------------------------------------------------------------------------------ flat model
class Flat:
    """Arrays of one fitted model (3 heads) for the Numba evaluators. Unused parts are size-1 dummies."""

    def __init__(self, kind: int, head_ok: np.ndarray, p: int):
        self.kind = int(kind)
        self.head_ok = np.ascontiguousarray(head_ok, dtype=np.bool_)
        self.p = int(p)
        # ridge
        self.med = np.zeros(max(p, 1))
        self.mu = np.zeros(max(p, 1))
        self.sd = np.ones(max(p, 1))
        self.b = np.zeros(N_HEADS)
        self.beta = np.zeros((N_HEADS, max(p, 1)))
        # trees
        self.roots = np.full((N_HEADS, 1), -1, np.int64)
        self.feat = np.full(1, -1, np.int32)
        self.thr = np.zeros(1)
        self.left = np.zeros(1, np.int32)
        self.right = np.zeros(1, np.int32)
        self.dleft = np.zeros(1, np.bool_)
        self.mtype = np.zeros(1, np.int8)
        self.val = np.zeros(1)

    def args(self):
        return (self.kind, self.head_ok, self.med, self.mu, self.sd, self.b, self.beta, self.roots, self.feat,
                self.thr, self.left, self.right, self.dleft, self.mtype, self.val)


@njit(cache=True)
def ridge_row(x, h, med, mu, sd, b, beta):
    s = b[h]
    for j in range(x.shape[0]):
        v = x[j]
        if not np.isfinite(v):
            v = med[j]
        s += ((v - mu[j]) / sd[j]) * beta[h, j]
    return s


@njit(cache=True)
def tree_row(x, h, roots, feat, thr, left, right, dleft, mtype, val):
    s = 0.0
    for i in range(roots.shape[1]):
        node = roots[h, i]
        if node < 0:
            break
        while feat[node] >= 0:
            v = x[feat[node]]
            mt = mtype[node]
            if np.isnan(v) and mt != 2:
                v = 0.0
            if (mt == 1 and abs(v) <= K_ZERO) or (mt == 2 and np.isnan(v)):
                node = left[node] if dleft[node] else right[node]
            elif v <= thr[node]:
                node = left[node]
            else:
                node = right[node]
        s += val[node]
    return s


@njit(cache=True)
def model_row(x, h, kind, head_ok, med, mu, sd, b, beta, roots, feat, thr, left, right, dleft, mtype, val):
    if not head_ok[h]:
        return np.nan
    if kind == 0:
        return ridge_row(x, h, med, mu, sd, b, beta)
    if kind == 1:
        return tree_row(x, h, roots, feat, thr, left, right, dleft, mtype, val)
    return np.nan


@njit(cache=True)
def predict_rows(Xm, C, rows, kind, head_ok, med, mu, sd, b, beta, roots, feat, thr, left, right, dleft, mtype, val):
    """pred[i, h] for the rows `rows` of the market matrix Xm with context C (same row index); NaN for heads
    without a model. x = [Xm[r], C[r]] (the model's column order)."""
    pm, pc = Xm.shape[1], C.shape[1]
    out = np.full((rows.shape[0], 3), np.nan)
    x = np.empty(pm + pc)
    for i in range(rows.shape[0]):
        r = rows[i]
        for j in range(pm):
            x[j] = Xm[r, j]
        for j in range(pc):
            x[pm + j] = C[r, j]
        for h in range(3):
            out[i, h] = model_row(x, h, kind, head_ok, med, mu, sd, b, beta, roots, feat, thr, left, right, dleft,
                                  mtype, val)
    return out


# ------------------------------------------------------------------------------------------------ Ridge
def ridge_preprocess(Xtr: np.ndarray) -> dict:
    """Median imputation + standardisation fitted on the training minutes (float64)."""
    p = Xtr.shape[1]
    allnan = ~np.isfinite(Xtr).any(axis=0)
    med = np.zeros(p)
    if (~allnan).any():
        with np.errstate(all="ignore"):
            med[~allnan] = np.nanmedian(np.where(np.isfinite(Xtr[:, ~allnan]), Xtr[:, ~allnan], np.nan), axis=0)
    Z = np.where(np.isfinite(Xtr), Xtr, med[None, :])
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    const = ~(sd > 0)
    sd = np.where(const, 1.0, sd)
    status = np.where(allnan, "all_nan_train", np.where(const, "constant_train", "ok"))
    return {"med": med, "mu": mu, "sd": sd, "status": status.tolist(), "Z": (Z - mu) / sd}


def ridge_fit(Xtr: np.ndarray, Y: np.ndarray, W: np.ndarray, lam: float) -> tuple[Flat, dict]:
    """Xtr [N, p] training minutes (k_t > 0), Y [N, 3] targets (NaN = no target), W [N] = 1/k_t.
    Minimises (1/N) sum w (y - b - Z beta)^2 + lam ||beta||^2 per head, i.e. alpha = lam * N on the sums."""
    import scipy.linalg as sl
    N, p = Xtr.shape
    pre = ridge_preprocess(Xtr)
    Z = pre.pop("Z")
    alpha = lam * N
    head_ok = np.isfinite(Y).any(axis=0)
    fl = Flat(KIND_RIDGE, head_ok, p)
    fl.med, fl.mu, fl.sd = pre["med"], pre["mu"], pre["sd"]
    info = {"alpha": alpha, "lambda": lam, "N": int(N), "preprocess_status": pre["status"], "heads": {}}
    for h in range(N_HEADS):
        r = np.flatnonzero(np.isfinite(Y[:, h]))
        if not len(r):
            info["heads"][HEAD_NAMES[h]] = {"rows": 0, "status": "NO_TRAINING_TARGETS"}
            continue
        sw = np.sqrt(W[r])
        A = np.zeros((len(r) + p, p + 1))
        A[:len(r), 0] = sw
        A[:len(r), 1:] = Z[r] * sw[:, None]
        A[len(r):, 1:] = np.sqrt(alpha) * np.eye(p)
        rhs = np.zeros(len(r) + p)
        rhs[:len(r)] = sw * Y[r, h]
        sol, _, rank, _ = sl.lstsq(A, rhs, lapack_driver="gelsy", check_finite=True)
        del A
        fl.b[h] = sol[0]
        fl.beta[h] = sol[1:]
        info["heads"][HEAD_NAMES[h]] = {"rows": int(len(r)), "rank": int(rank), "status": "FITTED",
                                         "target_const": bool(np.all(Y[r, h] == Y[r[0], h]))}
    return fl, info


def ridge_save(fl: Flat, path: Path, meta: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, med=fl.med, mu=fl.mu, sd=fl.sd, b=fl.b, beta=fl.beta, head_ok=fl.head_ok,
             meta=np.frombuffer(json.dumps(meta, sort_keys=True).encode(), dtype=np.uint8))
    import os
    os.replace(tmp, path)


def ridge_load(path: Path) -> tuple[Flat, dict]:
    with np.load(Path(path), allow_pickle=False) as z:
        meta = json.loads(bytes(z["meta"]).decode())
        fl = Flat(KIND_RIDGE, z["head_ok"], z["med"].shape[0])
        fl.med, fl.mu, fl.sd, fl.b, fl.beta = (z[k].copy() for k in ("med", "mu", "sd", "b", "beta"))
    return fl, meta


# ------------------------------------------------------------------------------------------------ LightGBM
def lgbm_params(cfg: dict, variant: str, threads: int) -> dict:
    c = cfg["models"]["lgbm"]
    p = {k: v for k, v in c["common"].items() if not k.endswith("_note") and k not in ("early_stopping",
                                                                                       "derived_seeds")}
    p.update(c["common"]["derived_seeds"])
    p.update(c[variant])
    p.update({"num_threads": int(threads), "use_missing": True, "zero_as_missing": False})
    return p


def lgbm_fit(Xtr: np.ndarray, Y: np.ndarray, W: np.ndarray, params: dict, names: list[str]):
    """One booster per head (rows with a target only), weights 1/k_t unchanged. Returns ({head: booster}, info)."""
    import lightgbm as lgb
    boosters, info = {}, {"heads": {}}
    p = dict(params)
    nround = int(p.pop("num_iterations"))
    for h in range(N_HEADS):
        r = np.flatnonzero(np.isfinite(Y[:, h]))
        if not len(r):
            info["heads"][HEAD_NAMES[h]] = {"rows": 0, "status": "NO_TRAINING_TARGETS"}
            continue
        ds = lgb.Dataset(np.ascontiguousarray(Xtr[r]), label=Y[r, h], weight=W[r], feature_name=names,
                         params={"max_bin": p["max_bin"], "data_random_seed": p["data_random_seed"],
                                 "use_missing": True, "zero_as_missing": False, "verbose": -1},
                         free_raw_data=True)
        bst = lgb.train(dict(p, num_iterations=nround), ds)
        boosters[h] = bst
        info["heads"][HEAD_NAMES[h]] = {"rows": int(len(r)), "status": "FITTED", "trees": bst.num_trees(),
                                         "target_const": bool(np.all(Y[r, h] == Y[r[0], h]))}
        del ds
    return boosters, info


def compile_trees(boosters: dict, p: int) -> Flat:
    """{head: lightgbm.Booster} -> Flat node arrays (dump_model, thresholds with 17 significant digits)."""
    head_ok = np.array([h in boosters for h in range(N_HEADS)])
    fl = Flat(KIND_TREE, head_ok, p)
    feat, thr, left, right, dleft, mtype, val = [], [], [], [], [], [], []
    roots = []
    mt_code = {"None": 0, "Zero": 1, "NaN": 2}

    def add(nd) -> int:
        i = len(feat)
        feat.append(-1)
        thr.append(0.0)
        left.append(-1)
        right.append(-1)
        dleft.append(False)
        mtype.append(0)
        val.append(0.0)
        if "leaf_value" in nd and "split_feature" not in nd:
            val[i] = float(nd["leaf_value"])
            return i
        if nd.get("decision_type", "<=") != "<=":
            raise ValueError(f"unsupported decision type {nd.get('decision_type')}")
        feat[i] = int(nd["split_feature"])
        thr[i] = float(nd["threshold"])
        dleft[i] = bool(nd["default_left"])
        mtype[i] = mt_code[nd["missing_type"]]
        li = add(nd["left_child"])
        ri = add(nd["right_child"])
        left[i], right[i] = li, ri
        return i

    ntree = max([b.num_trees() for b in boosters.values()] + [1])
    R = np.full((N_HEADS, ntree), -1, np.int64)
    for h, bst in boosters.items():
        d = bst.dump_model()
        if d.get("num_tree_per_iteration", 1) != 1:
            raise ValueError("multi-tree iterations not supported")
        for i, t in enumerate(d["tree_info"]):
            R[h, i] = add(t["tree_structure"])
    fl.roots = R
    fl.feat = np.array(feat, np.int32)
    fl.thr = np.array(thr, np.float64)
    fl.left = np.array(left, np.int32)
    fl.right = np.array(right, np.int32)
    fl.dleft = np.array(dleft, np.bool_)
    fl.mtype = np.array(mtype, np.int8)
    fl.val = np.array(val, np.float64)
    del roots
    return fl


def lgbm_save(boosters: dict, d: Path) -> dict:
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    out = {}
    import os
    for h, bst in boosters.items():
        f = d / f"head_{HEAD_NAMES[h]}.txt"
        tmp = f.with_name(f.name + ".tmp")
        bst.save_model(str(tmp))
        os.replace(tmp, f)
        out[HEAD_NAMES[h]] = f.name
    return out


def lgbm_load(d: Path, files: dict) -> dict:
    import lightgbm as lgb
    return {HEAD_NAMES.index(h): lgb.Booster(model_file=str(Path(d) / f)) for h, f in files.items()}


def check_tree_compile(boosters: dict, fl: Flat, Xfull: np.ndarray) -> float:
    """max |compiled - Booster.predict| over the rows of Xfull (model column order)."""
    worst = 0.0
    rows = np.arange(Xfull.shape[0], dtype=np.int64)
    pc = np.zeros((Xfull.shape[0], 0))
    comp = predict_rows(np.ascontiguousarray(Xfull), pc, rows, *fl.args())
    for h, bst in boosters.items():
        ref = bst.predict(Xfull, num_threads=1)
        worst = max(worst, float(np.max(np.abs(ref - comp[:, h]))) if len(ref) else 0.0)
    return worst
