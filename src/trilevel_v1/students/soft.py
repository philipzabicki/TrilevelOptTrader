"""Action-choosing Student (pilot v2, docs/simple_students_v2_contract.md §5): one LightGBM model with four raw
outputs (KEEP, CLOSE, TO_LONG, TO_SHORT) trained with a cost-weighted soft target over the legal actions.

For a state s with legal actions L_s and exact action values (A_s,KEEP = 0, A_s,a = Q_log(s, a) - Q_log(s, KEEP)):
    g_s,a = A_s,a - min_b A_s,b  (>= 0),   G_s = sum_a g_s,a,   z_s,a = g_s,a / G_s
    p_s,a = softmax over the legal actions of the raw logits l_s,a (stable: shift by the legal max)
    loss_s = -u_s * sum_legal g_s,a log p_s,a
    grad_s,a = u_s (G_s p_s,a - g_s,a),   hess_s,a = u_s G_s p_s,a (1 - p_s,a)   (diagonal approximation of the
    softmax Hessian, as LightGBM's own multiclass objective; not the full Hessian)
Illegal actions: mask, gradient and hessian 0 (never a target of 0). Rows with G_s = 0 carry no preference and have
gradient and hessian 0. The weights u_s live in grad / hess only (the Dataset has no weights).

Prediction: the largest raw logit among the legal actions; exact ties -> KEEP, then CLOSE, TO_LONG, TO_SHORT (the
first maximum in that order). The model is compiled from dump_model() (num_tree_per_iteration = 4: tree i belongs
to class i % 4) and evaluated by the same Numba tree rule as the v1 heads (models.tree_row)."""
from __future__ import annotations

import numpy as np
from numba import njit

from .models import tree_row

N_CLASS = 4
CLASS_NAMES = ("keep", "close", "to_long", "to_short")


# ------------------------------------------------------------------------------------------------ target transform
def soft_targets(A: np.ndarray, legal: np.ndarray) -> dict:
    """A [N, 4] action advantages (KEEP column 0; NaN where illegal), legal [N, 4] bool (KEEP always legal).
    Returns g [N, 4] (0 where illegal), G [N], z [N, 4] (NaN where illegal or G = 0), c [N, 4] regret."""
    A = np.asarray(A, np.float64)
    legal = np.asarray(legal, bool)
    if not legal[:, 0].all():
        raise ValueError("KEEP must be legal in every training state")
    if np.any(legal & ~np.isfinite(A)):
        raise ValueError("a legal action without an exact value is not a complete example")
    Am = np.where(legal, A, np.nan)
    mx = np.nanmax(Am, axis=1)
    mn = np.nanmin(Am, axis=1)
    c = np.where(legal, mx[:, None] - Am, np.nan)
    g = np.where(legal, Am - mn[:, None], 0.0)
    G = g.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        z = np.where(legal & (G[:, None] > 0), g / G[:, None], np.nan)
    return {"g": g, "G": G, "z": z, "c": c}


@njit(cache=True)
def grad_hess(logits, g, G, legal, u):
    """logits [N, 4] raw scores, g [N, 4], G [N], legal [N, 4] bool, u [N] state multiplier.
    Returns (grad, hess, loss) in float64."""
    N = logits.shape[0]
    grad = np.zeros((N, 4))
    hess = np.zeros((N, 4))
    loss = 0.0
    for i in range(N):
        if not (G[i] > 0.0):
            continue
        mx = -np.inf
        for a in range(4):
            if legal[i, a] and logits[i, a] > mx:
                mx = logits[i, a]
        s = 0.0
        for a in range(4):
            if legal[i, a]:
                s += np.exp(logits[i, a] - mx)
        ls = np.log(s)
        for a in range(4):
            if legal[i, a]:
                lp = logits[i, a] - mx - ls
                p = np.exp(lp)
                grad[i, a] = u[i] * (G[i] * p - g[i, a])
                hess[i, a] = u[i] * G[i] * p * (1.0 - p)
                loss -= u[i] * g[i, a] * lp
    return grad, hess, loss


def make_objective(g: np.ndarray, G: np.ndarray, legal: np.ndarray, u: np.ndarray, log: list | None = None):
    """LightGBM custom objective (lightgbm >= 4: preds [N, num_class] raw scores, returns grad / hess [N, 4])."""
    g = np.ascontiguousarray(g, np.float64)
    G = np.ascontiguousarray(G, np.float64)
    legal = np.ascontiguousarray(legal, np.bool_)
    u = np.ascontiguousarray(u, np.float64)

    def fobj(preds, ds):
        P = np.asarray(preds, np.float64)
        if P.ndim == 1:                          # older layout [num_class * N], class-major
            P = P.reshape(N_CLASS, -1).T
        if P.shape != g.shape:
            raise ValueError(f"preds shape {P.shape} != {g.shape}")
        gr, he, loss = grad_hess(np.ascontiguousarray(P), g, G, legal, u)
        if log is not None:
            log.append(loss / max(len(G), 1))
        return gr, he
    return fobj


def fit(X: np.ndarray, g: np.ndarray, G: np.ndarray, legal: np.ndarray, u: np.ndarray, params: dict,
        names: list[str], rounds: int):
    """One multiclass booster (num_class 4) with the custom objective. Returns (booster, info)."""
    import lightgbm as lgb
    hist: list = []
    p = dict(params, objective=make_objective(g, G, legal, u, hist), num_class=N_CLASS)
    p.pop("num_iterations", None)
    ds = lgb.Dataset(np.ascontiguousarray(X), label=np.zeros(X.shape[0]), feature_name=names,
                     params={"max_bin": p["max_bin"], "data_random_seed": p["data_random_seed"], "use_missing": True,
                             "zero_as_missing": False, "verbose": -1}, free_raw_data=True)
    bst = lgb.train(dict(p, num_iterations=int(rounds)), ds)
    info = {"rounds": int(rounds), "trees": bst.num_trees(), "num_class": N_CLASS, "loss_trace_first_last":
            [hist[0], hist[-1]] if hist else None, "loss_trace": hist[:: max(1, len(hist) // 50)]}
    return bst, info


def compile_multiclass(bst, p: int, n_class: int = N_CLASS):
    """Booster (num_class n_class, default 4) -> models.Flat with roots [n_class, rounds] (class = tree index %
    n_class)."""
    from .models import Flat, KIND_TREE
    d = bst.dump_model()
    if d.get("num_tree_per_iteration") != n_class:
        raise ValueError(f"expected {n_class} trees per iteration")
    fl = Flat(KIND_TREE, np.ones(n_class, bool), p)
    feat, thr, left, right, dleft, mtype, val = [], [], [], [], [], [], []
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

    ti = d["tree_info"]
    R = np.full((n_class, max(1, -(-len(ti) // n_class))), -1, np.int64)
    for i, t in enumerate(ti):
        R[i % n_class, i // n_class] = add(t["tree_structure"])
    fl.roots = R
    fl.feat = np.array(feat, np.int32)
    fl.thr = np.array(thr, np.float64)
    fl.left = np.array(left, np.int32)
    fl.right = np.array(right, np.int32)
    fl.dleft = np.array(dleft, np.bool_)
    fl.mtype = np.array(mtype, np.int8)
    fl.val = np.array(val, np.float64)
    return fl


@njit(cache=True)
def logits_rows(Xm, C, rows, roots, feat, thr, left, right, dleft, mtype, val):
    """Raw logits [len(rows), 4] of x = [Xm[r], C[r]] (compiled trees, models.tree_row)."""
    pm, pc = Xm.shape[1], C.shape[1]
    out = np.zeros((rows.shape[0], 4))
    x = np.empty(pm + pc)
    for i in range(rows.shape[0]):
        r = rows[i]
        for j in range(pm):
            x[j] = Xm[r, j]
        for j in range(pc):
            x[pm + j] = C[r, j]
        for h in range(4):
            out[i, h] = tree_row(x, h, roots, feat, thr, left, right, dleft, mtype, val)
    return out


@njit(cache=True)
def choose(logits, legal):
    """Legal argmax per row; exact ties: the first in KEEP, CLOSE, TO_LONG, TO_SHORT (KEEP must be legal)."""
    N = logits.shape[0]
    out = np.zeros(N, np.int8)
    for i in range(N):
        best = logits[i, 0]
        ba = 0
        for a in range(1, 4):
            if legal[i, a] and logits[i, a] > best:
                best = logits[i, a]
                ba = a
        out[i] = ba
    return out
