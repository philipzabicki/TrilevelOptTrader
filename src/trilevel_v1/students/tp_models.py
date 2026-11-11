"""Models of the target pilot (contract §6-§10): LightGBM multiclass (M1 / M3), LightGBM with the pairwise action
ranking objective (M2), the small shared-representation network (M4 / M4_CONTROL, NumPy + Adam, float64) and the
linear position policy with its trajectory optimiser (M5 / M5_CONTROL). Pure numerical code: arrays in, arrays
out; no I/O except explicit save / load."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
from numba import njit


# ------------------------------------------------------------------------------------------------ helpers
def argmax_first(S: np.ndarray) -> np.ndarray:
    """Row argmax; exact ties -> the first column (position order FLAT, LONG, SHORT; time order NOW ...)."""
    return np.argmax(np.asarray(S), axis=1).astype(np.int8)


def lgbm_params(cfg1: dict, cfg: dict, threads: int) -> dict:
    """lgbm15 of the v1 config (force_row_wise, deterministic, seeds 37, ...) with the pilot overrides."""
    from .models import lgbm_params as v1p
    p = v1p(cfg1, "lgbm15", threads)
    c = cfg["models"]["lgbm_common"]
    for k in ("num_leaves", "max_depth", "learning_rate", "min_data_in_leaf", "lambda_l2", "lambda_l1", "max_bin",
              "seed"):
        p[k] = c[k]
    p.pop("objective", None)
    p.pop("num_iterations", None)
    return p


def _dataset(X, label, w, names, p):
    import lightgbm as lgb
    return lgb.Dataset(np.ascontiguousarray(X), label=label, weight=w, feature_name=names,
                       params={"max_bin": p["max_bin"], "data_random_seed": p["data_random_seed"], "use_missing": True,
                               "zero_as_missing": False, "verbose": -1}, free_raw_data=True)


def fit_multiclass(X, y, w, num_class: int, iters: int, params: dict, names: list[str]):
    import lightgbm as lgb
    p = dict(params, objective="multiclass", num_class=int(num_class), num_iterations=int(iters))
    bst = lgb.train(p, _dataset(X, np.asarray(y, np.float64), np.asarray(w, np.float64), names, p))
    return bst, {"trees": bst.num_trees(), "iterations": int(iters), "num_class": int(num_class),
                 "classes_present": np.unique(y).astype(int).tolist(), "rows": int(len(y))}


def raw(bst, X, threads: int) -> np.ndarray:
    return np.asarray(bst.predict(np.ascontiguousarray(X), raw_score=True, num_threads=threads), np.float64)


def save_reload_check(bst, path: Path, X, threads: int) -> dict:
    """Save the booster, reload it, compare raw scores (1e-12 + 1e-10 |ref|) and the argmax decisions."""
    import lightgbm as lgb
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    bst.save_model(str(tmp))
    os.replace(tmp, path)
    b2 = lgb.Booster(model_file=str(path))
    a, b = raw(bst, X, threads), raw(b2, X, threads)
    ok_num = bool(np.all(np.abs(a - b) <= 1e-12 + 1e-10 * np.abs(a)))
    ok_dec = bool(np.array_equal(argmax_first(a), argmax_first(b)))
    return {"booster": b2, "max_abs": float(np.max(np.abs(a - b))) if a.size else 0.0, "scores_ok": ok_num,
            "decisions_equal": ok_dec, "ok": ok_num and ok_dec}


# ------------------------------------------------------------------------------------------------ M2 pairwise
@njit(cache=True)
def pairwise_grad_hess(Z, tgt, legal, w):
    """ell_i = w_i * mean_{a legal, a != a*} softplus(z_a - z_a*). Gradients +p (a) / -p (a*), diagonal hessians
    p(1 - p) for both, summed and divided by the number of comparisons; illegal actions 0. float64, stable."""
    N = Z.shape[0]
    g = np.zeros((N, 4))
    h = np.zeros((N, 4))
    loss = 0.0
    wsum = 0.0
    for i in range(N):
        a0 = tgt[i]
        m = 0
        for a in range(4):
            if legal[i, a] and a != a0:
                m += 1
        if m == 0 or not (w[i] > 0.0):
            continue
        wi = w[i]
        li = 0.0
        for a in range(4):
            if not legal[i, a] or a == a0:
                continue
            d = Z[i, a] - Z[i, a0]
            if d >= 0.0:
                e = math.exp(-d)
                p = 1.0 / (1.0 + e)
                sp = d + math.log1p(e)
            else:
                e = math.exp(d)
                p = e / (1.0 + e)
                sp = math.log1p(e)
            li += sp
            g[i, a] += wi * p / m
            g[i, a0] -= wi * p / m
            q = p * (1.0 - p)
            h[i, a] += wi * q / m
            h[i, a0] += wi * q / m
        loss += wi * li / m
        wsum += wi
    return g, h, loss, wsum


def fit_pairwise(X, tgt, legal, w, iters: int, params: dict, names: list[str]):
    """4-class LightGBM with the pairwise objective (weights inside grad / hess, no Dataset weights)."""
    import lightgbm as lgb
    tgt = np.ascontiguousarray(tgt, np.int64)
    legal = np.ascontiguousarray(legal, np.bool_)
    w = np.ascontiguousarray(w, np.float64)
    hist = []

    def fobj(preds, ds):
        P = np.asarray(preds, np.float64)
        if P.ndim == 1:
            P = P.reshape(4, -1).T
        gr, he, loss, ws = pairwise_grad_hess(np.ascontiguousarray(P), tgt, legal, w)
        hist.append(loss / max(ws, 1e-300))
        return gr, he

    p = dict(params, objective=fobj, num_class=4, num_iterations=int(iters))
    bst = lgb.train(p, _dataset(X, np.zeros(X.shape[0]), None, names, p))
    return bst, {"trees": bst.num_trees(), "iterations": int(iters), "rows": int(len(tgt)),
                 "loss_first_last": [hist[0], hist[-1]] if hist else None,
                 "loss_trace": hist[:: max(1, len(hist) // 25)]}


# ------------------------------------------------------------------------------------------------ preprocessing
def prep_fit(X: np.ndarray) -> dict:
    from .models import ridge_preprocess
    pre = ridge_preprocess(X)
    pre.pop("Z")
    return pre


def prep_apply(pre: dict, X: np.ndarray) -> np.ndarray:
    Z = np.where(np.isfinite(X), X, pre["med"][None, :])
    return np.ascontiguousarray((Z - pre["mu"][None, :]) / pre["sd"][None, :])


# ------------------------------------------------------------------------------------------------ M4 network
def mlp_init(p: int, hidden: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)

    def xav(fi, fo):
        a = math.sqrt(6.0 / (fi + fo))
        return rng.uniform(-a, a, (fi, fo))
    return {"W1": xav(p, hidden), "b1": np.zeros(hidden), "Wp": xav(hidden, 3), "bp": np.zeros(3),
            "Wa": xav(hidden, 3), "ba": np.zeros(3)}


PARAM_KEYS = ("W1", "b1", "Wp", "bp", "Wa", "ba")
WEIGHT_KEYS = ("W1", "Wp", "Wa")


def mlp_forward(th: dict, Z: np.ndarray):
    H = np.tanh(Z @ th["W1"] + th["b1"])
    return H, H @ th["Wp"] + th["bp"], H @ th["Wa"] + th["ba"]


def _logsoftmax(S):
    m = S.max(axis=1, keepdims=True)
    e = S - m
    return e - np.log(np.exp(e).sum(axis=1, keepdims=True))


def mlp_loss_grad(th: dict, Z, y, w, Za, U, M, V, lam_aux: float, l2: float):
    """Loss and gradients of L = sum w CE / B + lam_aux * L_aux + 0.5 l2 sum W^2.
    L_aux = mean over active horizons d of sum_i v_i m_id (a_id - u_id)^2 / sum_i v_i m_id (Za [b, p] aux inputs,
    U targets, M mask, V state weights)."""
    B = Z.shape[0]
    H, S, _ = mlp_forward(th, Z)
    ls = _logsoftmax(S)
    ce = -ls[np.arange(B), y]
    Lp = float((w * ce).sum() / B)
    P = np.exp(ls)
    dS = P.copy()
    dS[np.arange(B), y] -= 1.0
    dS *= (w / B)[:, None]
    g = {k: np.zeros_like(v) for k, v in th.items()}
    g["Wp"] += H.T @ dS
    g["bp"] += dS.sum(axis=0)
    dH = dS @ th["Wp"].T
    dpre = dH * (1.0 - H * H)
    g["W1"] += Z.T @ dpre
    g["b1"] += dpre.sum(axis=0)
    La = 0.0
    if lam_aux != 0.0 and Za is not None and len(Za):
        Ha, _, A = mlp_forward(th, Za)
        act = [d for d in range(U.shape[1]) if (M[:, d] & (V > 0)).any()]
        dA = np.zeros_like(A)
        for d in act:
            m = M[:, d] & (V > 0)
            den = float((V * m).sum())
            r = np.where(m, A[:, d] - np.where(m, U[:, d], 0.0), 0.0)
            La += float((V * r * r).sum() / den) / len(act)
            dA[:, d] = lam_aux * 2.0 * V * r / den / len(act)
        if act:
            g["Wa"] += Ha.T @ dA
            g["ba"] += dA.sum(axis=0)
            dHa = dA @ th["Wa"].T
            dprea = dHa * (1.0 - Ha * Ha)
            g["W1"] += Za.T @ dprea
            g["b1"] += dprea.sum(axis=0)
    reg = 0.0
    for k in WEIGHT_KEYS:
        reg += 0.5 * l2 * float((th[k] ** 2).sum())
        g[k] += l2 * th[k]
    return Lp + lam_aux * La + reg, {"position": Lp, "aux": La, "reg": reg}, g


def mlp_train(Z, y, w, aux: dict | None, mc: dict, lam_aux: float, seed: int, progress=None) -> tuple[dict, dict]:
    """3 epochs of Adam (global-norm clip) over deterministic shuffles; every main batch gets the next cyclic aux
    batch (no RNG consumed, so the main batch order is identical for any lam_aux)."""
    p = Z.shape[1]
    th = mlp_init(p, int(mc["hidden"]), seed)
    ad = mc["adam"]
    b1, b2, eps, lr = ad["beta1"], ad["beta2"], ad["eps"], ad["lr"]
    mom = {k: np.zeros_like(v) for k, v in th.items()}
    vel = {k: np.zeros_like(v) for k, v in th.items()}
    rng = np.random.default_rng(seed)
    N, Bm = Z.shape[0], int(mc["batch"])
    na = 0 if aux is None else len(aux["Z"])
    aptr, step = 0, 0
    trace = []
    for ep in range(int(mc["epochs"])):
        perm = rng.permutation(N)
        for s in range(0, N, Bm):
            ib = perm[s:s + Bm]
            if na:
                ia = (aptr + np.arange(min(int(mc["aux_batch"]), na))) % na
                aptr = (aptr + len(ia)) % na
                Za, U, M, V = aux["Z"][ia], aux["U"][ia], aux["M"][ia], aux["V"][ia]
            else:
                Za = U = M = V = None
            L, parts, g = mlp_loss_grad(th, Z[ib], y[ib], w[ib], Za, U, M, V, lam_aux, float(mc["l2_weights"]))
            gn = math.sqrt(sum(float((g[k] ** 2).sum()) for k in PARAM_KEYS))
            if gn > float(mc["clip_global_norm"]):
                sc = float(mc["clip_global_norm"]) / gn
                g = {k: v * sc for k, v in g.items()}
            step += 1
            for k in PARAM_KEYS:
                mom[k] = b1 * mom[k] + (1 - b1) * g[k]
                vel[k] = b2 * vel[k] + (1 - b2) * g[k] * g[k]
                mh = mom[k] / (1 - b1 ** step)
                vh = vel[k] / (1 - b2 ** step)
                th[k] = th[k] - lr * mh / (np.sqrt(vh) + eps)
            if step % 50 == 1:
                trace.append({"step": step, "epoch": ep, "loss": L, **parts, "grad_norm": gn})
        if progress:
            progress(ep)
    return th, {"steps": step, "trace": trace}


def mlp_save(th: dict, pre: dict, path: Path, meta: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, **th, med=pre["med"], mu=pre["mu"], sd=pre["sd"],
             meta=np.frombuffer(json.dumps(meta, sort_keys=True, default=str).encode(), dtype=np.uint8))
    os.replace(tmp, path)


def mlp_load(path: Path):
    with np.load(Path(path), allow_pickle=False) as z:
        th = {k: z[k].copy() for k in PARAM_KEYS}
        pre = {k: z[k].copy() for k in ("med", "mu", "sd")}
    return th, pre


# ------------------------------------------------------------------------------------------------ M5 linear policy
def softmax_fit(Z, y, w, alpha: float, maxiter: int, gtol: float) -> tuple[np.ndarray, np.ndarray, dict]:
    """Multinomial logistic regression: sum w CE / sum w + 0.5 alpha ||W||^2 (no bias penalty), L-BFGS from 0."""
    from scipy.optimize import minimize
    N, p = Z.shape
    W = np.asarray(w, np.float64)
    ws = W.sum()
    Y1 = np.zeros((N, 3))
    Y1[np.arange(N), y] = 1.0

    def f(v):
        Wm = v[:3 * p].reshape(3, p)
        b = v[3 * p:]
        S = Z @ Wm.T + b
        ls = _logsoftmax(S)
        L = -float((W * (ls * Y1).sum(axis=1)).sum() / ws) + 0.5 * alpha * float((Wm ** 2).sum())
        G = (np.exp(ls) - Y1) * (W / ws)[:, None]
        gW = G.T @ Z + alpha * Wm
        return L, np.r_[gW.ravel(), G.sum(axis=0)]

    r = minimize(f, np.zeros(3 * p + 3), jac=True, method="L-BFGS-B", options={"maxiter": int(maxiter),
                                                                                 "gtol": float(gtol)})
    return r.x[:3 * p].reshape(3, p).copy(), r.x[3 * p:].copy(), {"loss": float(r.fun), "iterations": int(r.nit),
                                                                  "converged": bool(r.success),
                                                                  "message": str(r.message)}


def linear_scores(Z: np.ndarray, W: np.ndarray, b: np.ndarray) -> np.ndarray:
    return Z @ W.T + b


def centre(theta: np.ndarray, p: int) -> np.ndarray:
    """Remove the common class component of the 3 x (p + 1) parameters (argmax unchanged)."""
    T = theta.reshape(3, p + 1)
    return (T - T.mean(axis=0, keepdims=True)).ravel()


def es_optimise(theta0: np.ndarray, p: int, fitness, es: dict, time_left, per_run_s: float, log=None) -> dict:
    """Bounded antithetic evolution strategy on the training J (contract §10). fitness(theta) -> metrics dict
    (with J, L_position, extra_tol5). Candidate 0 = the control. Every generation evaluates its 32 perturbations
    and then its new centre; a generation starts only if it fits in the remaining time (time_left() seconds minus
    the reserve). Returns the history and the best candidate (key: J, L_position, extra_tol5, index)."""
    from .tp_metrics import better_key
    rng = np.random.default_rng(int(es["seed"]))
    c = centre(np.asarray(theta0, np.float64), p)
    s0 = max(float(np.sqrt(np.mean(c ** 2))), 0.1)
    hist = []
    m0 = fitness(c)
    hist.append({"idx": 0, "gen": 0, "kind": "control", **_mk(m0)})
    best = (better_key(m0, 0), 0, c.copy(), m0)
    thetas = {0: c.copy()}
    status, gens_done = "COMPLETE", 0
    npop = int(es["population"])
    for gi in range(int(es["generations"])):
        need = (npop + 1) * per_run_s
        if time_left() - float(es["reserve_seconds"]) < need or len(hist) + npop + 1 > int(es["max_fitness_runs"]):
            status = "BUDGET_STOPPED"
            break
        sig = float(es["sigma_rel"][gi]) * s0
        eps = rng.standard_normal((npop // 2, c.size))
        cands = []
        for k in range(npop // 2):
            cands.append(c + sig * eps[k])
            cands.append(c - sig * eps[k])
        scored = []
        for th in cands:
            th = centre(th, p)
            m = fitness(th)
            idx = len(hist)
            hist.append({"idx": idx, "gen": gi + 1, "kind": "perturbation", "sigma": sig, **_mk(m)})
            thetas[idx] = th
            key = better_key(m, idx)
            scored.append((key, th))
            if key < best[0]:
                best = (key, idx, th.copy(), m)
        scored.sort(key=lambda z: z[0])
        elite = np.mean([th for _, th in scored[:int(es["elite"])]], axis=0)
        c = centre(0.5 * c + 0.5 * elite, p)
        m = fitness(c)
        idx = len(hist)
        hist.append({"idx": idx, "gen": gi + 1, "kind": "centre", **_mk(m)})
        thetas[idx] = c.copy()
        key = better_key(m, idx)
        if key < best[0]:
            best = (key, idx, c.copy(), m)
        gens_done = gi + 1
        if log:
            log(f"M5 generation {gi + 1}: centre J {m['J']:.6f}, best J {best[3]['J']:.6f} (idx {best[1]})")
    return {"status": status, "generations": gens_done, "runs": len(hist), "history": hist, "s0": s0,
            "best_idx": best[1], "best_theta": best[2], "best_metrics": best[3], "control_theta": thetas[0],
            "control_metrics": m0}


def _mk(m: dict) -> dict:
    return {"J": m["J"], "L_position": m["L_position"], "f1_tol5": m["tol5"]["f1"], "extra_tol5": m["extra_tol5"],
            "events_student": m["events_student"]}
