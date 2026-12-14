"""GPU (PyTorch) counterpart of `metric5.Stage` for the rounds selector: F0, control and candidate corrections fitted
with `gbdt_gpu` (batched, float32 by default), scores assembled with `metric5.combine` exactly as the CPU Stage.

Not bit-identical to metric5 (float32, unordered GPU sums): a separate engine, selected explicitly. The binning
(edges, uint8 codes) is the CPU code of gbdt5, unchanged, so the codes of `rounds6.fold_codes` can be reused.

Prototype (2026-12-14): not used by any running study.
"""
from __future__ import annotations

import time

import numpy as np
import torch

from . import gbdt5, gbdt_gpu as GG, metric5

STAGE_GPU_VERSION = "stage-gpu-0.1"


def _bin(X, rows, nbins, pool=None):
    out = np.empty((len(rows), X.shape[1]), np.uint8)
    edges = []

    def one(j):
        x = np.ascontiguousarray(X[rows, j])
        e = gbdt5.column_edges(x, nbins)
        gbdt5.codes(x, e, nbins, out, j)
        return e
    edges = list(pool.map(one, range(X.shape[1]))) if pool is not None else [one(j) for j in range(X.shape[1])]
    return out, edges


def _apply_edges(X, rows, edges, nbins):
    out = np.empty((len(rows), X.shape[1]), np.uint8)
    for j, e in enumerate(edges):
        gbdt5.codes(np.ascontiguousarray(X[rows, j]), e, nbins, out, j)
    return out


class GpuStage:
    """One frozen BASE+ on one teacher (same folds, shifts rule and score as metric5.Stage)."""

    def __init__(self, teacher, X: np.ndarray, names: list[str], cfg: dict, device=None, dtype=torch.float32,
                 pool=None, batch_bytes: int = 1 << 30, log=print, x_hashes: list[str] | None = None,
                 f0: str = "gpu"):
        t0 = time.perf_counter()
        self.x_hashes = x_hashes or [metric5.col_hash(X[:, j]) for j in range(X.shape[1])]
        self.bp_hash = metric5.sha([list(names), self.x_hashes])
        self.t, self.cfg, self.names = teacher, cfg, list(names)
        self.ref, self.cc = dict(cfg["reference"]), dict(cfg["correction"])
        self.dev = torch.device(device) if device is not None else GG.device_default()
        self.dt, self.batch_bytes, self.log = dtype, int(batch_bytes), log
        self.kx = X.shape[1]
        self.timing = {"binning_s": 0.0, "f0_s": 0.0, "control_s": 0.0}
        nbr, nbc = int(self.ref["bins"]), int(self.cc["bins"])
        r, c = self.ref, self.cc
        self.folds = []
        tb = time.perf_counter()
        prep = []
        for f in teacher.folds:
            tr, ve = f["train"], f["val"]
            a, b = f["val_block"]
            KT_tr, e_r = _bin(X, tr, nbr, pool)
            KT_v = _apply_edges(X, ve, e_r, nbr)
            Kx_tr, e_c = _bin(X, tr, nbc, pool)
            Kx_v = _apply_edges(X, ve, e_c, nbc)
            prep.append((f, tr, ve, a, b, KT_tr, KT_v, Kx_tr, Kx_v))
        self.timing["binning_s"] = time.perf_counter() - tb
        # F0: on the GPU (all folds at once, rows padded) or the gbdt5 CPU fit of metric5.Stage (f0="cpu")
        tf = time.perf_counter()
        T = lambda x: torch.as_tensor(x, device=self.dev)                               # noqa: E731
        Q, w = GG.pad_stack([np.ascontiguousarray(teacher.q[p[1]]) for p in prep])
        Qv, wv = GG.pad_stack([np.ascontiguousarray(teacher.q[p[2]]) for p in prep])
        Q, w = T(Q).to(self.dt), T(w).to(self.dt)
        if f0 == "gpu":
            init = [GG.init_logits(teacher.q[p[1]], float(r["init_pseudocount"])) for p in prep]
            KT, _ = GG.pad_stack([p[5] for p in prep])
            Fi, _ = GG.pad_stack([np.tile(i, (len(p[1]), 1)) for i, p in zip(init, prep)])
            Fi = T(Fi).to(self.dt)
            m0 = GG.fit(T(KT), Fi, Q, w, int(r["rounds"]), int(r["depth"]), nbr + 1, float(r["lambda"]),
                        float(r["learning_rate"]), float(r["max_step"]), float(r["min_rows_leaf"]))
            F0_tr = Fi + m0["D"]
            KTv, _ = GG.pad_stack([p[6] for p in prep])
            Fiv, _ = GG.pad_stack([np.tile(i, (len(p[2]), 1)) for i, p in zip(init, prep)])
            F0_v = T(Fiv).to(self.dt) + GG.predict(T(KTv), m0)
        elif f0 == "cpu":
            ftr, fv = [], []
            for p in prep:
                qtr = np.ascontiguousarray(teacher.q[p[1]])
                mdl = gbdt5.f0_fit(np.ascontiguousarray(p[5].T), qtr,
                                   gbdt5.init_logits(qtr, float(r["init_pseudocount"])), r)
                ftr.append(mdl["F_train"])
                fv.append(gbdt5.f0_predict(mdl, np.ascontiguousarray(p[6].T)))
            F0_tr = T(GG.pad_stack(ftr)[0]).to(self.dt)
            F0_v = T(GG.pad_stack(fv)[0]).to(self.dt)
        else:
            raise ValueError(f"f0 engine {f0!r}: 'gpu' or 'cpu'")
        self._sync()
        self.timing["f0_s"] = time.perf_counter() - tf
        # control D_X of all folds at once
        tc = time.perf_counter()
        Kx, _ = GG.pad_stack([p[7] for p in prep])
        Kxv, _ = GG.pad_stack([p[8] for p in prep])
        ctrl = GG.fit(T(Kx), F0_tr, Q, w, int(c["trees"]), int(c["depth"]), nbc + 1, float(c["lambda"]),
                      float(c["learning_rate"]), float(c["max_step"]), float(c["min_rows_leaf"]), record=True)
        Dv = GG.predict(T(Kxv), ctrl)
        Qv, wv = T(Qv).to(self.dt), T(wv).to(self.dt)
        L_ctrl = GG.ce_sum(F0_v + Dv, Qv, wv).cpu().numpy()
        L_f0 = GG.ce_sum(F0_v, Qv, wv).cpu().numpy()
        self._sync()
        self.timing["control_s"] = time.perf_counter() - tc
        for i, (f, tr, ve, a, b, _, _, Kx_tr, Kx_v) in enumerate(prep):
            n, nv = len(tr), len(ve)
            self.folds.append({"fold": f["fold"], "train": tr, "val": ve, "a": a, "b": b, "n_val": b - a,
                               "val_local": torch.as_tensor((ve - a).astype(np.int64), device=self.dev),
                               "Kx_tr": T(Kx_tr), "Kx_v": T(Kx_v), "F0_tr": F0_tr[i, :n].contiguous(),
                               "F0_v": F0_v[i, :nv].contiguous(), "qtr": Q[i, :n].contiguous(),
                               "qv": Qv[i, :nv].contiguous(), "L_control": float(L_ctrl[i]),
                               "L_f0": float(L_f0[i]),
                               "ctrl": {"S": ctrl["S"][i:i + 1, :, :n], "nodes": ctrl["nodes"][i:i + 1, :, :, :n],
                                        "best": ctrl["best"][i:i + 1], "GP": ctrl["GP"][i:i + 1]}})
        self.Kx, self.Kxv = T(Kx), T(Kxv)
        self.F0_tr, self.F0_v, self.Q, self.w, self.Qv, self.wv = F0_tr, F0_v, Q, w, Qv, wv
        self.ctrl = ctrl
        vl, _ = GG.pad_stack([(p[2] - p[3]).astype(np.int64) for p in prep])
        self.val_local = T(vl)
        self.n_val = T(np.array([p[4] - p[3] for p in prep], np.int64))
        self.L_control = float(sum(f["L_control"] for f in self.folds))
        self.n_eval = int(sum(len(f["val"]) for f in self.folds))
        self.shifts = None
        self.timing["prepare_s"] = time.perf_counter() - t0

    def _sync(self):
        if self.dev.type == "cuda":
            torch.cuda.synchronize(self.dev)

    def set_shifts(self, material: dict) -> None:
        self.shift_material = dict(material, rule=metric5.SHIFT_RULE, base_plus_hash=self.bp_hash,
                                   teacher=self.t.sid)
        self.shifts = {f["fold"]: metric5.fold_shifts(f["n_val"], dict(self.shift_material, fold=f["fold"]))
                       for f in self.folds}

    # ---- candidates
    def score_pool(self, pool: "GpuPool", select: list[int] | None = None) -> list[dict]:
        """Scores of pool candidates `select` (all if None): gbdt5.candidate_fit's exact fast path for every
        (fold, candidate) at once. Z columns of all candidates form one column set; per control tree and level one
        histogram + split search tells which candidate's Z beats the control (z_wins); only those (fold, candidate)
        pairs are fitted in full on [X, Z] (one batch) and predicted on the validation variants."""
        if self.shifts is None:
            raise RuntimeError("shifts are not set")
        c = self.cc
        nb, trees, depth = int(c["bins"]) + 1, int(c["trees"]), int(c["depth"])
        lam, lr, cap, mr = float(c["lambda"]), float(c["learning_rate"]), float(c["max_step"]), \
            float(c["min_rows_leaf"])
        sel = list(range(pool.C)) if select is None else list(select)
        Cs = len(sel)
        cols = np.concatenate([np.arange(pool.start[i], pool.start[i] + pool.kz[i]) for i in sel])
        owner = torch.as_tensor(np.repeat(np.arange(Cs), pool.kz[sel]), device=self.dev)
        cols_t = torch.as_tensor(cols, device=self.dev)
        Zs = pool.Z.index_select(2, cols_t)                                         # [B, n, Zs]
        B = Zs.shape[0]
        ct = self.ctrl
        win = torch.zeros((B, trees, Cs), dtype=torch.bool, device=self.dev)
        for tr in range(trees):
            for d in range(depth):
                L = 2 ** d
                base = L - 1
                H = GG._hist(Zs, ct["nodes"][:, tr, d], ct["S"][:, tr], L, nb, 1 << 24)
                g = GG._gains(H, ct["GP"][:, tr, base:base + L], lam, cap, mr).view(B, L, Zs.shape[2], -1).amax(-1)
                colwin = (g > ct["best"][:, tr, base:base + L, None]).any(1).to(torch.uint8)    # [B, Zs]
                cw = torch.zeros((B, Cs), dtype=torch.uint8, device=self.dev)
                cw.scatter_reduce_(1, owner.expand(B, -1), colwin, reduce="amax")
                win[:, tr] |= cw.bool()
        pairs = torch.nonzero(win.any(1))                                            # [W, 2] (fold, candidate)
        Lc = np.array([f["L_control"] for f in self.folds])
        Lall = np.repeat(Lc[:, None, None], Cs, 1).repeat(metric5.N_SHIFTS + 1, 2)  # [B, Cs, variants]
        if len(pairs):
            Lw, used = self._fit_pairs(pool, sel, pairs, nb, trees, depth, lam, lr, cap, mr)
            pc = pairs.cpu().numpy()
            for (b, i), Lv, u in zip(pc, Lw, used):
                if u:
                    Lall[b, i] = Lv
        zt = float(self.cfg["score"]["control_loss_zero_mean_ce"])
        res = []
        for i in range(Cs):
            Ls = [float(sum(Lall[b, i, j] for b in range(B))) for j in range(metric5.N_SHIFTS + 1)]
            res.append(metric5.combine(float(Lc.sum()), Ls, self.n_eval, zt))
        return res

    def _fit_pairs(self, pool, sel, pairs, nb, trees, depth, lam, lr, cap, mr):
        """Full fits on [X, Z] of the (fold, candidate) pairs where Z wins, in batches; validation losses of the
        unshifted and shifted variants. Returns ([W, variants] losses, [W] whether a Z split was used)."""
        bw = pairs[:, 0]
        ci = [sel[i] for i in pairs[:, 1].cpu().numpy()]
        kzw = pool.kz[ci]
        kzm = int(kzw.max())
        colidx = np.full((len(ci), kzm), pool.zero_col, np.int64)                  # padding -> the all-zero column
        for j, i in enumerate(ci):
            colidx[j, :pool.kz[i]] = np.arange(pool.start[i], pool.start[i] + pool.kz[i])
        colidx = torch.as_tensor(colidx, device=self.dev)
        n, kx = self.Kx.shape[1], self.Kx.shape[2]
        nv = self.Kxv.shape[1]
        sh = torch.as_tensor([[0] + list(self.shifts[f["fold"]]) for f in self.folds], device=self.dev)
        per = max(1, self.batch_bytes // max(1, n * (kx + kzm) * 8))
        outL, outU = [], []
        for s0 in range(0, len(ci), per):
            b = bw[s0:s0 + per]
            cx = colidx[s0:s0 + per]
            W = len(b)
            Kz = pool.Z[b[:, None, None], torch.arange(n, device=self.dev)[None, :, None], cx[:, None, :]]
            K = torch.cat([self.Kx[b], Kz], 2)
            m = GG.fit(K, self.F0_tr[b], self.Q[b], self.w[b], trees, depth, nb, lam, lr, cap, mr)
            outU.append((m["col"] >= kx).flatten(1).any(1))
            Ls = []
            for v in range(metric5.N_SHIFTS + 1):
                zidx = (self.val_local[b] - sh[b, v][:, None]) % self.n_val[b][:, None]          # [W, nv]
                Kb = pool.Zb[b[:, None, None], zidx[:, :, None], cx[:, None, :]]
                D = GG.predict(torch.cat([self.Kxv[b], Kb], 2), m)
                Ls.append(GG.ce_sum(self.F0_v[b] + D, self.Qv[b], self.wv[b]))
            outL.append(torch.stack(Ls, 1))
        return torch.cat(outL).cpu().numpy(), torch.cat(outU).cpu().numpy()

    def score_codes(self, cands: list[list[tuple[np.ndarray, np.ndarray]]]) -> list[dict]:
        """cands[i] = per-fold codes of candidate i (host arrays) -> metric5.combine record per candidate."""
        return self.score_pool(GpuPool(self, cands))

    def fold_codes(self, Z: np.ndarray):
        """Codes of a candidate Z (same binning as metric5.Stage.evaluate_fold)."""
        nbc = int(self.cc["bins"])
        out = []
        for f in self.folds:
            tr, a, b = f["train"], f["a"], f["b"]
            Kz_tr = np.empty((len(tr), Z.shape[1]), np.uint8)
            Kz_b = np.empty((b - a, Z.shape[1]), np.uint8)
            for j in range(Z.shape[1]):
                zt = np.ascontiguousarray(Z[tr, j], dtype=np.float64)
                e = gbdt5.column_edges(zt, nbc)
                gbdt5.codes(zt, e, nbc, Kz_tr, j)
                gbdt5.codes(np.ascontiguousarray(Z[a:b, j], dtype=np.float64), e, nbc, Kz_b, j)
            out.append((Kz_tr, Kz_b))
        return out

    def evaluate(self, Z: np.ndarray) -> dict:
        return self.score_codes([self.fold_codes(np.ascontiguousarray(Z, dtype=np.float64))])[0]


class GpuPool:
    """Codes of pool candidates on the device, uploaded once for all rounds (folds and blocks fixed by the teacher):
    Z [B folds, n train rows (padded), Ztot + 1] and Zb [B, n_val (padded), Ztot + 1], the candidates' Z columns side
    by side, last column all zero (padding); candidate i owns columns start[i] .. start[i] + kz[i]."""

    def __init__(self, stage: GpuStage, codes: list[list[tuple[np.ndarray, np.ndarray]]]):
        self.C = len(codes)
        self.kz = np.array([cc[0][0].shape[1] for cc in codes], np.int64)
        self.start = np.concatenate([[0], np.cumsum(self.kz)[:-1]]).astype(np.int64)
        tot = int(self.kz.sum())
        self.zero_col = tot
        B = len(stage.folds)
        n = stage.Kx.shape[1]
        nblk = max(f["n_val"] for f in stage.folds)
        Z = np.zeros((B, n, tot + 1), np.uint8)
        Zb = np.zeros((B, nblk, tot + 1), np.uint8)
        for fi in range(B):
            for i, cc in enumerate(codes):
                ztr, zb = cc[fi]
                Z[fi, :ztr.shape[0], self.start[i]:self.start[i] + self.kz[i]] = ztr
                Zb[fi, :zb.shape[0], self.start[i]:self.start[i] + self.kz[i]] = zb
        self.Z = torch.as_tensor(Z, device=stage.dev)
        self.Zb = torch.as_tensor(Zb, device=stage.dev)
