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
                 pool=None, batch_bytes: int = 1 << 28, log=print, x_hashes: list[str] | None = None,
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
    def fold_losses(self, fi: int, Kz: torch.Tensor, Kb: torch.Tensor, kx_ok: bool = True) -> list[dict]:
        """Candidates of fold fi given as GPU code tensors Kz [C, n, kz] (train rows) and Kb [C, n_val, kz]
        (validation block), padding columns = 0. Exact fast path of gbdt5.candidate_fit: z_wins on the control
        trees for all candidates at once; only candidates where Z wins somewhere are fitted in full on [X, Z]."""
        f, c = self.folds[fi], self.cc
        nbc, trees, depth = int(c["bins"]), int(c["trees"]), int(c["depth"])
        lam, lr, cap, mr = float(c["lambda"]), float(c["learning_rate"]), float(c["max_step"]), float(c["min_rows_leaf"])
        C, n, kz = Kz.shape
        kx = f["Kx_tr"].shape[1]
        start = GG.z_wins(Kz, f["ctrl"], 0, nbc + 1, lam, cap, mr)
        winners = torch.nonzero(start < trees).flatten()
        L = np.full((C, metric5.N_SHIFTS + 1), f["L_control"])
        z_used = np.zeros(C, bool)
        if len(winners):
            per = max(1, self.batch_bytes // max(1, n * (kx + kz) * 8))
            nv = f["F0_v"].shape[0]
            variants = [0] + list(self.shifts[f["fold"]])
            out_L, out_used = [], []
            for s0 in range(0, len(winners), per):
                idx = winners[s0:s0 + per]
                B = len(idx)
                K = torch.cat([f["Kx_tr"].expand(B, -1, -1), Kz[idx]], 2)
                ones = torch.ones((B, n), dtype=self.dt, device=self.dev)
                m = GG.fit(K, f["F0_tr"].expand(B, -1, -1), f["qtr"].expand(B, -1, -1), ones, trees, depth, nbc + 1,
                           lam, lr, cap, mr)
                out_used.append((m["col"] >= kx).flatten(1).any(1))
                wv = torch.ones((B, nv), dtype=self.dt, device=self.dev)
                Ls = []
                Kbi = Kb[idx]
                for d in variants:
                    zidx = (f["val_local"] - d) % f["n_val"]
                    Kv = torch.cat([f["Kx_v"].expand(B, -1, -1), Kbi[:, zidx]], 2)
                    D = GG.predict(Kv, m)
                    Ls.append(GG.ce_sum(f["F0_v"].expand(B, -1, -1) + D, f["qv"].expand(B, -1, -1), wv))
                out_L.append(torch.stack(Ls, 1))
            Lw = torch.cat(out_L).cpu().numpy()
            used = torch.cat(out_used).cpu().numpy()
            wi = winners.cpu().numpy()
            for j, i in enumerate(wi):
                if used[j]:
                    L[i] = Lw[j]
                    z_used[i] = True
        return [{"fold": f["fold"], "L_control": f["L_control"], "L": [float(x) for x in L[i]],
                 "z_used": bool(z_used[i])} for i in range(C)]

    def upload(self, codes: list[list[tuple[np.ndarray, np.ndarray]]]) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Per fold (Kz [C, n, kzmax], Kb [C, n_val, kzmax]) on the device from rounds6.fold_codes outputs."""
        kzmax = max(cc[0][0].shape[1] for cc in codes)
        out = []
        for fi, f in enumerate(self.folds):
            n = len(f["train"])
            Kz = torch.zeros((len(codes), n, kzmax), dtype=torch.uint8, device=self.dev)
            Kb = torch.zeros((len(codes), f["n_val"], kzmax), dtype=torch.uint8, device=self.dev)
            for i, cc in enumerate(codes):
                ztr, zb = cc[fi]
                Kz[i, :, :ztr.shape[1]] = torch.as_tensor(ztr, device=self.dev)
                Kb[i, :, :zb.shape[1]] = torch.as_tensor(zb, device=self.dev)
            out.append((Kz, Kb))
        self._kz_of = np.array([cc[0][0].shape[1] for cc in codes])
        return out

    def score_gpu(self, dev_codes: list[tuple[torch.Tensor, torch.Tensor]], select=None) -> list[dict]:
        """Scores of the candidates (rows `select` of the uploaded tensors, all if None)."""
        if self.shifts is None:
            raise RuntimeError("shifts are not set")
        rows = np.arange(dev_codes[0][0].shape[0]) if select is None else np.asarray(
            select.cpu() if torch.is_tensor(select) else select)
        kz = self._kz_of[rows]
        per_fold = [[None] * len(rows) for _ in dev_codes]
        for g in np.unique(kz):                       # candidates grouped by their own Z width (no padding work)
            pos = np.flatnonzero(kz == g)
            idx = torch.as_tensor(rows[pos], device=self.dev)
            for fi, (Kz, Kb) in enumerate(dev_codes):
                part = self.fold_losses(fi, Kz[idx, :, :g], Kb[idx, :, :g])
                for j, p in zip(pos, part):
                    per_fold[fi][j] = p
        zt = float(self.cfg["score"]["control_loss_zero_mean_ce"])
        res = []
        for i in range(len(per_fold[0])):
            parts = [pf[i] for pf in per_fold]
            Lc = float(sum(p["L_control"] for p in parts))
            Ls = [float(sum(p["L"][j] for p in parts)) for j in range(metric5.N_SHIFTS + 1)]
            res.append(metric5.combine(Lc, Ls, self.n_eval, zt))
        return res

    def score_codes(self, cands: list[list[tuple[np.ndarray, np.ndarray]]]) -> list[dict]:
        """cands[i] = per-fold codes of candidate i (host arrays) -> metric5.combine record per candidate."""
        return self.score_gpu(self.upload(cands))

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
