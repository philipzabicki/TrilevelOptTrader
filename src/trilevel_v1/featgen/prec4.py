"""Short precision / GPU check of the v4 evaluation (instruction 2026-11-09 "domkniecie wydajnosci", sections 2-4).

Reference = the default CPU float64 path (`cpu-f64`, bitwise v3). Checked execution variants on the SAME frozen set of
16 real configurations (4 x MA / ADX / VP / RP from the cost samples, configs/featgen_precision_set_v4.json), f4_h0 on
the frozen BASE (development rows only):

  cpu-f64+zf32   candidate columns Z stored as float32 (generator states float64; codes from the float32 values)
  hist-f32       control-state gradients and all correction histograms float32 (gains / leaves / D / loss float64)
  mixed          float32 gradients, float64 histogram sums

Checks per variant: NaN masks and value differences of Z, s0..s3 and score_v4 against the reference with the technical
tolerance 1e-5 + 1e-3 |ref| (execution tolerance, not an acceptance threshold), all exceedances, ranking reversals of
pairs separated by more than the sum of their tolerances (near ties and zero cases listed apart), repeatability of
repeated passes, wall time of the whole evaluation pass (16 configurations x 4 variants on one 8-thread pool, after a
warm-up), the work per family.

GPU part (CuPy, RTX 4060 Laptop): histograms of one real correction tree (3 levels, control routing, real BASE codes
Kx kept resident on the GPU, real Kz of an MA / RP / VP configuration, real control gradients) with (a) float32 atomic
sums, (b) fixed-order float32 chunk sums combined in float32, (c) fixed-order float32 chunk sums combined in float64
(mixed). Compared with the CPU Numba kernel on the same inputs (1 thread latency; 15 concurrent threads throughput -
real concurrency, not a division by the number of workers); compute, transfers and the whole tree timed apart with GPU
synchronisation; repeatability and the effect on split decisions. This is a HISTOGRAM measurement, not a measurement
of the whole evaluation.

Hard wall-clock limit for all new measurements of this module: `--limit-s` (default 600 s incl. warm-up and case
preparation); after it no new step starts, the partial result is written.

    PYTHONPATH=src .venv/Scripts/python.exe -m trilevel_v1.featgen.prec4
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from numba import njit

from hlhist.io import atomic_write_json

from . import common, cost4, data, eval4, gen3, metric4

SET_PATH = data.ROOT / "configs" / "featgen_precision_set_v4.json"
FAMS = ("MA", "ADX", "VP", "RP")
VARIANTS = (("cpu-f64", "float64"), ("cpu-f64", "float32"), ("hist-f32", "float64"), ("mixed", "float64"))
TOL_ABS, TOL_REL = 1e-5, 1e-3


def out_dir(cfg) -> Path:
    return data.ROOT / cfg["output"]["search_root_v4"] / "precision"


def tol(ref: float) -> float:
    return TOL_ABS + TOL_REL * abs(ref)


# ------------------------------------------------------------------------------------------------ frozen set
def _period(fam, p) -> float:
    if fam == "MA":
        return p["ma_period"]
    if fam == "ADX":
        return max(p["adx_period"], p["atr_period"], p["posDM_period"], p["negDM_period"])
    return p["long_half_life"]


def precision_set(cfg) -> dict:
    """Frozen once (written before any comparison): per family, from the 100 cost samples (seed 37, LHS, independent
    of any score) sorted by the principal period (MA period; ADX longest period; VP / RP long half-life), the samples
    at ranks round(q (N-1)), q = 0, 1/3, 2/3, 1: shortest, two middle, longest (long memory)."""
    if SET_PATH.exists():
        return json.loads(SET_PATH.read_text())
    smp = json.loads((cost4.out_dir(cfg) / "samples.json").read_text())["samples"]
    out = {"rule": precision_set.__doc__.split("\n", 1)[1].strip().replace("\n", " "),
           "source": "data/results/featgen/v4/cost/samples.json", "oracle": "f4_h0", "case": "BASE",
           "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"), "configs": {}}
    for fam in FAMS:
        s = sorted(smp[fam], key=lambda x: (_period(fam, x["params"]), x["key"]))
        idx = [round(q * (len(s) - 1)) for q in (0, 1 / 3, 2 / 3, 1)]
        out["configs"][fam] = [dict(s[i], principal_period=_period(fam, s[i]["params"])) for i in idx]
    SET_PATH.write_text(json.dumps(out, indent=1))
    return out


# ------------------------------------------------------------------------------------------------ CPU variants
def eval_pass(sm, Zs, workers=8) -> dict:
    """All (configuration, variant) tasks of the set on one pool; returns per key the variant records + wall."""
    tasks = [(k, v) for k in Zs for v in range(metric4.N_SHIFTS + 1)]
    out = {k: {} for k in Zs}
    t0 = time.perf_counter()

    def one(t):
        k, v = t
        Z, names = Zs[k]
        return k, v, sm.variant(Z, names, v)
    with ThreadPoolExecutor(workers) as ex:
        for k, v, r in ex.map(one, tasks):
            out[k][v] = r
    wall = time.perf_counter() - t0
    res = {}
    for k, vs in out.items():
        a = metric4.StageMetric4.assemble(vs)
        res[k] = {"s": a["s"], "score_v4": a["score_v4"], "status": a["status"], "work_s": float(sum(a["variant_s"])),
                  "blocks": {v: vs[v]["blocks"] for v in vs}, "replayed": [vs[v]["trees_replayed"] for v in sorted(vs)]}
    return {"wall_s": wall, "records": res}


def compare(ref: dict, var: dict, fam_of: dict) -> dict:
    exc, maxerr = [], {"s": 0.0, "score_v4": 0.0}
    for k, r in ref.items():
        x = var[k]
        for i in range(4):
            a, b = r["s"][i], x["s"][i]
            if a is None or b is None:
                if a != b:
                    exc.append({"key": k, "what": f"s{i}", "ref": a, "var": b})
                continue
            e = abs(a - b)
            maxerr["s"] = max(maxerr["s"], e)
            if e > tol(a):
                exc.append({"key": k, "family": fam_of[k], "what": f"s{i}", "ref": a, "var": b, "err": e, "tol": tol(a)})
        a, b = r["score_v4"], x["score_v4"]
        if a is not None and b is not None:
            e = abs(a - b)
            maxerr["score_v4"] = max(maxerr["score_v4"], e)
            if e > tol(a):
                exc.append({"key": k, "family": fam_of[k], "what": "score_v4", "ref": a, "var": b, "err": e,
                            "tol": tol(a)})
    rev, near = [], []
    keys = [k for k in ref if ref[k]["score_v4"] is not None and var[k]["score_v4"] is not None]
    for i, j in itertools.combinations(keys, 2):
        a, b = ref[i]["score_v4"], ref[j]["score_v4"]
        c, d = var[i]["score_v4"], var[j]["score_v4"]
        sep = abs(a - b) > tol(a) + tol(b)
        flipped = (a - b) * (c - d) < 0 or ((a - b) != 0 and c == d)
        rec = {"pair": [i, j], "families": [fam_of[i], fam_of[j]], "ref": [a, b], "var": [c, d]}
        if flipped and sep:
            rev.append(rec)
        elif flipped or not sep:
            near.append(dict(rec, flipped=bool(flipped)))
    zero = [k for k in keys if abs(ref[k]["score_v4"]) <= tol(ref[k]["score_v4"])]
    exact = sum(1 for k in ref if ref[k]["s"] == var[k]["s"])
    return {"max_abs_err": maxerr, "exceedances": exc, "rank_reversals": rev, "near_ties": near,
            "zero_cases": zero, "bitwise_equal_configs": exact, "configs": len(ref), "pass": not exc and not rev}


# ------------------------------------------------------------------------------------------------ CPU histogram kernel
@njit(cache=True, nogil=True)
def cpu_tree_hist(Kx, Kz, nc, g, h, node_lv, nb, depth, Hs, Hsp, out):
    """Histograms of one tree with the arithmetic of metric4._fit_tree8 (row order, left children only for d > 0,
    right = parent - left), routing given (node_lv[d, t]); writes every level's histograms to out[d, q, j, b, 0..6]."""
    kx = Kx.shape[1]
    k = kx + Kz.shape[1]
    n_level = 1
    for d in range(depth):
        for q in range(n_level):
            if d > 0 and q % 2 == 1:
                continue
            for j in range(k):
                for b in range(nb):
                    for s in range(8):
                        Hs[q, j, b, s] = 0.0
        for t in range(nc):
            q = node_lv[d, t]
            if d > 0 and q % 2 == 1:
                continue
            g0 = g[t, 0]; g1 = g[t, 1]; g2 = g[t, 2]
            h0 = h[t, 0]; h1 = h[t, 1]; h2 = h[t, 2]
            for j in range(k):
                c = Kx[t, j] if j < kx else Kz[t, j - kx]
                Hs[q, j, c, 0] += g0
                Hs[q, j, c, 1] += g1
                Hs[q, j, c, 2] += g2
                Hs[q, j, c, 3] += h0
                Hs[q, j, c, 4] += h1
                Hs[q, j, c, 5] += h2
                Hs[q, j, c, 6] += 1.0
        if d > 0:
            for q in range(1, n_level, 2):
                p = q // 2
                for j in range(k):
                    for b in range(nb):
                        for s in range(7):
                            Hs[q, j, b, s] = Hsp[p, j, b, s] - Hs[q - 1, j, b, s]
        for q in range(n_level):
            for j in range(k):
                for b in range(nb):
                    for s in range(7):
                        Hsp[q, j, b, s] = Hs[q, j, b, s]
                        out[d, q, j, b, s] = Hs[q, j, b, s]
        n_level *= 2


@njit(cache=True)
def best_splits(Hl, n_level, nb, lam, min_rows):
    """Best split (column, threshold, missing-left) per node of a level from histograms Hl[q, j, b, 7] (float64
    arithmetic of _fit_tree8)."""
    k = Hl.shape[1]
    miss = nb - 1
    res = np.full((n_level, 3), -1, np.int64)
    for q in range(n_level):
        GP = np.zeros(3)
        HP = np.zeros(3)
        CP = 0.0
        for b in range(nb):
            CP += Hl[q, 0, b, 6]
            for a in range(3):
                GP[a] += Hl[q, 0, b, a]
                HP[a] += Hl[q, 0, b, 3 + a]
        par = 0.0
        for a in range(3):
            if HP[a] + lam > 0.0:
                par += GP[a] * GP[a] / (HP[a] + lam)
        best = 0.0
        for j in range(k):
            GL = np.zeros(3)
            HL = np.zeros(3)
            CL = 0.0
            for t in range(nb - 2):
                CL += Hl[q, j, t, 6]
                for a in range(3):
                    GL[a] += Hl[q, j, t, a]
                    HL[a] += Hl[q, j, t, 3 + a]
                for ml in range(2):
                    cl = CL + (Hl[q, j, miss, 6] if ml == 1 else 0.0)
                    if cl < min_rows or CP - cl < min_rows:
                        continue
                    tot = 0.0
                    for a in range(3):
                        gl = GL[a] + (Hl[q, j, miss, a] if ml == 1 else 0.0)
                        hl = HL[a] + (Hl[q, j, miss, 3 + a] if ml == 1 else 0.0)
                        gr = GP[a] - gl
                        hr = HP[a] - hl
                        if hl + lam > 0.0:
                            tot += gl * gl / (hl + lam)
                        if hr + lam > 0.0:
                            tot += gr * gr / (hr + lam)
                    gain = 0.5 * (tot - par)
                    if gain > best:
                        best = gain
                        res[q, 0], res[q, 1], res[q, 2] = j, t, ml
    return res


def control_routing(Kx, nc, depth, nb, T_col, T_thr, T_ml, tr):
    """node_lv[d, t] = node of C row t at level d of control tree `tr` (the routing of a replayed tree)."""
    node = np.zeros((depth, nc), np.int8)
    q = np.zeros(nc, np.int64)
    off = 0
    for d in range(depth):
        node[d] = q
        c = T_col[tr, off + q]
        code = Kx[np.arange(nc), np.maximum(c, 0)]
        thr = T_thr[tr, off + q]
        ml = T_ml[tr, off + q]
        left = np.where(code == nb - 1, ml, code <= thr)
        q = np.where(c < 0, 2 * q, np.where(left, 2 * q, 2 * q + 1))
        off = 2 * off + 1
    return node


# ------------------------------------------------------------------------------------------------ GPU kernels
_CU = r"""
extern "C" __global__ void hist_chunk(const unsigned char* K, const int n, const int k, const int col_off,
        const int ktot, const float* g, const float* h, const signed char* node, const int chunk, const int nb,
        float* part)
{   // deterministic: thread = (chunk, column, bin), rows of the chunk in order; part[c][q][col][b][7] float32
    const int c = blockIdx.x, col = blockIdx.y, b = threadIdx.x;
    if (b >= nb) return;
    float acc[4][7];
    for (int q = 0; q < 4; q++) for (int s = 0; s < 7; s++) acc[q][s] = 0.f;
    const int r0 = c * chunk; const int r1 = min(n, r0 + chunk);
    for (int r = r0; r < r1; r++) {
        if (K[(long long)r * k + col] == b) {
            const int q = node[r];
            acc[q][0] += g[3*r]; acc[q][1] += g[3*r+1]; acc[q][2] += g[3*r+2];
            acc[q][3] += h[3*r]; acc[q][4] += h[3*r+1]; acc[q][5] += h[3*r+2]; acc[q][6] += 1.f;
        }
    }
    for (int q = 0; q < 4; q++) for (int s = 0; s < 7; s++)
        part[((((long long)c * 4 + q) * ktot + col_off + col) * nb + b) * 7 + s] = acc[q][s];
}
extern "C" __global__ void reduce_f64(const float* part, const int nchunk, const int m, double* out)
{   // fixed order over chunks, float64 accumulation
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m) return;
    double s = 0.0;
    for (int c = 0; c < nchunk; c++) s += (double)part[(long long)c * m + i];
    out[i] = s;
}
extern "C" __global__ void reduce_f32(const float* part, const int nchunk, const int m, float* out)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m) return;
    float s = 0.f;
    for (int c = 0; c < nchunk; c++) s += part[(long long)c * m + i];
    out[i] = s;
}
extern "C" __global__ void hist_atomic(const unsigned char* K, const int n, const int k, const int col_off,
        const int ktot, const float* g, const float* h, const signed char* node, const int nb, float* hist)
{   // thread = row; float32 atomics into hist[q][col][b][7] (order of the sums not fixed)
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n) return;
    const int q = node[r];
    const float v[7] = {g[3*r], g[3*r+1], g[3*r+2], h[3*r], h[3*r+1], h[3*r+2], 1.f};
    for (int col = 0; col < k; col++) {
        const int b = K[(long long)r * k + col];
        float* dst = hist + (((long long)q * ktot + col_off + col) * nb + b) * 7;
        for (int s = 0; s < 7; s++) atomicAdd(dst + s, v[s]);
    }
}
"""


class GpuHist:
    def __init__(self, Kx, nb, chunk=1024):
        import cupy as cp
        self.cp = cp
        mod = cp.RawModule(code=_CU)
        self.k_chunk = mod.get_function("hist_chunk")
        self.k_r64 = mod.get_function("reduce_f64")
        self.k_r32 = mod.get_function("reduce_f32")
        self.k_atom = mod.get_function("hist_atomic")
        self.Kx = cp.asarray(np.ascontiguousarray(Kx))          # resident between calls
        self.nb, self.chunk = nb, chunk

    def tree(self, Kz_d, g_d, h_d, node_d, mode, depth):
        """Histograms of all `depth` levels (all nodes, no subtraction); returns device array [depth,4,k,nb,7]."""
        cp = self.cp
        n, kx = self.Kx.shape
        kz = Kz_d.shape[1]
        k = kx + kz
        nch = (n + self.chunk - 1) // self.chunk
        m = 4 * k * self.nb * 7
        out = cp.empty((depth, m), cp.float64 if mode == "mixed" else cp.float32)
        part = cp.empty(nch * m, cp.float32) if mode != "atomic" else None
        for d in range(depth):
            nd = node_d[d]
            if mode == "atomic":
                o = out[d]
                o.fill(0)
                for K, kk, off in ((self.Kx, kx, 0), (Kz_d, kz, kx)):
                    if kk:
                        self.k_atom(((n + 255) // 256,), (256,), (K, np.int32(n), np.int32(kk), np.int32(off),
                                                                  np.int32(k), g_d, h_d, nd, np.int32(self.nb), o))
                continue
            part.fill(0)
            for K, kk, off in ((self.Kx, kx, 0), (Kz_d, kz, kx)):
                if kk:
                    self.k_chunk((nch, kk), (self.nb,), (K, np.int32(n), np.int32(kk), np.int32(off), np.int32(k),
                                                          g_d, h_d, nd, np.int32(self.chunk), np.int32(self.nb), part))
            red = self.k_r64 if mode == "mixed" else self.k_r32
            red(((m + 255) // 256,), (256,), (part, np.int32(nch), np.int32(m), out[d]))
        return out.reshape(depth, 4, k, self.nb, 7)


def gpu_bench(case, Zs, fam_keys, deadline, log) -> dict:
    """Real inputs: scheme ranking1, control tree 0 routing and gradients (+ trees 0..7 for the split check)."""
    import cupy as cp
    sm = case.sm
    s = sm.schemes["ranking1"]
    c = sm.cc
    nb, depth, nc = sm.nb, int(c["depth"]), s["nc"]
    Kx = np.ascontiguousarray(s["Kx"][:nc])
    T_col, T_thr, T_ml = s["trace"][0], s["trace"][1], s["trace"][2]
    TG, TH, _ = s["states"]
    trees = T_col.shape[0]
    routes = [control_routing(Kx, nc, depth, nb, T_col, T_thr, T_ml, t) for t in range(trees)]
    gpu = GpuHist(Kx, nb)
    props = cp.cuda.runtime.getDeviceProperties(0)
    res = {"device": props["name"].decode(), "cupy": cp.__version__, "rows_C": int(nc), "x_columns": int(Kx.shape[1]),
           "bins": nb, "depth": depth, "chunk_rows": gpu.chunk, "cases": {}}
    ev = cp.cuda.Event
    for fam, key in fam_keys:
        if time.time() >= deadline:
            res["stopped_by_limit"] = True
            break
        Z, names = Zs[key]
        Kz = metric4.codes_matrix_fast(Z[s["CV"]], nc, int(c["bins"]))[:nc]
        Kz = np.ascontiguousarray(Kz)
        k = Kx.shape[1] + Kz.shape[1]
        g64, h64 = np.ascontiguousarray(TG[0]), np.ascontiguousarray(TH)
        # CPU reference (float64 / float32 histograms, real arithmetic of _fit_tree8)
        nmax = 2 ** (depth - 1)
        out64 = np.zeros((depth, nmax, k, nb, 7))
        H, Hp = np.zeros((nmax, k, nb, 8)), np.zeros((nmax, k, nb, 8))
        cpu_tree_hist(Kx, Kz, nc, g64, h64, routes[0], nb, depth, H, Hp, out64)          # warm
        t = []
        for _ in range(5):
            t0 = time.perf_counter()
            cpu_tree_hist(Kx, Kz, nc, g64, h64, routes[0], nb, depth, H, Hp, out64)
            t.append(time.perf_counter() - t0)
        cpu1 = float(np.median(t))
        g32, h32 = g64.astype(np.float32), h64.astype(np.float32)
        out32 = np.zeros((depth, nmax, k, nb, 7), np.float32)
        H32, Hp32 = np.zeros((nmax, k, nb, 8), np.float32), np.zeros((nmax, k, nb, 8), np.float32)
        cpu_tree_hist(Kx, Kz, nc, g32, h32, routes[0], nb, depth, H32, Hp32, out32)
        t = []
        for _ in range(5):
            t0 = time.perf_counter()
            cpu_tree_hist(Kx, Kz, nc, g32, h32, routes[0], nb, depth, H32, Hp32, out32)
            t.append(time.perf_counter() - t0)
        cpu1_32 = float(np.median(t))

        def cpu_conc(nthr=15, reps=4):                   # real concurrent throughput, own buffers per thread
            def job(_):
                Hb, Hpb = np.zeros((nmax, k, nb, 8)), np.zeros((nmax, k, nb, 8))
                ob = np.zeros((depth, nmax, k, nb, 7))
                for _r in range(reps):
                    cpu_tree_hist(Kx, Kz, nc, g64, h64, routes[0], nb, depth, Hb, Hpb, ob)
            t0 = time.perf_counter()
            with ThreadPoolExecutor(nthr) as ex:
                list(ex.map(job, range(nthr)))
            return nthr * reps / (time.perf_counter() - t0)
        cpu_tps = cpu_conc()
        # GPU: transfers apart, compute apart, whole tree
        node_d = cp.asarray(routes[0])
        cp.cuda.Device().synchronize()
        e0, e1 = ev(), ev()
        tr_kz, tr_g, tr_back = [], [], []
        for _ in range(5):
            e0.record(); Kz_d = cp.asarray(Kz); e1.record(); e1.synchronize()
            tr_kz.append(cp.cuda.get_elapsed_time(e0, e1) / 1e3)
            e0.record(); g_d = cp.asarray(g32); h_d = cp.asarray(h32); e1.record(); e1.synchronize()
            tr_g.append(cp.cuda.get_elapsed_time(e0, e1) / 1e3)
        modes = {}
        for mode in ("atomic", "chunk_f32", "mixed"):
            gpu.tree(Kz_d, g_d, h_d, node_d, mode, depth)                                  # warm / compile
            cp.cuda.Device().synchronize()
            ts, outs = [], []
            for _ in range(5):
                e0.record()
                o = gpu.tree(Kz_d, g_d, h_d, node_d, mode, depth)
                e1.record(); e1.synchronize()
                ts.append(cp.cuda.get_elapsed_time(e0, e1) / 1e3)
                e0.record(); oh = cp.asnumpy(o); e1.record(); e1.synchronize()
                tr_back.append(cp.cuda.get_elapsed_time(e0, e1) / 1e3)
                outs.append(oh)
            rep_equal = all(np.array_equal(outs[0], x) for x in outs[1:])
            o = outs[0].astype(np.float64)
            # compare with the CPU float64 histograms on the nodes the CPU builds (all after subtraction)
            err, rel = 0.0, 0.0
            for d in range(depth):
                nl = 2 ** d
                a, b = out64[d, :nl, :, :, :6], o[d, :nl, :, :, :6]
                err = max(err, float(np.max(np.abs(a - b))))
                rel = max(rel, float(np.max(np.abs(a - b)) / max(np.max(np.abs(a)), 1e-300)))
            cnt_ok = bool(np.array_equal(out64[:, :, :, :, 6], o[:, :nmax, :, :, 6]))
            # split decisions: every control tree's gradients, GPU vs CPU float64 histograms
            diff, tot = 0, 0
            for tr in range(trees):
                if time.time() >= deadline:
                    break
                gd = cp.asarray(TG[tr].astype(np.float32))
                nd = cp.asarray(routes[tr])
                og = cp.asnumpy(gpu.tree(Kz_d, gd, h_d, nd, mode, depth)).astype(np.float64)
                oc = np.zeros((depth, nmax, k, nb, 7))
                cpu_tree_hist(Kx, Kz, nc, np.ascontiguousarray(TG[tr]), h64, routes[tr], nb, depth, H, Hp, oc)
                for d in range(depth):
                    nl = 2 ** d
                    a = best_splits(np.ascontiguousarray(oc[d, :nl]), nl, nb, float(c["lambda"]),
                                    float(c["min_rows_leaf"]))
                    b = best_splits(np.ascontiguousarray(og[d, :nl]), nl, nb, float(c["lambda"]),
                                    float(c["min_rows_leaf"]))
                    diff += int(np.sum(np.any(a != b, axis=1)))
                    tot += nl
            modes[mode] = {"compute_s_median": float(np.median(ts)), "compute_s_spread": [min(ts), max(ts)],
                           "repeat_bitwise_equal": rep_equal, "max_abs_err_vs_cpu64": err, "max_rel_err_vs_cpu64": rel,
                           "counts_exact": cnt_ok, "split_decisions_differ": diff, "split_decisions": tot}
        d2h = float(np.median(tr_back))
        whole = {m: float(np.median(tr_kz)) + float(np.median(tr_g)) + v["compute_s_median"] + d2h
                 for m, v in modes.items()}
        res["cases"][fam] = {"key": key, "z_columns": int(Kz.shape[1]), "columns_total": int(k),
                             "cpu_1thread_tree_s_f64": cpu1, "cpu_1thread_tree_s_f32": cpu1_32,
                             "cpu_15threads_trees_per_s_f64": cpu_tps,
                             "h2d_kz_s": float(np.median(tr_kz)), "h2d_grad_s": float(np.median(tr_g)),
                             "d2h_hist_s": d2h, "modes": modes, "gpu_whole_tree_s": whole,
                             "gpu_whole_trees_per_s": {m: 1.0 / v for m, v in whole.items()}}
        log(f"  GPU {fam}: cpu1 {cpu1 * 1e3:.1f} ms, cpu15 {cpu_tps:.0f} trees/s, gpu "
            f"{ {m: round(v['compute_s_median'] * 1e3, 2) for m, v in modes.items()} } ms compute, "
            f"whole { {m: round(v * 1e3, 2) for m, v in whole.items()} } ms")
    return res


# ------------------------------------------------------------------------------------------------ driver
def run(limit_s: float = 600.0, workers: int = 8, reps: int = 3, log=print) -> dict:
    t_start = time.time()
    deadline = t_start + limit_s
    cfg = gen3.config()
    pset = precision_set(cfg)                                 # frozen before any comparison
    res = {"instruction": "2026-11-09 domkniecie wydajnosci, sections 3-4", "limit_s": limit_s,
           "started": time.strftime("%Y-%m-%d %H:%M:%S"), "machine": cost4.machine(), "set": pset,
           "tolerance": f"{TOL_ABS} + {TOL_REL} x |reference| (technical execution tolerance; s0..s3 and score_v4)",
           "workers": workers, "reps": reps, "steps": {}, "skipped": []}
    res["machine"]["gpu_note"] = "see gpu section"
    rss = common.PeakRSS(every=0.2)
    t0 = time.perf_counter()
    case = eval4.Case("f4_h0", cfg, [], log=lambda *a: None, label="BASE")
    res["case"] = {"prepare_s": time.perf_counter() - t0, "scope_default": case.scope, "bp_hash": case.bp_hash}
    log(f"case ready {res['case']['prepare_s']:.1f}s")
    fam_of, items = {}, []
    for fam in FAMS:
        for x in pset["configs"][fam]:
            fam_of[x["key"]] = fam
            items.append((fam, x))
    t0 = time.perf_counter()

    def gen(it):
        fam, x = it
        t = time.perf_counter()
        Z = gen3.make(fam, x["params"]).run(case.ctx.cols)
        return x["key"], (Z, gen3.column_names(fam, x["params"])), time.perf_counter() - t
    Z64, gen_s = {}, {}
    with ThreadPoolExecutor(workers) as ex:
        for k, z, dt in ex.map(gen, items):
            Z64[k], gen_s[k] = z, dt
    res["generate"] = {"wall_s": time.perf_counter() - t0, "per_config_s": gen_s}
    t0 = time.perf_counter()
    Z32 = {k: (z.astype(np.float32), n) for k, (z, n) in Z64.items()}
    res["cast_f32_s"] = time.perf_counter() - t0
    zdiff = {}
    for k, (z, _) in Z64.items():
        z32 = Z32[k][0].astype(np.float64)
        fin = np.isfinite(z)
        nan_same = bool(np.array_equal(fin, np.isfinite(z32)))
        a = np.abs(z - z32)[fin]
        rel = (a / np.maximum(np.abs(z[fin]), 1e-300)) if a.size else a
        zdiff[k] = {"family": fam_of[k], "columns": int(z.shape[1]), "nan_mask_equal": nan_same,
                    "max_abs": float(a.max()) if a.size else 0.0, "max_rel": float(rel.max()) if a.size else 0.0,
                    "bytes_f64": int(z.nbytes), "bytes_f32": int(Z32[k][0].nbytes)}
    res["z_float32"] = zdiff
    log(f"generated 16 configs {res['generate']['wall_s']:.1f}s; Z f32 nan masks equal: "
        f"{all(v['nan_mask_equal'] for v in zdiff.values())}")
    sm = case.sm
    warm = {k: Z64[k] for k in [pset["configs"]["MA"][0]["key"], pset["configs"]["ADX"][0]["key"]]}
    for prec, fdt in VARIANTS:
        name = prec if fdt == "float64" else f"{prec}+zf32"
        if time.time() >= deadline:
            res["skipped"].append(name)
            continue
        sm.set_exec(prec, fdt)
        Zs = Z64 if fdt == "float64" else Z32
        wz = warm if fdt == "float64" else {k: Z32[k] for k in warm}
        t0 = time.perf_counter()
        eval_pass(sm, wz, workers)                             # warm-up (JIT compile / cache load)
        warm_s = time.perf_counter() - t0
        passes = []
        for r in range(reps):
            if time.time() >= deadline and r > 0:
                res["skipped"].append(f"{name} rep {r}")
                break
            passes.append(eval_pass(sm, Zs, workers))
        rep_eq = all(p["records"][k]["s"] == passes[0]["records"][k]["s"] for p in passes[1:] for k in Zs)
        walls = [p["wall_s"] for p in passes]
        work = {f: float(np.median([sum(p["records"][k]["work_s"] for k in Zs if fam_of[k] == f) for p in passes]))
                for f in FAMS}
        res["steps"][name] = {"exec_id": sm.exec_id, "scope": sm.scope, "warmup_s": warm_s, "wall_s": walls,
                              "wall_median_s": float(np.median(walls)), "work_by_family_s": work,
                              "repeat_identical": rep_eq, "records": passes[0]["records"]}
        log(f"{name}: wall {[round(w, 2) for w in walls]} s, warm {warm_s:.1f}s, repeat identical {rep_eq}")
    sm.set_exec("cpu-f64", "float64")
    ref = res["steps"].get("cpu-f64", {}).get("records")
    if ref:
        for name, st in res["steps"].items():
            if name != "cpu-f64":
                st["check"] = compare(ref, st["records"], fam_of)
                st["speed_vs_ref"] = res["steps"]["cpu-f64"]["wall_median_s"] / st["wall_median_s"]
                log(f"{name}: pass {st['check']['pass']}, max err {st['check']['max_abs_err']}, "
                    f"exceed {len(st['check']['exceedances'])}, reversals {len(st['check']['rank_reversals'])}, "
                    f"speed {st['speed_vs_ref']:.3f}x")
    # cross-check with the stored cost-trial scores (same configurations, same default scope)
    try:
        cc = json.loads((cost4.out_dir(cfg) / "cost.json").read_text())["cases"]["f4_h0/BASE"]["trials"]
        stored = {r["key"]: r.get("score_v4") for t in cc.values() for r in t.get("records", [])}
        res["stored_cost_scores_equal"] = {k: (stored.get(k) == ref[k]["score_v4"]) if k in stored else None
                                           for k in ref} if ref else None
    except Exception as e:                                    # pragma: no cover - informational
        res["stored_cost_scores_equal"] = f"not checked: {e}"
    if time.time() < deadline:
        fk = [("MA", pset["configs"]["MA"][1]["key"]), ("RP", pset["configs"]["RP"][1]["key"]),
              ("VP", pset["configs"]["VP"][1]["key"])]
        try:
            res["gpu"] = gpu_bench(case, Z64, fk, deadline, log)
        except Exception as e:
            res["gpu"] = {"error": f"{type(e).__name__}: {e}"}
            log(f"GPU failed: {e}")
    else:
        res["skipped"].append("gpu")
    res["peak_rss_gb"] = rss.gb()
    rss.stop()
    res["total_wall_s"] = time.time() - t_start
    res["limit_exceeded_s"] = max(0.0, res["total_wall_s"] - limit_s)
    od = out_dir(cfg)
    od.mkdir(parents=True, exist_ok=True)
    atomic_write_json(res, od / "precision.json")
    log(f"done {res['total_wall_s']:.0f}s (limit {limit_s:.0f}s) -> {od / 'precision.json'}")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit-s", type=float, default=600.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--freeze-only", action="store_true", help="write the frozen configuration set and exit")
    a = ap.parse_args(argv)
    if a.freeze_only:
        print(json.dumps(precision_set(gen3.config()), indent=1))
        return
    log = lambda s: print(time.strftime("%H:%M:%S"), s, flush=True)     # noqa: E731
    run(a.limit_s, a.workers, a.reps, log)


if __name__ == "__main__":
    main()
