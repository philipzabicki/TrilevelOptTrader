"""Composable Stage-2 signal-network search space, validator, canonicalizer and evolutionary operators.

Covers all 8 modern token mixers implemented in `nets2.blocks` (RoPE attention, Mamba-2 SSD, LRU, mLSTM, sLSTM,
cuDNN GRU, ConvNeXt-1D depthwise causal conv, TSMixer), minute vs PatchTST stems, 1..4 pre-norm residual blocks
with single or dual-parallel hybrid mixers (`sum` / `gate` / `concat`), SwiGLU / MLP / none FFNs, last / mean /
attention readouts, and training hyperparameters (`lr`, `batch`, `weight_decay`).

Every sampled or mutated genome is guaranteed structurally valid for `nets2.model.EnsembleNet` and bounded to a
configurable hardware parameter / activation budget (RTX 4060 8 GB) without inheriting any thresholds from v1.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from typing import Any

import numpy as np

from . import blocks as BL, model as M

VERSION = "nets2_space-1.0"

WINDOWS = (4, 8, 16, 32, 64, 128)
PATCH_SIZES = (2, 4, 8)
WIDTHS = (32, 48, 64, 96, 128, 192, 256)
NORMS = ("ln", "rms")
COMBINES = ("sum", "gate", "concat")
READOUTS = ("last", "mean", "attn")
HEAD_ACTS = ("GELU", "SiLU", "ReLU")
FFN_KINDS = ("none", "swiglu", "mlp")
FFN_MULTS = (1.5, 2.0, 3.0, 4.0)
BATCHES = (128, 256, 512, 1024)
LR_BOUNDS = (3e-5, 2e-3)
WD_BOUNDS = (1e-6, 3e-2)
DROPOUT_MAX = 0.35

DEFAULT_MAX_PARAMS = 2_500_000          # per member (fits E=6 on RTX 4060 8 GB with microbatching)
DEFAULT_MAX_TOKENS_QUADRATIC = 64       # for W=128 quadratic mixers (mamba2/mlstm/lru/slstm) use patching or fast mixers


def _divisors_for_rope(d: int) -> list[int]:
    return [h for h in (1, 2, 4, 8) if d % h == 0 and (d // h) % 2 == 0]


def _divisors(x: int, choices=(1, 2, 4, 8)) -> list[int]:
    return [h for h in choices if x % h == 0]


def _choice(rng: np.random.Generator, seq):
    return seq[int(rng.integers(0, len(seq)))]


def _log_uniform(rng: np.random.Generator, lo: float, hi: float) -> float:
    return float(math.exp(rng.uniform(math.log(lo), math.log(hi))))


def _round_sig(x: float, sig: int = 4) -> float:
    if x == 0.0:
        return 0.0
    p = sig - 1 - int(math.floor(math.log10(abs(x))))
    return round(float(x), max(p, 0))


def sample_mixer(rng: np.random.Generator, d: int, T: int, allowed: tuple[str, ...] = BL.MIXERS) -> dict:
    """Sample one valid mixer spec for model width `d` and sequence length `T`."""
    pool = list(allowed)
    # Avoid O(T^2) heavy sequential/parallel scans on very long minute sequences (encourage patching for W=128)
    if T > DEFAULT_MAX_TOKENS_QUADRATIC:
        fast = [m for m in pool if m not in ("slstm", "mlstm", "mamba2", "lru")]
        if fast:
            pool = fast
    kind = _choice(rng, pool)
    if kind == "attn":
        heads = _choice(rng, _divisors_for_rope(d))
        return {"type": "attn", "heads": int(heads), "causal": bool(rng.integers(0, 2))}
    if kind == "mamba2":
        expand = int(_choice(rng, (1, 2)))
        di = expand * d
        hds = [hd for hd in (8, 16, 32, 64) if di % hd == 0]
        headdim = int(_choice(rng, hds))
        d_state = int(_choice(rng, (8, 16, 32, 64)))
        conv = int(_choice(rng, (2, 4)))
        return {"type": "mamba2", "expand": expand, "headdim": headdim, "d_state": d_state, "conv": conv}
    if kind == "lru":
        state = int(_choice(rng, (32, 64, 128)))
        r_min = float(_choice(rng, (0.0, 0.5, 0.8, 0.9)))
        max_phase = float(_choice(rng, (math.pi / 4.0, math.pi / 2.0, math.pi, 2.0 * math.pi)))
        return {"type": "lru", "state": state, "r_min": r_min, "max_phase": round(max_phase, 6)}
    if kind == "mlstm":
        heads = int(_choice(rng, _divisors(2 * d, (2, 4, 8))))
        conv = int(_choice(rng, (2, 4)))
        return {"type": "mlstm", "heads": heads, "conv": conv}
    if kind == "slstm":
        heads = int(_choice(rng, _divisors(d, (2, 4, 8))))
        return {"type": "slstm", "heads": heads}
    if kind == "gru":
        return {"type": "gru"}
    if kind == "conv":
        kernel = int(_choice(rng, (2, 3, 5, 7)))
        max_dl = max(1, min(8, T // max(kernel, 2)))
        dls = [dl for dl in (1, 2, 4, 8) if dl <= max_dl] or [1]
        return {"type": "conv", "kernel": kernel, "dilation": int(_choice(rng, dls))}
    if kind == "tsmixer":
        return {"type": "tsmixer", "act": str(_choice(rng, HEAD_ACTS))}
    raise ValueError(kind)


def repair_mixer(spec: dict, d: int, T: int) -> dict:
    """Repair a mixer spec after width `d` or token count `T` changes (keeps semantics, enforces divisibility)."""
    s = copy.deepcopy(spec)
    k = s["type"]
    if k == "attn":
        hs = _divisors_for_rope(d)
        s["heads"] = min(hs, key=lambda h: abs(h - int(s["heads"])))
    elif k == "mamba2":
        di = int(s["expand"]) * d
        hds = [hd for hd in (8, 16, 32, 64) if di % hd == 0]
        if not hds:
            s["expand"] = 2
            di = 2 * d
            hds = [hd for hd in (8, 16, 32, 64) if di % hd == 0]
        s["headdim"] = min(hds, key=lambda hd: abs(hd - int(s["headdim"])))
    elif k == "mlstm":
        hs = _divisors(2 * d, (1, 2, 4, 8))
        s["heads"] = min(hs, key=lambda h: abs(h - int(s["heads"])))
    elif k == "slstm":
        hs = _divisors(d, (1, 2, 4, 8))
        s["heads"] = min(hs, key=lambda h: abs(h - int(s["heads"])))
    elif k == "conv":
        max_dl = max(1, min(8, T // max(int(s["kernel"]), 2)))
        dls = [dl for dl in (1, 2, 4, 8) if dl <= max_dl] or [1]
        s["dilation"] = min(dls, key=lambda dl: abs(dl - int(s["dilation"])))
    return s


def sample_ffn(rng: np.random.Generator) -> dict:
    kind = str(_choice(rng, FFN_KINDS))
    if kind == "none":
        return {"kind": "none"}
    mult = float(_choice(rng, FFN_MULTS))
    if kind == "swiglu":
        return {"kind": "swiglu", "mult": mult}
    return {"kind": "mlp", "mult": mult, "act": str(_choice(rng, HEAD_ACTS))}


def sample_block(rng: np.random.Generator, d: int, T: int, dual_p: float = 0.30,
                 allowed: tuple[str, ...] = BL.MIXERS) -> dict:
    n_mix = 2 if rng.random() < dual_p else 1
    mixers = [sample_mixer(rng, d, T, allowed) for _ in range(n_mix)]
    if n_mix == 2 and mixers[0]["type"] == mixers[1]["type"]:
        # Prefer heterogeneous hybrid branches when dual-mixer is chosen
        alt = tuple(m for m in allowed if m != mixers[0]["type"])
        if alt:
            mixers[1] = sample_mixer(rng, d, T, alt)
    blk: dict[str, Any] = {"mixers": mixers, "ffn": sample_ffn(rng)}
    if n_mix == 2:
        blk["combine"] = str(_choice(rng, COMBINES))
    return blk


def repair_genome(genome: dict) -> dict:
    """Enforce internal consistency (stem patch <= W, repaired mixer head divisors, canonical keys)."""
    g = copy.deepcopy(genome)
    W = int(g["window"])
    st = dict(g["stem"])
    if st["kind"] == "patch":
        ps = [p for p in PATCH_SIZES if p < W] or [2]
        if W <= 2:
            st = {"kind": "minute", "pos": st.get("pos", "none")}
        else:
            st["patch"] = min(ps, key=lambda p: abs(p - int(st.get("patch", 4))))
    else:
        st = {"kind": "minute", "pos": st.get("pos", "none")}
    g["stem"] = st
    d = int(g["d"])
    T = M.n_tokens(g)
    blocks = []
    for blk in g["blocks"]:
        nb = copy.deepcopy(blk)
        nb["mixers"] = [repair_mixer(m, d, T) for m in nb["mixers"]]
        if len(nb["mixers"]) == 1:
            nb.pop("combine", None)
        else:
            nb["combine"] = nb.get("combine", "sum")
        blocks.append(nb)
    g["blocks"] = blocks
    dp = g.get("dropout", {})
    g["dropout"] = {
        "res": round(float(np.clip(dp.get("res", 0.0), 0.0, DROPOUT_MAX)), 3),
        "attn": round(float(np.clip(dp.get("attn", 0.0), 0.0, DROPOUT_MAX)), 3),
        "head": round(float(np.clip(dp.get("head", 0.0), 0.0, DROPOUT_MAX)), 3),
    }
    return g


def validate_candidate(cand: dict, n_feat: int, max_params: int = DEFAULT_MAX_PARAMS) -> tuple[bool, str, int]:
    """Validate both structural buildability (via meta-device build) and parameter cap."""
    try:
        gm = repair_genome(cand["genome"])
        tr = cand["training"]
        if int(gm["window"]) < 2 or not (1 <= len(gm["blocks"]) <= 6):
            return False, "window or block count out of range", 0
        if float(tr["lr"]) <= 0 or float(tr["weight_decay"]) < 0 or int(tr["batch"]) < 16:
            return False, "invalid training hyperparameters", 0
        np_cnt = M.n_params(gm, n_feat)
        if np_cnt > max_params:
            return False, f"params {np_cnt} > max_params {max_params}", np_cnt
        return True, "ok", np_cnt
    except Exception as e:
        return False, f"{type(e).__name__}: {e}", 0


def canonical_json(cand: dict) -> str:
    return json.dumps({"genome": repair_genome(cand["genome"]), "training": cand["training"]},
                      sort_keys=True, separators=(",", ":"))


def candidate_id(cand: dict) -> str:
    return "g_" + hashlib.sha256(canonical_json(cand).encode("utf-8")).hexdigest()[:16]


def sample_training(rng: np.random.Generator) -> dict:
    return {
        "lr": _round_sig(_log_uniform(rng, *LR_BOUNDS), 4),
        "batch": int(_choice(rng, BATCHES)),
        "weight_decay": _round_sig(_log_uniform(rng, *WD_BOUNDS), 4),
    }


def sample_candidate(rng: np.random.Generator, n_feat: int, max_params: int = DEFAULT_MAX_PARAMS,
                     allowed: tuple[str, ...] = BL.MIXERS, max_tries: int = 64) -> dict:
    """Sample a valid random `(genome, training)` candidate within `max_params`."""
    for _ in range(max_tries):
        W = int(_choice(rng, WINDOWS))
        if W >= 64 and rng.random() < 0.70:
            patch = int(_choice(rng, [p for p in PATCH_SIZES if p < W]))
            stem = {"kind": "patch", "patch": patch, "pos": str(_choice(rng, ("none", "learned")))}
        elif W >= 8 and rng.random() < 0.30:
            patch = int(_choice(rng, [p for p in PATCH_SIZES if p < W]))
            stem = {"kind": "patch", "patch": patch, "pos": str(_choice(rng, ("none", "learned")))}
        else:
            stem = {"kind": "minute", "pos": str(_choice(rng, ("none", "learned")))}
        d = int(_choice(rng, WIDTHS))
        n_blocks = int(_choice(rng, (1, 2, 3, 4)))
        tmp = {"window": W, "stem": stem, "d": d}
        T = M.n_tokens(tmp)
        shared_arch = rng.random() < 0.45
        if shared_arch:
            proto = sample_block(rng, d, T, dual_p=0.30, allowed=allowed)
            blocks = [copy.deepcopy(proto) for _ in range(n_blocks)]
            # For stacked convs, optionally step dilation 1, 2, 4, ...
            if len(proto["mixers"]) == 1 and proto["mixers"][0]["type"] == "conv" and rng.random() < 0.6:
                for idx, blk in enumerate(blocks):
                    blk["mixers"][0]["dilation"] = min(8, 2 ** idx)
        else:
            blocks = [sample_block(rng, d, T, dual_p=0.28, allowed=allowed) for _ in range(n_blocks)]
        dp_res = 0.0 if rng.random() < 0.35 else round(float(rng.uniform(0.02, DROPOUT_MAX)), 3)
        dp_attn = 0.0 if rng.random() < 0.45 else round(float(rng.uniform(0.02, DROPOUT_MAX)), 3)
        dp_head = 0.0 if rng.random() < 0.35 else round(float(rng.uniform(0.02, DROPOUT_MAX)), 3)
        gm = repair_genome({
            "window": W,
            "stem": stem,
            "d": d,
            "norm": str(_choice(rng, NORMS)),
            "blocks": blocks,
            "readout": str(_choice(rng, READOUTS)),
            "dropout": {"res": dp_res, "attn": dp_attn, "head": dp_head},
            "head_act": str(_choice(rng, HEAD_ACTS)),
        })
        cand = {"genome": gm, "training": sample_training(rng)}
        ok, _, _ = validate_candidate(cand, n_feat, max_params=max_params)
        if ok:
            return cand
    raise RuntimeError(f"failed to sample valid candidate under max_params={max_params} in {max_tries} tries")


def mutate_candidate(parent: dict, rng: np.random.Generator, n_feat: int, max_params: int = DEFAULT_MAX_PARAMS,
                     allowed: tuple[str, ...] = BL.MIXERS, n_edits: int | None = None) -> dict:
    """Apply 1..2 targeted architectural or training mutations to a parent candidate (Regularized Evolution)."""
    ops = [
        "window", "stem", "width", "norm", "readout", "dropout", "head_act",
        "swap_mixer", "toggle_dual", "add_block", "drop_block", "ffn",
        "lr", "batch", "weight_decay",
    ]
    for _ in range(48):
        cand = copy.deepcopy(parent)
        gm, tr = cand["genome"], cand["training"]
        k_edits = int(_choice(rng, (1, 1, 2))) if n_edits is None else int(n_edits)
        chosen_ops = [str(_choice(rng, ops)) for _ in range(k_edits)]
        for op in chosen_ops:
            T = M.n_tokens(gm)
            d = int(gm["d"])
            if op == "window":
                idx = WINDOWS.index(min(WINDOWS, key=lambda w: abs(w - int(gm["window"]))))
                step = int(_choice(rng, (-1, 1)))
                gm["window"] = WINDOWS[int(np.clip(idx + step, 0, len(WINDOWS) - 1))]
            elif op == "stem":
                W = int(gm["window"])
                if gm["stem"]["kind"] == "minute" and W >= 8:
                    gm["stem"] = {"kind": "patch", "patch": int(_choice(rng, [p for p in PATCH_SIZES if p < W])),
                                  "pos": gm["stem"].get("pos", "none")}
                elif gm["stem"]["kind"] == "patch" and rng.random() < 0.5:
                    gm["stem"] = {"kind": "minute", "pos": gm["stem"].get("pos", "none")}
                else:
                    gm["stem"]["pos"] = "none" if gm["stem"].get("pos", "none") == "learned" else "learned"
            elif op == "width":
                idx = WIDTHS.index(min(WIDTHS, key=lambda w: abs(w - d)))
                step = int(_choice(rng, (-1, 1)))
                gm["d"] = WIDTHS[int(np.clip(idx + step, 0, len(WIDTHS) - 1))]
            elif op == "norm":
                gm["norm"] = "rms" if gm["norm"] == "ln" else "ln"
            elif op == "readout":
                gm["readout"] = str(_choice(rng, [r for r in READOUTS if r != gm["readout"]]))
            elif op == "head_act":
                gm["head_act"] = str(_choice(rng, [a for a in HEAD_ACTS if a != gm["head_act"]]))
            elif op == "dropout":
                key = str(_choice(rng, ("res", "attn", "head")))
                cur = float(gm["dropout"].get(key, 0.0))
                if rng.random() < 0.25:
                    gm["dropout"][key] = 0.0
                else:
                    gm["dropout"][key] = round(float(np.clip(cur + rng.normal(0.0, 0.07), 0.0, DROPOUT_MAX)), 3)
            elif op == "swap_mixer":
                bi = int(rng.integers(0, len(gm["blocks"])))
                mi = int(rng.integers(0, len(gm["blocks"][bi]["mixers"])))
                gm["blocks"][bi]["mixers"][mi] = sample_mixer(rng, d, T, allowed)
            elif op == "toggle_dual":
                bi = int(rng.integers(0, len(gm["blocks"])))
                blk = gm["blocks"][bi]
                if len(blk["mixers"]) == 1:
                    alt = tuple(m for m in allowed if m != blk["mixers"][0]["type"]) or allowed
                    blk["mixers"].append(sample_mixer(rng, d, T, alt))
                    blk["combine"] = str(_choice(rng, COMBINES))
                else:
                    if rng.random() < 0.5:
                        blk["mixers"] = [blk["mixers"][int(rng.integers(0, 2))]]
                        blk.pop("combine", None)
                    else:
                        blk["combine"] = str(_choice(rng, [c for c in COMBINES if c != blk.get("combine", "sum")]))
            elif op == "add_block" and len(gm["blocks"]) < 4:
                pos = int(rng.integers(0, len(gm["blocks"]) + 1))
                gm["blocks"].insert(pos, sample_block(rng, d, T, dual_p=0.25, allowed=allowed))
            elif op == "drop_block" and len(gm["blocks"]) > 1:
                gm["blocks"].pop(int(rng.integers(0, len(gm["blocks"]))))
            elif op == "ffn":
                bi = int(rng.integers(0, len(gm["blocks"])))
                gm["blocks"][bi]["ffn"] = sample_ffn(rng)
            elif op == "lr":
                factor = math.exp(float(rng.normal(0.0, 0.45)))
                tr["lr"] = _round_sig(float(np.clip(float(tr["lr"]) * factor, *LR_BOUNDS)), 4)
            elif op == "weight_decay":
                factor = math.exp(float(rng.normal(0.0, 0.70)))
                tr["weight_decay"] = _round_sig(float(np.clip(float(tr["weight_decay"]) * factor, *WD_BOUNDS)), 4)
            elif op == "batch":
                idx = BATCHES.index(min(BATCHES, key=lambda b: abs(b - int(tr["batch"]))))
                step = int(_choice(rng, (-1, 1)))
                tr["batch"] = BATCHES[int(np.clip(idx + step, 0, len(BATCHES) - 1))]
        cand["genome"] = repair_genome(gm)
        ok, _, _ = validate_candidate(cand, n_feat, max_params=max_params)
        if ok and candidate_id(cand) != candidate_id(parent):
            return cand
    return sample_candidate(rng, n_feat, max_params=max_params, allowed=allowed)


def crossover_candidates(a: dict, b: dict, rng: np.random.Generator, n_feat: int,
                         max_params: int = DEFAULT_MAX_PARAMS) -> dict:
    """Recombine two valid parents (stem/window/readout/training from either, blocks spliced & repaired)."""
    for _ in range(24):
        pa, pb = (a, b) if rng.random() < 0.5 else (b, a)
        gm = copy.deepcopy(pa["genome"])
        if rng.random() < 0.5:
            gm["readout"] = pb["genome"]["readout"]
        if rng.random() < 0.5:
            gm["norm"] = pb["genome"]["norm"]
        if rng.random() < 0.5:
            gm["dropout"] = copy.deepcopy(pb["genome"]["dropout"])
        # Splice block lists (1..4 blocks)
        ba, bb = pa["genome"]["blocks"], pb["genome"]["blocks"]
        cut_a = int(rng.integers(1, len(ba) + 1))
        cut_b = int(rng.integers(0, len(bb)))
        blocks = copy.deepcopy(ba[:cut_a]) + copy.deepcopy(bb[cut_b:])
        gm["blocks"] = blocks[:4] if blocks else copy.deepcopy(ba[:1])
        tr = {
            "lr": pa["training"]["lr"] if rng.random() < 0.5 else pb["training"]["lr"],
            "batch": pa["training"]["batch"] if rng.random() < 0.5 else pb["training"]["batch"],
            "weight_decay": pa["training"]["weight_decay"] if rng.random() < 0.5 else pb["training"]["weight_decay"],
        }
        cand = {"genome": repair_genome(gm), "training": tr}
        ok, _, _ = validate_candidate(cand, n_feat, max_params=max_params)
        if ok and candidate_id(cand) not in (candidate_id(a), candidate_id(b)):
            return cand
    return mutate_candidate(a, rng, n_feat, max_params=max_params)


def reference_baselines() -> list[dict]:
    """Canonical starter architectures: Stage-1 GRU proxy + one strong representative of each modern family/hybrid."""
    base_tr = {"lr": 3e-4, "batch": 512, "weight_decay": 1e-4}
    dp0 = {"res": 0.05, "attn": 0.05, "head": 0.1}
    specs = [
        ("ref_gru_w16", {
            "window": 16, "stem": {"kind": "minute", "pos": "none"}, "d": 128, "norm": "ln",
            "blocks": [{"mixers": [{"type": "gru"}], "ffn": {"kind": "none"}}],
            "readout": "last", "dropout": {"res": 0.0, "attn": 0.0, "head": 0.1}, "head_act": "GELU",
        }, base_tr),
        ("ref_rope_attn_w32", {
            "window": 32, "stem": {"kind": "minute", "pos": "none"}, "d": 128, "norm": "rms",
            "blocks": [
                {"mixers": [{"type": "attn", "heads": 4, "causal": True}], "ffn": {"kind": "swiglu", "mult": 2.0}},
                {"mixers": [{"type": "attn", "heads": 4, "causal": True}], "ffn": {"kind": "swiglu", "mult": 2.0}},
            ],
            "readout": "attn", "dropout": dp0, "head_act": "SiLU",
        }, base_tr),
        ("ref_mamba2_w32", {
            "window": 32, "stem": {"kind": "minute", "pos": "none"}, "d": 128, "norm": "rms",
            "blocks": [
                {"mixers": [{"type": "mamba2", "expand": 2, "headdim": 32, "d_state": 32, "conv": 4}],
                 "ffn": {"kind": "swiglu", "mult": 2.0}},
                {"mixers": [{"type": "mamba2", "expand": 2, "headdim": 32, "d_state": 32, "conv": 4}],
                 "ffn": {"kind": "swiglu", "mult": 2.0}},
            ],
            "readout": "last", "dropout": dp0, "head_act": "SiLU",
        }, base_tr),
        ("ref_hybrid_mamba2_attn_w32", {
            "window": 32, "stem": {"kind": "minute", "pos": "none"}, "d": 128, "norm": "rms",
            "blocks": [
                {"mixers": [{"type": "mamba2", "expand": 2, "headdim": 32, "d_state": 32, "conv": 4},
                            {"type": "attn", "heads": 4, "causal": True}],
                 "combine": "gate", "ffn": {"kind": "swiglu", "mult": 2.0}},
                {"mixers": [{"type": "mamba2", "expand": 2, "headdim": 32, "d_state": 32, "conv": 4},
                            {"type": "attn", "heads": 4, "causal": True}],
                 "combine": "gate", "ffn": {"kind": "swiglu", "mult": 2.0}},
            ],
            "readout": "attn", "dropout": dp0, "head_act": "SiLU",
        }, base_tr),
        ("ref_patchtst_w64", {
            "window": 64, "stem": {"kind": "patch", "patch": 4, "pos": "learned"}, "d": 128, "norm": "rms",
            "blocks": [
                {"mixers": [{"type": "attn", "heads": 4, "causal": False}], "ffn": {"kind": "swiglu", "mult": 2.0}},
                {"mixers": [{"type": "attn", "heads": 4, "causal": False}], "ffn": {"kind": "swiglu", "mult": 2.0}},
            ],
            "readout": "mean", "dropout": dp0, "head_act": "GELU",
        }, base_tr),
        ("ref_lru_conv_w32", {
            "window": 32, "stem": {"kind": "minute", "pos": "none"}, "d": 128, "norm": "rms",
            "blocks": [
                {"mixers": [{"type": "lru", "state": 64, "r_min": 0.5, "max_phase": round(math.pi, 6)},
                            {"type": "conv", "kernel": 3, "dilation": 1}],
                 "combine": "sum", "ffn": {"kind": "swiglu", "mult": 2.0}},
                {"mixers": [{"type": "lru", "state": 64, "r_min": 0.8, "max_phase": round(math.pi / 2, 6)},
                            {"type": "conv", "kernel": 3, "dilation": 2}],
                 "combine": "sum", "ffn": {"kind": "swiglu", "mult": 2.0}},
            ],
            "readout": "last", "dropout": dp0, "head_act": "SiLU",
        }, base_tr),
        ("ref_xlstm_w32", {
            "window": 32, "stem": {"kind": "minute", "pos": "none"}, "d": 128, "norm": "rms",
            "blocks": [
                {"mixers": [{"type": "mlstm", "heads": 4, "conv": 4}], "ffn": {"kind": "swiglu", "mult": 2.0}},
                {"mixers": [{"type": "slstm", "heads": 4}], "ffn": {"kind": "swiglu", "mult": 2.0}},
            ],
            "readout": "last", "dropout": dp0, "head_act": "SiLU",
        }, base_tr),
        ("ref_convnext_tsmixer_w32", {
            "window": 32, "stem": {"kind": "minute", "pos": "none"}, "d": 128, "norm": "rms",
            "blocks": [
                {"mixers": [{"type": "conv", "kernel": 5, "dilation": 1}, {"type": "tsmixer", "act": "GELU"}],
                 "combine": "sum", "ffn": {"kind": "swiglu", "mult": 2.0}},
                {"mixers": [{"type": "conv", "kernel": 5, "dilation": 2}, {"type": "tsmixer", "act": "GELU"}],
                 "combine": "sum", "ffn": {"kind": "swiglu", "mult": 2.0}},
            ],
            "readout": "mean", "dropout": dp0, "head_act": "GELU",
        }, base_tr),
    ]
    return [{"tag": tag, "genome": repair_genome(gm), "training": dict(tr)} for tag, gm, tr in specs]


def describe(genome: dict) -> str:
    """Short human-readable architecture tag (no cryptic codes)."""
    st = f"p{genome['stem']['patch']}" if genome["stem"]["kind"] == "patch" else "1m"
    bdesc = []
    for blk in genome["blocks"]:
        ms = "+".join(m["type"] for m in blk["mixers"])
        if len(blk["mixers"]) == 2:
            ms = f"({ms}:{blk.get('combine', 'sum')})"
        bdesc.append(ms)
    return f"W{genome['window']}/{st} d{genome['d']} [{', '.join(bdesc)}] -> {genome['readout']}"
