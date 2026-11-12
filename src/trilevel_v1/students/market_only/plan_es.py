"""Fold plan and cost estimate of the expanding comparison (student_expanding_v1): reports/student_expanding_plan_<date>.md
and <run root>/plan/plan_<rule>.json. Nothing is trained; the dates are computed from the configured rule.

Cost model (per config c and fold i, measured throughput of THAT family / window / size, device_fused step):
    T_epoch(c, i)  = ms_per_step(c) * ceil(n_train(i) / 256) * k_epoch          (k_epoch = measured full pass /
                                                                                step-benchmark estimate, rep. model)
    T_val(c, i)    = predict_s(c) * (n_valid(i) + 8192) / 43 200 + J_s           (full block + diagnostic subsample)
    T_ckpt(c)      = 2 * checkpoint_s(c)                                         (last.pt + best.pt when improved)
    T_fit(c, i, E) = E * (T_epoch + T_val + T_ckpt) + T_trainJ(c, i) + T_cold(c)
    T_total        = T_refs + sum_i T_prep(i) + sum_{c, i} T_fit(c, i, E)
E = max_epochs (upper bound) or an early-stop scenario (patience + a few epochs: a scenario, not a measurement)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from hlhist.io import atomic_write_json

from .. import common as C
from .. import v2common as V

REF_TRAIN_S = 115.0       # measured: f4_h120 mtm_v2 references to 2026-06-01 (K 1742) 114.8 s, calibration 107.0 s
REF_VALID_S = 3.0         # measured: 61-day validation reference (K 244) 2.8 s
PREP_S = 3.0              # measured stages: labels 0.3 s + preprocessing 1.4 s + host->device 0.02 s (+ margin)


def latest_profile(cfg: dict) -> dict:
    root = C.ROOT / cfg["run"]["root"] / "profile"
    cands = sorted(p for p in root.glob("*/profile.json") if "epoch" in json.loads(p.read_text()))
    if not cands:
        raise RuntimeError("no complete profile: run --profile first")
    p = json.loads(cands[-1].read_text())
    p["_path"] = str(cands[-1].relative_to(C.ROOT)).replace("\\", "/")
    return p


def fold_rows(cfg: dict, rule: dict) -> list[dict]:
    from . import folds as FO
    P = cfg["periods"]
    warm = int(P["warmup_minutes"])
    h0 = C.iso_to_ns(P["history_start"])
    fs = FO.expanding_folds(C.iso_to_ns(P["development_start"]), C.iso_to_ns(P["holdout_start"]),
                            rule["initial_train"], rule["validation"], rule["step"], rule["remainder"],
                            bool(rule.get("allow_overlap", False)))
    out = []
    for f in fs:
        te = (f["train"][1] - h0) // 60_000_000_000
        n_tr = te - 1 - warm                       # decision rows [warm, L_tr - 1], L_tr = te - 1
        n_va = f["valid_minutes"] - 1              # decision rows [0, L_v - 1] of the block
        out.append(dict(f, train_rows=int(n_tr), valid_rows=int(n_va),
                        label_minutes_utc=[C.ns_iso(h0 + (warm + 1) * 60_000_000_000),
                                           C.ns_iso(h0 + (te - 1) * 60_000_000_000)],
                        input_history_from_utc={f"W{W}": C.ns_iso(h0 + (warm - W + 1) * 60_000_000_000)
                                                for W in (1, 16, 32, 64)},
                        valid_input_history_from_utc=C.ns_iso(f["valid"][0] - 63 * 60_000_000_000),
                        train_reference_days=round((f["train"][1] - h0) / 86_400e9, 3)))
    return out


def cost(cfg: dict, prof: dict, folds: list[dict], sizes: list[str], E: int, ids: list[str] | None = None) -> dict:
    B = int(cfg["training"]["batch"])
    sp = [s for s in prof["specs"] if s["size"] in sizes and (ids is None or s["id"] in ids)]
    if ids is not None and sorted(s["id"] for s in sp) != sorted(ids):
        raise RuntimeError(f"profile lacks specs {sorted(set(ids) - {s['id'] for s in sp})}")
    ep = {e["mode"]: e for e in prof["epoch"]}["device_fused"]
    rep_id = ep["spec"]
    st_rep = prof["steps"][rep_id]["device_fused"]["ms_per_step_median"] / 1e3
    k_epoch = ep["train_s"] / (st_rep * math.ceil(ep["rows"] / B))
    per_cfg, tot_fit = {}, 0.0
    for s in sp:
        ms = prof["steps"][s["id"]]["device_fused"]["ms_per_step_median"] / 1e3
        cold = max(0.0, prof["steps"][s["id"]]["device_fused"]["ms_per_step_cold_first"] / 1e3 - ms) * 20
        v = prof["validation"][s["id"]]
        ck = prof["checkpoint"][s["id"]]["seconds_median"]
        t = 0.0
        for f in folds:
            te = ms * math.ceil(f["train_rows"] / B) * k_epoch
            tv = v["predict_s_median"] * (f["valid_rows"] + 8192) / v["rows"] + v["J_s"]
            tj = v["predict_s_median"] * f["train_rows"] / v["rows"] + v["J_s"] * f["train_rows"] / v["rows"]
            t += E * (te + tv + 2 * ck) + tj + cold
        per_cfg[s["id"]] = t
        tot_fit += t
    n_f = len(folds)
    refs = n_f * (REF_TRAIN_S + REF_VALID_S)
    return {"E": E, "sizes": sizes, "n_configs": len(sp), "n_folds": n_f, "n_fits": len(sp) * n_f,
            "k_epoch": k_epoch, "refs_s": refs, "prep_s": n_f * PREP_S, "fits_s": tot_fit,
            "total_s": refs + n_f * PREP_S + tot_fit, "per_config_s": per_cfg}


def _n(x: int) -> str:
    return f"{int(x):,}".replace(",", " ")


def _h(s: float) -> str:
    return f"{s / 3600:.1f} h"


def build(cfg: dict) -> str:
    prof = latest_profile(cfg)
    R = cfg["folds"]
    variants = {"recommended": {k: R[k] for k in ("initial_train", "validation", "step", "remainder")},
                "light": dict(R["light_alternative"])}
    es = cfg["early_stopping"]
    E_up = int(es["max_epochs"])
    E_es = min(E_up, int(es["patience"]) + 3)
    out = {"t": V.now(), "profile": prof["_path"], "early_stopping": es, "variants": {}}
    for nm, rule in variants.items():
        fr = fold_rows(cfg, rule)
        out["variants"][nm] = {"rule": rule, "folds": fr, "costs": {
            f"{sz}_{lab}": cost(cfg, prof, fr, list(szs), E)
            for sz, szs in (("S+L", ("S", "L")), ("S", ("S",)), ("L", ("L",)))
            for lab, E in (("early", E_es), ("cap", E_up))}}
    pd = C.ROOT / cfg["run"]["root"] / "plan"
    pd.mkdir(parents=True, exist_ok=True)
    atomic_write_json(out, pd / "plan.json")
    return render(cfg, prof, out)


def render(cfg: dict, prof: dict, plan: dict) -> str:
    L = []
    for nm, v in plan["variants"].items():
        r = v["rule"]
        L.append(f"### Wariant `{nm}`: initial {r['initial_train']}, validation {r['validation']}, step {r['step']}, "
                 f"{r['remainder']} → {len(v['folds'])} foldów")
        L.append("")
        L.append("| fold | trening (UTC) | walidacja (UTC) | minuty treningu | wiersze uczące | wiersze walidacji | "
                 "etykiety t+1 (UTC) |")
        L.append("|---:|---|---|---:|---:|---:|---|")
        for f in v["folds"]:
            L.append(f"| {f['fold']} | {f['train_utc'][0]} → {f['train_utc'][1]} | {f['valid_utc'][0]} → "
                     f"{f['valid_utc'][1]} | {_n(f['train_minutes'])} | {_n(f['train_rows'])} | {_n(f['valid_rows'])} | "
                     f"{f['label_minutes_utc'][0]} … {f['label_minutes_utc'][1]} |")
        L.append("")
        L.append("| rozmiary | fity | E = early (scenariusz) | E = pułap |")
        L.append("|---|---:|---:|---:|")
        for sz in ("S+L", "S", "L"):
            a, b = v["costs"][f"{sz}_early"], v["costs"][f"{sz}_cap"]
            L.append(f"| {sz} | {a['n_fits']} | {_h(a['total_s'])} (E={a['E']}) | {_h(b['total_s'])} (E={b['E']}) |")
        L.append("")
    return "\n".join(L).replace(",", " ")
