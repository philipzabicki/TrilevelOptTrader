"""Checks of the continuous action space before the training of rl_t136_ppo_cont_v1 (checks.json).

1. grid: on a real July fragment, random actions of the old grid sent through the discrete path and, in continuous
   form, through the continuous path: every step record, observation and traced engine event must be equal.
2. between_grid: random continuous actions (sizes, leverages, distances between the grid points) on the same
   fragment: leverage applied as chosen, every SL / TP set price = the tick rounding of the mark at arrival in the
   right direction for the position held after the fill; reject reasons counted; fixed cases: 0.37 at 17x with SL
   42.5 / TP 333.3 bps, a too small order (1 % at 1x of 100 USDC), SL / TP bounds for long and short.
3. log_prob: frozen weights, one rollout: log_prob of the stored action recomputed with the same masks (same batch
   shape: bitwise; update micro-batch shape: max |delta|); inactive values changed -> bitwise equal, active -> differ.
4. discrete: stored first-pilot evaluations reproduced by the new engine in the discrete mode; discrete training path
   reproduces the arch-study s00 checkpoint 12 bitwise.
5. smoke: one continuous PPO iteration per variant (A / B), identical initial weights, table and t136 untouched.
"""
from __future__ import annotations

import json
import math

import numpy as np

from . import cont_action as CA
from . import hpo_data as HD
from . import hpo_run as R
from . import hpo_v2 as V2
from . import t136_ppo as T
from . import t136_ppo_cont as C

TRACE_ENVS = [0, 1, 2, 3]
EV_TPSL_SET, EV_REJECT, EV_FILL = 9, 1, 3


def _seg():
    return HD.segments(C.cfg(), "jul")[0]


def _envs(n_steps: int):
    from . import hpo_eval as EV
    seg = _seg()
    ed = EV.segment_env_cfg(V2.cfg(), seg, "central")
    ec = EV.segment_env_cfg(C.cfg(), seg, "central")
    for e in (ed, ec):
        e["episode_len_ms"] = float(n_steps * 60_000 + 60_000)
    return seg, ed, ec


def _same(a, b) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return False
    if a.dtype.kind == "f":
        return bool(np.array_equal(a, b, equal_nan=True))
    return bool(np.array_equal(a, b))


def grid(B: int = 64, steps: int = 720, seed: int = 37) -> dict:
    import hlsim
    from . import env as E
    seg, ed, ec = _envs(steps)
    market, _ = E.make_market(seg["name"])
    t0 = int(HD.utc(seg["start"]).timestamp()) * HD.NS + 600 * HD.NS
    starts = [t0 + i * 37 * 60 * HD.NS for i in range(B)]
    d = hlsim.HlEnv(market, ed, B, 8, TRACE_ENVS)
    c = hlsim.HlEnv(market, ec, B, 8, TRACE_ENVS)
    od, oc = d.reset_at(starts), c.reset_at(starts)
    fr, lv, slb, tpb = ed["size_fracs"], ed["leverages"], ed["sl_bps"], ed["tp_bps"]
    sp = CA.spec(ec)
    rng = np.random.default_rng(seed)
    A = 2 + 2 * len(fr)
    diff_keys, n_cmp = set(), 0
    tot = {"fills": 0, "sl_sets": 0, "tp_sets": 0, "sl_triggers": 0, "tp_triggers": 0, "fees_usd": 0.0, "rejects": 0,
           "steps": 0}
    obs_equal = _same(od["obs"], oc["obs"])
    for k in range(steps):
        idx = np.where(rng.random(B) < 0.6, 0, rng.integers(0, A, B))
        li, sl, tp = rng.integers(0, len(lv), B), rng.integers(0, 2 + len(slb), B), rng.integers(0, 2 + len(tpb), B)
        act = np.stack([idx, li, sl, tp], 1).astype(np.int64)
        # the same actions in continuous form: u chosen so that the engine values equal the grid values exactly
        kind = np.where(idx < 2, idx, np.where(idx < 2 + len(fr), CA.BUY, CA.SELL))
        frac = np.array([fr[(i - 2) % len(fr)] if i >= 2 else 0.5 for i in idx])
        slk, tpk = np.minimum(sl, 2), np.minimum(tp, 2)
        slv = np.array([slb[s - 2] if s >= 2 else 7.0 for s in sl])
        tpv = np.array([tpb[s - 2] if s >= 2 else 7.0 for s in tp])
        out_d = d.step(np.ascontiguousarray(act))
        out_c = c.step_cont(kind.astype(np.int64), frac, np.array([lv[i] for i in li], np.int64), slk.astype(np.int64),
                            slv, tpk.astype(np.int64), tpv)
        for key in out_d:
            if key in ("mask", "lev_mask", "sl_mask", "tp_mask"):
                continue
            n_cmp += 1
            if not _same(out_d[key], out_c[key]):
                diff_keys.add(key)
        tot["fills"] += int(np.sum(out_d["n_fills"]))
        tot["sl_sets"] += int(np.sum(out_d["sl_set"]))
        tot["tp_sets"] += int(np.sum(out_d["tp_set"]))
        tot["sl_triggers"] += int(np.sum(out_d["sl_n"]))
        tot["tp_triggers"] += int(np.sum(out_d["tp_n"]))
        tot["fees_usd"] += float(np.sum(out_d["fees"]))
        tot["rejects"] += int(np.sum(out_d["n_rejects"]))
        tot["steps"] += B
        done = np.asarray(out_d["terminated"]) | np.asarray(out_d["truncated"])
        if done.all():
            break
    pnl_d = float(np.sum(np.asarray(out_d["equity_after"]) - 100.0))
    pnl_c = float(np.sum(np.asarray(out_c["equity_after"]) - 100.0))
    ev_equal = {}
    for i in TRACE_ENVS:
        td, tc = d.trace(i), c.trace(i)
        ev_equal[i] = all(_same(td[k], tc[k]) for k in td if k.startswith(("e_", "b_")))
    return {"segment": seg["name"], "envs": B, "steps": k + 1, "fields_compared": n_cmp,
            "differing_step_fields": sorted(diff_keys), "observations_equal": obs_equal and _same(od["obs"], oc["obs"]),
            "traced_events_and_books_equal": ev_equal, "totals": tot, "pnl_sum_usd": [pnl_d, pnl_c],
            "passed": not diff_keys and all(ev_equal.values()) and pnl_d == pnl_c}


def _round_against(raw: float, side: int) -> int:
    r = int(round(raw))
    st = 10 if max(r, 1) >= 100_000 else 1
    return ((r + st - 1) // st) * st if side > 0 else (r // st) * st


def _tpsl_set_checks(tr: dict, acts: list, sp: dict) -> dict:
    """Every TPSL_SET event of a traced env: price = tick rounding (away from the mark) of the mark at the action
    frame, in the direction implied by the side of the position held after the order element."""
    e_t, e_k, e_px, e_side, e_code = (np.asarray(tr[k]) for k in ("e_t", "e_kind", "e_px", "e_side", "e_code"))
    b_t, b_kind, b_mark = np.asarray(tr["b_t"]), np.asarray(tr["b_kind"]), np.asarray(tr["b_mark"])
    act_rows = np.flatnonzero(b_kind == 3)
    d_t = np.asarray(tr["d_t"])
    n, bad = 0, []
    for j in np.flatnonzero(e_k == EV_TPSL_SET):
        t = e_t[j]
        r = act_rows[np.searchsorted(b_t[act_rows], t)]          # the ACTION frame right after this element
        mark = float(b_mark[r])
        step = int(np.searchsorted(d_t, t, side="right") - 1)
        v = acts[step]
        kind = int(e_code[j])                     # 0 = SL, 1 = TP
        d = float(v["sl_bps"] if kind == 0 else v["tp_bps"])
        s = int(e_side[j])
        dirn = -1 if (kind == 0) == (s > 0) else 1
        want = _round_against(mark * (1.0 + dirn * d * 1e-4) * 10.0, dirn)
        side_ok = (want / 10.0 < mark) if dirn < 0 else (want / 10.0 > mark)
        n += 1
        if int(e_px[j]) != want or not side_ok:
            bad.append({"t": int(t), "kind": kind, "side": s, "bps": d, "mark": mark, "px": int(e_px[j]), "want": want})
    return {"sets_checked": n, "mismatches": bad[:10], "n_mismatch": len(bad)}


def between_grid(B: int = 64, steps: int = 720, seed: int = 38) -> dict:
    import hlsim
    from . import env as E
    seg, ed, ec = _envs(steps)
    market, _ = E.make_market(seg["name"])
    sp = CA.spec(ec)
    t0 = int(HD.utc(seg["start"]).timestamp()) * HD.NS + 600 * HD.NS
    starts = [t0 + i * 37 * 60 * HD.NS for i in range(B)]
    c = hlsim.HlEnv(market, ec, B, 8, TRACE_ENVS)
    out = c.reset_at(starts)
    rng = np.random.default_rng(seed)
    grid_fr = set(ed["size_fracs"])
    lev_prev = np.ones(B, np.int64)
    rej = {"order": {}, "lev": {}, "sl": {}, "tp": {}}
    acts_tr = {i: [] for i in TRACE_ENVS}
    lev_ok, lev_n, off_grid_trades = True, 0, 0
    for k in range(steps):
        a = np.zeros((B, 7), np.float32)
        a[:, 0] = np.where(rng.random(B) < 0.7, 0, rng.integers(1, 4, B))
        a[:, 1] = rng.integers(0, 40, B)
        a[:, 2] = rng.integers(0, 3, B)
        a[:, 3] = rng.integers(0, 3, B)
        a[:, 4:] = rng.random((B, 3)).astype(np.float32).clip(CA.EPS, 1 - CA.EPS)
        mask_close = np.asarray(out["mask"])[:, 1]
        a[(a[:, 0] == 1) & ~mask_close, 0] = 0
        v = CA.values(a, sp)
        out = CA.step(c, a, sp)
        for i in TRACE_ENVS:
            acts_tr[i].append({kk: vv[i] for kk, vv in v.items()})
        st, lr = np.asarray(out["act_status"]), np.asarray(out["last_reject"])
        for name, arr in (("lev", out["lev_reject"]), ("sl", out["sl_reject"]), ("tp", out["tp_reject"])):
            for x in np.asarray(arr)[np.asarray(arr) != 0]:
                rej[name][str(int(x))] = rej[name].get(str(int(x)), 0) + 1
        for x in lr[st == 4]:
            rej["order"][str(int(x))] = rej["order"].get(str(int(x)), 0) + 1
        la = np.asarray(out["lev_after"])
        chg = (v["lev"] != lev_prev) & (np.asarray(out["lev_reject"]) == 0) & ~np.asarray(out["terminated"])
        lev_ok &= bool(np.all(la[chg] == v["lev"][chg]))
        lev_n += int(chg.sum())
        lev_prev = np.where(np.asarray(out["terminated"]), lev_prev, la)
        tr_ = (v["kind"] >= 2) & (st != 0)
        off_grid_trades += int(sum(1 for f in v["frac"][tr_] if f not in grid_fr))
        if (np.asarray(out["terminated"]) | np.asarray(out["truncated"])).all():
            break
    sets = [_tpsl_set_checks(c.trace(i), acts_tr[i], sp) for i in TRACE_ENVS]
    res = {"envs": B, "steps": k + 1, "leverage_changes_checked": lev_n, "leverage_applied_as_chosen": lev_ok,
           "trades_with_size_off_the_grid": off_grid_trades, "reject_counts": rej,
           "tpsl_set_price_checks": {"sets": sum(s["sets_checked"] for s in sets),
                                     "mismatches": sum(s["n_mismatch"] for s in sets),
                                     "examples": [m for s in sets for m in s["mismatches"]][:5]}}
    res["fixed_cases"] = fixed_cases(market, ec, sp, t0)
    res["passed"] = (lev_ok and res["tpsl_set_price_checks"]["mismatches"] == 0
                     and res["tpsl_set_price_checks"]["sets"] > 50 and all(x["passed"] for x in res["fixed_cases"].values()))
    return res


def fixed_cases(market, ec: dict, sp: dict, t0: int) -> dict:
    import hlsim
    out = {}

    def one(kind, frac, lev, slk, slb, tpk, tpb, eq=100.0, pre=None):
        e = dict(ec)
        e["equity0_usd"] = eq
        c = hlsim.HlEnv(market, e, 1, 1, [0])
        c.reset_at([t0])
        if pre is not None:
            c.step_cont(*[np.array([x], dt) for x, dt in zip(pre, (np.int64, np.float64, np.int64, np.int64,
                                                                     np.float64, np.int64, np.float64))])
        r = c.step_cont(np.array([kind], np.int64), np.array([frac]), np.array([lev], np.int64),
                        np.array([slk], np.int64), np.array([slb]), np.array([tpk], np.int64), np.array([tpb]))
        tr = c.trace(0)
        act = np.flatnonzero(np.asarray(tr["b_kind"]) == 3)
        mark = float(np.asarray(tr["b_mark"])[act[-1]])
        return {k: (np.asarray(v)[0].item() if np.ndim(v) else v) for k, v in r.items()
                if k in ("act_status", "last_reject", "lev_after", "pos_after", "pos_act_after", "sl_reject", "tp_reject",
                         "sl_set", "tp_set", "sl_px_set", "tp_px_set", "act_req_lots", "act_fill_lots")} | {"mark_at_arrival": mark}

    S = CA.SET
    r = one(CA.BUY, 0.37, 17, S, 42.5, S, 333.3, eq=100.0)
    r["passed"] = (r["lev_after"] == 17 and r["pos_act_after"] > 0 and r["sl_set"] and r["tp_set"]
                   and r["sl_px_set"] * 10 == _round_against(r["mark_at_arrival"] * (1 - 42.5e-4) * 10, -1)
                   and r["tp_px_set"] * 10 == _round_against(r["mark_at_arrival"] * (1 + 333.3e-4) * 10, 1))
    out["buy_0.37_at_17x_sl42.5_tp333.3"] = r
    r = one(CA.BUY, 0.01, 1, 0, 0.0, 0, 0.0, eq=100.0)       # 1 % at 1x of 100 USDC: ~1 USD < 10 USD minimum
    r["passed"] = r["act_status"] == 4 and r["last_reject"] == 3 and r["pos_after"] == 0 and r["act_req_lots"] > 0
    out["too_small_1pct_1x_100usdc_min_notional"] = r
    r = one(CA.SELL, 0.01, 1, 0, 0.0, 0, 0.0, eq=2.0)        # less than one lot after flooring: SIZE_ZERO
    r["passed"] = r["act_status"] == 4 and r["last_reject"] == 2 and r["pos_after"] == 0 and r["act_req_lots"] == 0
    out["too_small_1pct_1x_2usdc_size_zero"] = r
    cases = [("long_sl_9999.99bps", CA.BUY, 9999.99, 50.0, lambda r: r["sl_set"] and 0 < r["sl_px_set"] < r["mark_at_arrival"]),
             ("long_sl_10000bps_refused", CA.BUY, 10000.0, 50.0, lambda r: (not r["sl_set"]) and r["sl_reject"] == 12),
             ("long_tp_100000bps", CA.BUY, 50.0, 100000.0, lambda r: r["tp_set"] and r["tp_px_set"] >= 11 * r["mark_at_arrival"] - 10),
             ("long_1bp_both", CA.BUY, 1.0, 1.0, lambda r: r["sl_set"] and r["tp_set"] and r["sl_px_set"] < r["mark_at_arrival"] < r["tp_px_set"]),
             ("short_sl_10000bps", CA.SELL, 10000.0, 50.0, lambda r: r["sl_set"] and r["sl_px_set"] >= 2 * r["mark_at_arrival"]),
             ("short_tp_9999.99bps", CA.SELL, 50.0, 9999.99, lambda r: r["tp_set"] and 0 < r["tp_px_set"] < r["mark_at_arrival"]),
             ("short_tp_10000bps_refused", CA.SELL, 50.0, 10000.0, lambda r: (not r["tp_set"]) and r["tp_reject"] == 12),
             ("short_1bp_both", CA.SELL, 1.0, 1.0, lambda r: r["sl_set"] and r["tp_set"] and r["tp_px_set"] < r["mark_at_arrival"] < r["sl_px_set"])]
    for name, kind, slb, tpb, ok in cases:
        r = one(kind, 0.5, 5, S, slb, S, tpb, eq=1000.0)
        r["passed"] = bool(ok(r))
        out[name] = r
    # reversal in the same action: long held, SELL 100 % -> short; SL / TP placed for the short
    r = one(CA.SELL, 1.0, 5, S, 50.0, S, 50.0, eq=1000.0, pre=(CA.BUY, 0.3, 5, 0, 0.0, 0, 0.0))
    r["passed"] = r["pos_act_after"] < 0 and r["sl_px_set"] > r["mark_at_arrival"] > r["tp_px_set"] > 0
    out["reversal_long_to_short_then_set"] = r
    return out


def logprob(seed: int = 37) -> dict:
    import torch
    from tensordict import TensorDict
    from . import env as E
    from . import hpo_train as HT
    import hlsim
    C.activate()
    T._CUR.update(variant="B", seed=seed)
    afs, X = T._block_table(C.cfg(), C.TRAIN_BLOCK)
    d = C.OUT / "smoke" / "logprob"
    d.mkdir(parents=True, exist_ok=True)
    tr = HT.Trainer(C.cfg(), T.params("B"), C.TRAIN_BLOCK, seed, d, afs, X, threads=R.threads(), micro=4096,
                    device=R.device(), log=lambda *_: None, precision=C._plan()["precision"]["mode"])
    frag = tr.frags[0]
    market, _ = E.make_market(frag)
    core = hlsim.HlEnv(market, tr.env_cfg, tr.B, tr.threads)
    base = HT.env_base_seed(seed, 0)
    out = core.reset_masked([E.splitmix(base, i, 0) for i in range(tr.B)], [True] * tr.B)
    st = {"base": base, "ep": np.ones(tr.B, np.int64), "td": tr.obs.td(out),
          "acc": {"equity_delta_usd": 0.0, "fees_usd": 0.0, "liquidations": 0, "episodes_done": 0}}
    w0 = T.sha_state(tr.actor.state_dict())
    batch = tr._rollout(core, st)                                   # [B, H], frozen weights (no update)
    lp_key = tr.lp_key
    keys = ["feat_idx", "account", "action_mask", "lev_mask", "sl_mask", "tp_mask"]

    def dist_of(td):
        with torch.no_grad(), tr._ac():
            return tr.actor.get_dist(td.select(*keys).clone(False))

    same, mx_same = True, 0.0
    for h in range(batch.shape[1]):
        td = batch[:, h]
        lp = dist_of(td).log_prob(td["action"])
        same &= bool(torch.equal(lp, td[lp_key]))
        mx_same = max(mx_same, float((lp - td[lp_key]).abs().max()))
    flat = batch.reshape(-1)
    mx_upd = 0.0
    for s in range(0, flat.shape[0], tr.micro):
        td = flat[s:s + tr.micro]
        lp = dist_of(td).log_prob(td["action"])
        mx_upd = max(mx_upd, float((lp - td[lp_key]).abs().max()))
    # loss path (ClipPPOLoss) on one minibatch: importance weight of the stored action = 1 up to the shape difference
    with torch.no_grad():
        tr.adv(batch, time_dim=1)
    m = batch.reshape(-1)[:4096].select(*keys, "action", lp_key, "advantage", "value_target", "state_value")
    with torch.no_grad(), tr._ac():
        ld = tr.loss(m)
    loss_info = {k: float(v) for k, v in ld.items() if v.numel() == 1 and k in ("clip_fraction", "kl_approx", "ESS",
                                                                               "entropy")}
    # inactive values: change them -> log_prob bitwise unchanged; active -> changed
    a = flat["action"].clone()
    act = CA.HybridActionDist.active(a)
    g = torch.Generator(device=a.device).manual_seed(5)
    a2 = a.clone()
    for j in range(3):
        noise = torch.rand(a.shape[0], generator=g, device=a.device).clamp(CA.EPS, 1 - CA.EPS)
        a2[:, 4 + j] = torch.where(act[j], a[:, 4 + j], noise)
    a3 = a.clone()
    for j in range(3):
        far = torch.where(a[:, 4 + j] > 0.1, torch.full_like(a[:, 4 + j], 0.02), torch.full_like(a[:, 4 + j], 0.9))
        a3[:, 4 + j] = torch.where(act[j], far, a[:, 4 + j])
    lp1, lp2, lp3 = [], [], []
    for s in range(0, flat.shape[0], tr.micro):
        dd = dist_of(flat[s:s + tr.micro])
        lp1.append(dd.log_prob(a[s:s + tr.micro]))
        lp2.append(dd.log_prob(a2[s:s + tr.micro]))
        lp3.append(dd.log_prob(a3[s:s + tr.micro]))
    lp1, lp2, lp3 = torch.cat(lp1), torch.cat(lp2), torch.cat(lp3)
    any_act = act[0] | act[1] | act[2]
    res = {"decisions": int(flat.shape[0]), "precision": tr.precision,
           "inactive_values_changed": int((a2 != a).any(-1).sum()),
           "rollout_vs_recomputed_same_shape_bitwise": same, "same_shape_max_abs": mx_same,
           "update_micro_batch_shape_max_abs": mx_upd, "loss_minibatch": loss_info,
           "inactive_change_bitwise_equal": bool(torch.equal(lp1, lp2)),
           "active_change_changes": bool((lp3 != lp1)[any_act].all()),
           "active_rows": int(any_act.sum()), "log_prob_finite": bool(torch.isfinite(lp1).all()),
           "share_buy_sell": float(act[0].float().mean()), "share_sl_set": float(act[1].float().mean()),
           "share_tp_set": float(act[2].float().mean()),
           "weights_unchanged": w0 == T.sha_state(tr.actor.state_dict())}
    res["passed"] = (same and res["inactive_change_bitwise_equal"] and res["active_change_changes"]
                     and res["log_prob_finite"] and res["weights_unchanged"])
    del tr, core
    torch.cuda.empty_cache()
    return res


def discrete_reproduction() -> dict:
    """First-pilot evaluations replayed by the new engine and code in the discrete mode."""
    from . import hpo_eval as EV
    T.activate()
    T.cfg = V2.cfg
    T.load_vectors = C.load_vectors_v1
    R.STUDY = C.OUT
    out = {}
    for v, s, block, it in (("B", 37, "jul", 98), ("A", 38, "jul", 98), ("B", 39, "feb", 49)):
        T._CUR.update(variant=v, seed=s)
        d = C.V1_OUT / "runs" / v / f"jul_s{s}"
        old = T._j(d / "run.json")
        key = str(it) if block == "jul" else f"{block}:{it}"
        name = f"eval_{it:04d}_central.npz" if block == "jul" else f"eval_{block}_{it:04d}_central.npz"
        with np.load(d / name) as z:
            curves_old = {k: z[k] for k in z.files}
        fs, X = R.block_table(V2.cfg(), block)
        from . import hpo_models as HM
        from .hpo_train import load_eval_actor
        actor, _ = load_eval_actor(d / f"ckpt_{it:04d}.pt", HM.FeatureWindow(X), R.device())
        r = EV.evaluate_block(V2.cfg(), block, [actor], fs, "central", threads=R.threads(), device=R.device())[0]
        curves_equal = all(np.array_equal(curves_old[sg["segment"]], sg["equity_curve"]) for sg in r["segments"])
        new = r
        o = old["evals"][key]
        out[f"{v}/s{s}/{key}"] = {"score": [o["score"], new["score"]], "pnl_usd": [o["pnl_usd"], new["pnl_usd"]],
                                  "fees_usd": [sum(x["fees_usd"] for x in o["segments"]),
                                               sum(x["fees_usd"] for x in new["segments"])],
                                  "equal": o["score"] == new["score"] and o["pnl_usd"] == new["pnl_usd"]
                                  and [x["fees_usd"] for x in o["segments"]] == [x["fees_usd"] for x in new["segments"]],
                                  "equity_curves_bitwise_equal": curves_equal}
    T.OUT = C.OUT
    out["pipeline_s00_ckpt12"] = T.pipeline_check(log=lambda *_: None)
    pc = out["pipeline_s00_ckpt12"]
    out["passed"] = all(x["equal"] and x["equity_curves_bitwise_equal"] for k, x in out.items() if "/" in k) and \
        pc["actor_bitwise_equal"] and pc["critic_bitwise_equal"]
    return out


def smoke() -> dict:
    C.activate()
    r = T.smoke(log=lambda *_: None)
    r["passed"] = (r["same_initial_weights_A_B"]["actor"] and r["same_initial_weights_A_B"]["critic"]
                   and r["t136_weights_unchanged"]["equal"] and r["A"]["extra_all_zero"]
                   and r["B"]["extra_columns_match_table"] and r["A"]["table_unchanged"] and r["B"]["table_unchanged"]
                   and r["A"]["actor_changed_by_update"] and r["B"]["actor_changed_by_update"])
    return r


def check(only: str | None = None) -> dict:
    import subprocess
    p = C.OUT / "checks.json"
    out = T._jo(p) or {}
    steps = {"grid": grid, "between_grid": between_grid, "logprob": logprob, "discrete": discrete_reproduction,
             "smoke": smoke}
    for k, f in steps.items():
        if only and k not in only.split(","):
            continue
        out[k] = f()
        out[k]["t"] = T.now()
        print(json.dumps({k: out[k].get("passed")}), flush=True)
        T._jw(out, p)
    rt = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    out["git_head"] = rt
    out["all_passed"] = all(isinstance(out.get(k), dict) and out[k].get("passed") for k in steps)
    T._jw(out, p)
    return out
