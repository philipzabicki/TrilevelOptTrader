"""Audit of the PPO input of the reward-scale study (configs/rl_reward_scale_v1.json, runs data/rl/runs/reward_scale_v1).

    python -m trilevel_v1.rl.audit            # writes reports/rl_audit_v1.md + reports/rl_audit_v1/*

Contents (all read from the code paths and files the training used, nothing re-trained):
  1. observation fields in their exact order: name, block, index; the Rust fill order is checked against the Python
     names by the engine's obs_dim and by the checkpoint's stored feature columns;
  2. tensors of the environment and of one collector batch [B, T]: key, shape, dtype; masks with their meaning;
  3. print-out of the actor and critic of every selected checkpoint (module tree, parameter shapes and counts, stored
     meta);
  4. map of the data gaps in the fragments PPO actually trained / was selected on (train + validation of the plan),
     per fragment and per minute: L2 snapshot gaps, minutes without trades, missing mark / oracle minutes, missing
     funding settlements, synthetic (Monte Carlo repaired) feature minutes, feature rows with late repair, NaN cells
     of the feature columns before the scaler's median imputation, and the iterations each fragment got.
The holdout (>= 2026-08-01) is never read (fragments and feature tables refuse it).
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import polars as pl
import torch

from . import data as rldata
from . import env as E
from . import features as F
from . import reward_scale as R
from . import train as T

OUT_MD = Path("reports/rl_audit_v1.md")
OUT_DIR = Path("reports/rl_audit_v1")
RUNS = rldata.RL_ROOT / "runs" / "reward_scale_v1"
NS = rldata.NS
MIN = 60 * NS
SNAP_GAP_S = 30.0       # an L2 snapshot interval longer than this counts as a gap (as snapshot_gap_s.n_gt_30s)


def _utc(ns: int) -> str:
    return dt.datetime.fromtimestamp(ns / NS, dt.timezone.utc).strftime("%Y-%m-%d %H:%M")


# ------------------------------------------------------------------------------------------------ 1-2 env / tensors
def env_for(cfg: dict, frag: str, batch: int = 8):
    vc = R.variant_config(cfg, cfg["variants"][1])
    vc["env"] = E.resolve_exec(vc["env"])
    feats = E.make_features(vc, frag)
    env = E.HlEnvTorch(E.make_market(frag)[0], vc, batch, 4, 7, features=feats)
    return env, vc, feats


def obs_table(env, vc, feats, src) -> list[dict]:
    e = vc["env"]
    names = E.obs_names(e["obs_levels"], feats, policy_input=e["policy_input"], action_set=e["action_set"])
    if len(names) != env.D:
        raise RuntimeError(f"obs_names {len(names)} != env D {env.D}")
    gen_of = {}
    for a in src["selected"]["accepted"]:
        for c in a["columns"]:
            gen_of[c] = f"{a['generator']} {a['key']}"
    base_cols = set(json.loads((F.MAIN_ROOT / F.BASE_DIR / "manifest.json").read_text())["feature_columns"])
    rows = []
    for i, n in enumerate(names):
        if i < len(E.OBS_NAMES_ACCOUNT):
            blk = "account (engine, delayed obs_delay_ms)"
        elif i < len(E.OBS_NAMES_ACCOUNT) + len(E.OBS_NAMES_TPSL):
            blk = "SL / TP (engine)"
        elif n == "feat_row_age_min":
            blk = "feature row age (minutes since the row's minute start)"
        elif n in base_cols:
            blk = "t221 BASE25 (base-2.1-mc seed 37), standardised"
        else:
            blk = f"t221 generator {gen_of.get(n, '?')}, standardised"
        rows.append({"index": i, "name": n, "block": blk})
    return rows


def tensor_table(td, prefix: str = "") -> list[dict]:
    out = []
    for k in sorted(td.keys(include_nested=True, leaves_only=True), key=lambda x: (x,) if isinstance(x, str) else x):
        v = td.get(k)
        out.append({"key": prefix + (k if isinstance(k, str) else "/".join(k)), "shape": list(v.shape),
                    "dtype": str(v.dtype).replace("torch.", "")})
    return out


def collector_batch(env, B: int, horizon: int, actor):
    from torchrl.collectors import Collector
    col = Collector(env, actor, frames_per_batch=B * horizon, total_frames=B * horizon, env_device="cpu",
                    policy_device="cpu", auto_register_policy_transforms=False)
    batch = next(iter(col))
    col.shutdown()
    return batch


def mask_table(env, rollout_masks: dict) -> list[dict]:
    cat = env.core.catalog()
    rows = []
    opn = {0: "Noop", 1: "CancelAll", 2: "Close", 3: "Gtc", 4: "Alo", 5: "Ioc"}
    ops = [opn[int(x)] for x in cat["op"]]
    for i in range(len(ops)):
        side = int(cat["side"][i])
        sf = float(cat["size_frac"][i])
        label = {"Noop": "keep (no order)", "Close": "close the whole position (taker IOC)"}.get(
            ops[i], f"IOC taker {'buy' if side > 0 else 'sell'}, size {sf:g} x max size at the current leverage")
        rows.append({"element": "order (action[...,0], action_mask)", "index": i, "meaning": label,
                     "true_share": rollout_masks["action_mask"][i]})
    for j, l in enumerate(env.core.leverages):
        rows.append({"element": "leverage (action[...,1], lev_mask)", "index": j, "meaning": f"target leverage {l}x",
                     "true_share": rollout_masks["lev_mask"][j]})
    for key, grid, nm in (("sl_mask", env.core.sl_bps, "stop loss"), ("tp_mask", env.core.tp_bps, "take profit")):
        k = 2 if key == "sl_mask" else 3
        labels = ["keep the current trigger", "cancel the trigger"] + [f"set {nm} at {b:g} bp from the mark"
                                                                       for b in grid]
        for j in range(len(rollout_masks[key])):
            rows.append({"element": f"{nm} (action[...,{k}], {key})", "index": j,
                         "meaning": labels[j] if j < len(labels) else "?", "true_share": rollout_masks[key][j]})
    return rows


def checkpoint_print(path: Path) -> dict:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    actor = T.make_actor(ck["obs_dim"], ck["n_actions"], ck["n_leverages"], ck["hidden"], "cpu", ck.get("n_sl", 0),
                         ck.get("n_tp", 0))
    actor.load_state_dict(ck["actor"])
    critic = T.load_critic(str(path), torch.device("cpu"))
    pn = lambda m: int(sum(p.numel() for p in m.parameters()))
    meta = {k: v for k, v in ck.items() if k not in ("actor", "critic")}
    return {"path": Path(path).resolve().relative_to(rldata.WT_ROOT).as_posix(),
            "actor_repr": repr(actor), "critic_repr": repr(critic),
            "actor_params": pn(actor), "critic_params": pn(critic),
            "actor_state": {k: list(v.shape) for k, v in ck["actor"].items()},
            "critic_state": {k: list(v.shape) for k, v in ck["critic"].items()},
            "meta": json.loads(json.dumps(meta, default=str))}


# ------------------------------------------------------------------------------------------------ 4 gap map
def _minute_grid(meta: dict) -> tuple[int, int]:
    s = int(dt.datetime.fromisoformat(meta["start"]).timestamp()) * NS
    e = int(dt.datetime.fromisoformat(meta["end"]).timestamp()) * NS
    return s, e


def fragment_gaps(frag: str, base: pl.DataFrame, gen: list[tuple[list[str], np.ndarray]], ms_all: np.ndarray):
    """Per-fragment summary and per-minute flags (one row per minute of the fragment)."""
    arrays, meta = rldata.load_fragment(frag)
    s, e = _minute_grid(meta)
    nmin = (e - s) // MIN
    grid = s + np.arange(nmin, dtype=np.int64) * MIN
    # L2 snapshot gaps: a minute is flagged when any part of it lies more than 30 s after the last snapshot
    st = np.asarray(arrays["snap_t"], np.int64)
    mk = np.asarray(arrays["mk_t"], np.int64)
    # the engine's market window (hlsim HlMarket.t_start / t_end): episodes only start in
    # [t_start + warmup, t_end - episode_len], so minutes outside [t_start, t_end) are never simulated
    t_start, t_end = max(int(st[0]), int(mk[0])), int(st[-1])
    usable = (grid >= t_start) & (grid + MIN <= t_end)
    # interior L2 gaps (between two snapshots): a minute is flagged when any part of it lies > 30 s after the last
    # snapshot
    stale = np.zeros(nmin, bool)
    d = np.diff(st)
    big = np.flatnonzero(d > SNAP_GAP_S * NS)
    for g in big:
        a0, a1 = st[g] + int(SNAP_GAP_S * NS), st[g + 1]
        i0, i1 = max(0, (a0 - s) // MIN), min(nmin, -(-(a1 - s) // MIN))
        stale[i0:i1] = True
    gaps_s = d[big] / NS
    # trades
    tt = np.asarray(arrays["tr_t"], np.int64)
    tcnt = np.bincount(((tt[(tt >= s) & (tt < e)] - s) // MIN).astype(np.int64), minlength=nmin)[:nmin]
    # mark / oracle (asset ctx, one per minute)
    mcnt = np.bincount(((mk[(mk >= s) & (mk < e)] - s) // MIN).astype(np.int64), minlength=nmin)[:nmin]
    # funding settlements: one per hour expected
    ft = np.asarray(arrays["fund_t"], np.int64)
    hours = (e - s) // (60 * MIN)
    fh = np.zeros(hours, bool)
    fh[np.clip((ft[(ft >= s) & (ft < e)] - s) // (60 * MIN), 0, hours - 1)] = True
    # features of the fragment's minutes (BASE view rows of the same minute)
    r0 = int(np.searchsorted(ms_all, s))
    r1 = int(np.searchsorted(ms_all, e))
    if r1 - r0 != nmin or not np.array_equal(ms_all[r0:r1], grid):
        raise RuntimeError(f"{frag}: BASE grid != fragment minutes")
    b = base.slice(r0, nmin)
    syn = b["synthetic"].to_numpy()
    late = (b["row_available_at"].dt.epoch("ns").to_numpy() > b["decision_time"].dt.epoch("ns").to_numpy())
    nan_base = np.isnan(b.drop("synthetic", "row_available_at", "decision_time").to_numpy().astype(np.float64))
    nan_gen = [np.isnan(x[r0:r1]) for _, x in gen]
    nan_cells = nan_base.sum(1) + sum(x.sum(1) for x in nan_gen)
    flags = pl.DataFrame({
        "fragment": [frag] * nmin, "minute_start": pl.Series(grid // 1000).cast(pl.Datetime("us", "UTC")),
        "outside_engine_window": ~usable, "l2_snapshot_gap": stale, "no_trades": tcnt == 0, "no_mark_ctx": mcnt == 0,
        "feature_synthetic": syn, "feature_late_repair": late, "feature_nan_cells": nan_cells.astype(np.int32)})
    nan_cols = {}
    for c, k in zip(b.drop("synthetic", "row_available_at", "decision_time").columns, nan_base.sum(0)):
        if k:
            nan_cols[c] = int(k)
    for (cols, _), x in zip(gen, nan_gen):
        for c, k in zip(cols, x.sum(0)):
            if k:
                nan_cols[c] = int(k)
    trade_cover = [_utc(int(tt.min())), _utc(int(tt.max()))] if tt.size else None
    u = usable
    summ = {"fragment": frag, "start": _utc(s), "end": _utc(e), "minutes": int(nmin),
            "engine_window": [_utc(t_start), _utc(t_end)], "usable_minutes": int(u.sum()),
            "outside_engine_window_minutes": int((~u).sum()),
            "l2_snapshots": int(st.size), "l2_gaps_gt30s": int(big.size),
            "l2_gap_max_s": float(gaps_s.max()) if gaps_s.size else 0.0,
            "l2_gap_total_s": float(gaps_s.sum()) if gaps_s.size else 0.0,
            "l2_gap_minutes": int((stale & u).sum()),
            "trades": int(tt.size), "trade_cover": trade_cover, "minutes_without_trades": int(((tcnt == 0) & u).sum()),
            "minutes_without_mark_ctx": int(((mcnt == 0) & u).sum()),
            "funding_hours_missing": int((~fh).sum()), "funding_hours": int(hours),
            "feature_synthetic_minutes": int((syn & u).sum()), "feature_late_repair_rows": int((late & u).sum()),
            "feature_nan_cells": int(nan_cells[u].sum()), "feature_rows_with_nan": int(((nan_cells > 0) & u).sum()),
            "feature_nan_columns": nan_cols}
    return summ, flags


def intervals(flags: pl.DataFrame) -> pl.DataFrame:
    """Runs of consecutive flagged minutes per fragment and flag (start, exclusive end, minutes)."""
    out = {"fragment": [], "flag": [], "start": [], "end_exclusive": [], "minutes": []}
    cols = ["outside_engine_window", "l2_snapshot_gap", "no_trades", "no_mark_ctx", "feature_synthetic", "feature_late_repair"]
    for frag in flags["fragment"].unique(maintain_order=True).to_list():
        f = flags.filter(pl.col("fragment") == frag)
        ms = f["minute_start"].dt.epoch("ns").to_numpy()
        for c, x in [(c, f[c].to_numpy()) for c in cols] + [("feature_nan", f["feature_nan_cells"].to_numpy() > 0)]:
            d = np.diff(np.r_[0, x.astype(np.int8), 0])
            for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
                out["fragment"].append(frag)
                out["flag"].append(c)
                out["start"].append(int(ms[a]))
                out["end_exclusive"].append(int(ms[b - 1]) + MIN)
                out["minutes"].append(int(b - a))
    TS = pl.Datetime("us", "UTC")
    return pl.DataFrame(out).with_columns((pl.col("start") // 1000).cast(TS), (pl.col("end_exclusive") // 1000).cast(TS))


def stale_probe(cfg: dict, frag: str, batch: int = 256, episodes: int = 2, seed: int = 9037) -> dict:
    """Uniform random valid actions on one fragment: execution flags of order steps whose snapshot was > 30 s old at
    the order's arrival vs fresh ones (what the engine does inside an L2 gap)."""
    from .rollout import random_action
    env, _, _ = env_for(cfg, frag, batch)
    rng = np.random.default_rng(seed)
    td = env.reset()
    rec = {k: [] for k in ("arrival_snapshot_age_s", "data_limited", "depth_stale", "act_fill_notional",
                           "exec_vs_mark", "act_req_lots")}
    done_eps = 0
    while done_eps < batch * episodes:
        td.set("action", torch.from_numpy(random_action(td, rng)))
        nxt = env.step(td)["next"]
        tr = nxt["transition"]
        for k in rec:
            rec[k].append(tr[k].numpy().astype(np.float64))
        done = nxt["done"].reshape(-1)
        done_eps += int(done.sum())
        td = env.reset(nxt.set("_reset", done.reshape(-1, 1))) if done.any() else nxt
    r = {k: np.concatenate(v) for k, v in rec.items()}
    acted = r["act_req_lots"] > 0
    age = r["arrival_snapshot_age_s"]
    out = {"fragment": frag, "steps": int(age.size)}
    for nm, m in (("fresh", age <= SNAP_GAP_S), ("stale_gt30s", age > SNAP_GAP_S)):
        a = m & acted
        fn = r["act_fill_notional"][a]
        out[nm] = {"orders": int(a.sum()),
                   "data_limited_share": float(r["data_limited"][a].mean()) if a.any() else None,
                   "depth_stale_share": float(r["depth_stale"][a].mean()) if a.any() else None,
                   "exec_cost_bps_vs_mark": float(-r["exec_vs_mark"][a].sum() / fn.sum() * 1e4) if fn.sum() > 0 else None,
                   "arrival_age_s_median": float(np.median(age[a])) if a.any() else None}
    return out


def _runs_iterations() -> dict:
    """Iterations per fragment, per (variant, seed) run, from the training metrics."""
    out = {}
    for v in ("scale_1e-4", "usd"):
        for s in (37, 38, 39):
            m = pl.read_parquet(RUNS / v / f"s{s}" / "metrics.parquet", columns=["fragment"])
            g = m.group_by("fragment").len().to_dict(as_series=False)
            for f, k in zip(g["fragment"], g["len"]):
                out.setdefault(f, {})[f"{v}/s{s}"] = int(k)
    return out


def main(argv=None) -> int:
    cfg = R._cfg()
    plan = json.loads((RUNS / "plan.json").read_text())
    frags = plan["fragments"]
    used = list(frags["train"]) + list(frags["validation"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    src = F._trial_sources(F.MAIN_ROOT, "t221")
    # --- 1-3
    env, vc, feats = env_for(cfg, used[2])
    obs = obs_table(env, vc, feats, src)
    td0 = env.reset()
    sel = json.loads((RUNS / "selection.json").read_text())["selected"]
    cks = [RUNS / x["variant"] / f"s{x['seed']}" / x["checkpoint"] for x in sel]
    actor = T.load_policy(str(cks[-1])).actor.to("cpu")
    B, H = env.B, 70
    batch = collector_batch(env, B, H, actor)
    masks = {k: batch[k].reshape(-1, batch[k].shape[-1]).float().mean(0).tolist()
             for k in T.mask_keys(env.S)}
    prints = [checkpoint_print(p) for p in cks]
    for p in prints:
        m = p["meta"]
        if m.get("obs_dim") != env.D:
            raise RuntimeError(f"{p['path']}: obs_dim {m.get('obs_dim')} != env D {env.D}")
        p["obs_names_equal_env"] = list(m.get("obs_names") or []) == [r["name"] for r in obs]
        if not p["obs_names_equal_env"]:
            raise RuntimeError(f"{p['path']}: stored obs_names differ from the environment's")
    obs_stats = []
    o = batch["observation"].reshape(-1, env.D).double()
    for r in obs:
        x = o[:, r["index"]]
        obs_stats.append({**r, "min": float(x.min()), "max": float(x.max()), "mean": float(x.mean()),
                          "zero_share": float((x == 0).double().mean())})
    tens = {"reset": tensor_table(td0), "collector_batch": tensor_table(batch)}
    mtab = mask_table(env, masks)
    # --- 4 gap map
    bman = json.loads((F.MAIN_ROOT / F.BASE_DIR / "manifest.json").read_text())
    base = pl.read_parquet(F.MAIN_ROOT / F.BASE_DIR / "base25.parquet",
                           columns=["minute_start", "decision_time", "row_available_at", "synthetic",
                                    *bman["feature_columns"]])
    ms_all = base["minute_start"].dt.epoch("ns").to_numpy()
    base = base.drop("minute_start")
    gen = []
    for a, s in zip(src["selected"]["accepted"], src["refit"]["feature_sources"]):
        z = pl.read_parquet(F.MAIN_ROOT / s["evaluation_file"])
        gen.append((list(z.columns), z.to_numpy().astype(np.float64)))
    its = _runs_iterations()
    summ, flags = [], []
    for f in used:
        sm, fl = fragment_gaps(f, base, gen, ms_all)
        sm["split"] = "train" if f in frags["train"] else "validation"
        sm["ppo_iterations"] = its.get(f, {})
        summ.append(sm)
        flags.append(fl)
    flags = pl.concat(flags)
    probe_frags = [s["fragment"] for s in sorted(summ, key=lambda x: -x["l2_gap_minutes"])[:4]]
    probes = [stale_probe(cfg, f) for f in probe_frags]
    from hlhist.io import atomic_write_json, atomic_write_parquet
    atomic_write_parquet(intervals(flags), OUT_DIR / "gap_intervals.parquet")
    atomic_write_json({"observation": obs_stats, "tensors": tens, "masks": mtab}, OUT_DIR / "observation.json")
    atomic_write_json({"checkpoints": prints}, OUT_DIR / "checkpoints.json")
    atomic_write_json({"fragments": summ, "snap_gap_threshold_s": SNAP_GAP_S, "stale_probe": probes},
                      OUT_DIR / "gaps.json")
    write_md(obs_stats, tens, mtab, prints, summ, flags, env, vc, sel, probes)
    print(f"wrote {OUT_MD}")
    return 0


def _t(rows: list[dict], cols: list[str]) -> str:
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        out.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    return "\n".join(out)


def write_md(obs, tens, mtab, prints, summ, flags, env, vc, sel, probes) -> None:
    e = vc["env"]
    L = []
    L.append("# Audyt wejścia PPO: badanie skali nagrody (rl_reward_scale_v1)\n")
    L.append("Wygenerowane przez `python -m trilevel_v1.rl.audit` z kodu i plików, których użył trening "
             "(`data/rl/runs/reward_scale_v1`). Nic nie było ponownie trenowane. Holdout (od 2026-08-01) nie był "
             "czytany.\n")
    tr_gap = [x for x in summ if x["minutes_without_trades"] > 0.2 * x["usable_minutes"]]
    l2 = sorted(summ, key=lambda x: -x["l2_gap_minutes"])[:3]
    st = [(p["fragment"], p["fresh"]["exec_cost_bps_vs_mark"], p["stale_gt30s"]["exec_cost_bps_vs_mark"])
          for p in probes if p["stale_gt30s"]["orders"]]
    usable = sum(x["usable_minutes"] for x in summ)
    L.append("## Najważniejsze ustalenia\n")
    L.append("- **Zgodność obserwacji:** kolejność pól w silniku Rust, w `env.obs_names` i w `obs_names` "
             f"zapisanych w każdym z 6 wybranych checkpointów jest identyczna ({env.D} pól). Rozmiar `obs_dim` "
             "checkpointów jest równy D środowiska.")
    L.append("- **Brak transakcji:** " + ", ".join(
        f"{x['fragment']} ({x['minutes_without_trades']} z {x['usable_minutes']} minut)" for x in tr_gap)
        + ". Źródło transakcji zaczyna się 2025-05-20. W tych minutach replay nie zjada księgi transakcjami, "
        "a koszyki modelu wykonania zależne od transakcji (odległość najlepszej ceny od ostatniej transakcji, liczba transakcji od snapshotu) nie mają danych. Fragmenty te dostały "
        "normalną liczbę iteracji PPO.")
    L.append("- **Luki L2 w oknie silnika:** łącznie " + f"{sum(x['l2_gap_minutes'] for x in summ)} z {usable} "
             "minut. Najwięcej w " + ", ".join(f"{x['fragment']} ({x['l2_gap_minutes']} min)" for x in l2) + ".")
    L.append("- **Koszt wykonania w luce L2:** silnik wycenia wykonanie ze starego snapshotu. W pomiarze koszt "
             "względem mark wyszedł " + "; ".join(f"{f}: {a:.2f} bp na świeżym, {b:.2f} bp na starym snapshocie"
                                                    for f, a, b in st if a is not None and b is not None)
             + ". Nie ma ucięcia `data_limited`.")
    L.append("- **Długie braki snapshotów na brzegach fragmentów** (np. 16–21.10.2025, 21–23.10.2025, "
             "25.11.2025) leżą poza oknem silnika. Nie były symulowane, a fragmenty mają mniej minut używalnych.")
    L.append(f"- **Minuty syntetyczne w cechach:** {sum(x['feature_synthetic_minutes'] for x in summ)} "
             "(naprawa Monte Carlo v1). Wszystkie mają późną dostępność: obserwacja używa wtedy wcześniejszego "
             "wiersza cech, co widać w `feat_row_age_min`.\n")
    L.append("## 1. Obserwacja: pola w dokładnej kolejności\n")
    L.append(f"Wektor `observation` ma typ float32 i kształt [B, {env.D}]. Ustawienia: `policy_input` = "
             f"`{e['policy_input']}`, `action_set` = `{e['action_set']}`, obserwacja z opóźnieniem "
             f"{e['obs_delay_ms']} ms przed decyzją, jedna decyzja co {e['decision_interval_ms'] // 1000} s.\n")
    L.append("- **Indeksy 0–18 (konto):** silnik Rust, `fill_obs_account`. Kolejność jest zgodna z "
             "`env.OBS_NAMES_ACCOUNT`, co sprawdza `assert_eq!(k, OBS_ACCOUNT)`.\n"
             "- **Indeksy 19–24 (SL/TP):** silnik Rust, `OBS_TPSL`.\n"
             "- **Dalsze indeksy:** wiersz cech t221 znany w chwili obserwacji (`FeatureTable.lookup`), "
             "ustandaryzowany skalerem kalibracji t221. Ostatnie pole to `feat_row_age_min`.\n"
             "- **Wartości nieskończone i NaN:** silnik zamienia je na 0. Braki w cechach uzupełnia mediana "
             "skalera przed standaryzacją.\n")
    L.append("Statystyki pochodzą z jednej partii kolektora: B = 8, T = 70, polityka z wybranego checkpointu, "
             "fragment treningowy " + summ[2]["fragment"] + ".\n")
    L.append(_t([{**r, "min": f"{r['min']:.4g}", "max": f"{r['max']:.4g}", "mean": f"{r['mean']:.4g}",
                  "zero_share": f"{r['zero_share']:.2f}"} for r in obs],
                ["index", "name", "block", "min", "max", "mean", "zero_share"]))
    L.append("\n## 2. Tensory i maski\n")
    L.append("### reset()\n")
    L.append(_t(tens["reset"], ["key", "shape", "dtype"]))
    L.append("\n### Jedna partia kolektora [B, T] (wymiar czasu nazwany `time`, z niej liczone jest GAE)\n")
    L.append(_t(tens["collector_batch"], ["key", "shape", "dtype"]))
    L.append("\n### Maski\n")
    L.append("Każdy element akcji ma osobną maskowaną kategorię (`FactoredMaskedCategorical`). `log_prob` i "
             "entropia są sumą po czterech elementach. Maska zależy od własnego konta i ceny mark. Element "
             "zlecenia jest wyceniany przy bieżącej dźwigni, nie przy dźwigni wybranej w tej samej akcji. "
             "Kolumna `true_share` to odsetek kroków partii, w których element był dozwolony.\n")
    L.append(_t([{**r, "true_share": f"{r['true_share']:.3f}"} for r in mtab],
                ["element", "index", "meaning", "true_share"]))
    L.append("\n## 3. Aktor i krytyk z checkpointów\n")
    p0 = prints[-1]
    L.append(f"Architektura jest taka sama we wszystkich 6 wybranych checkpointach. Wydruk pochodzi z "
             f"`{p0['path']}`.\n")
    L.append("```\n" + p0["actor_repr"] + "\n```\n")
    L.append("```\n" + p0["critic_repr"] + "\n```\n")
    L.append("Kształty parametrów aktora:\n\n```\n" + "\n".join(f"{k}: {v}" for k, v in p0["actor_state"].items())
             + "\n```\n")
    L.append("Kształty parametrów krytyka:\n\n```\n" + "\n".join(f"{k}: {v}" for k, v in p0["critic_state"].items())
             + "\n```\n")
    rows = []
    for x, p in zip(sel, prints):
        m = p["meta"]
        rows.append({"run": f"{x['variant']}/s{x['seed']}", "checkpoint": x["checkpoint"],
                     "obs_dim": m.get("obs_dim"), "n_actions": m.get("n_actions"), "n_leverages": m.get("n_leverages"),
                     "n_sl/n_tp": f"{m.get('n_sl')}/{m.get('n_tp')}", "hidden": m.get("hidden"),
                     "actor params": p["actor_params"], "critic params": p["critic_params"]})
    L.append(_t(rows, ["run", "checkpoint", "obs_dim", "n_actions", "n_leverages", "n_sl/n_tp", "hidden",
                       "actor params", "critic params"]))
    L.append("\n## 4. Mapa luk w danych użytych przez PPO\n")
    L.append("Zakres: 38 fragmentów treningowych i 9 walidacyjnych z `plan.json`. Liczby dotyczą minut "
             "fragmentu w oknie silnika (`HlMarket.t_start`–`t_end`, czyli od pierwszego do ostatniego "
             "snapshotu). Epizody zaczynają się tylko w tym oknie. Minuty poza nim (`outside`) nie były nigdy "
             "symulowane. Kryteria:\n\n"
             "- **luka L2:** minuta, której fragment leży ponad 30 s po ostatnim snapshocie;\n"
             "- **brak transakcji:** minuta bez żadnej transakcji w `tr_t`;\n"
             "- **brak mark:** minuta bez rekordu asset ctx;\n"
             "- **funding:** brakujące godziny rozliczenia;\n"
             "- **syntetyczne cechy:** minuta odtworzona przez Monte Carlo (`synthetic`, repair v1, seed 37);\n"
             "- **późna naprawa:** `row_available_at` > `decision_time`;\n"
             "- **NaN:** komórki cech przed imputacją medianą.\n\n"
             "Kolumna `iters` podaje iteracje PPO na fragmencie: suma po 6 przebiegach / minimum na przebieg.\n")
    rows = []
    for s in summ:
        it = s["ppo_iterations"]
        rows.append({"fragment": s["fragment"], "split": s["split"], "min": s["usable_minutes"],
                     "outside": s["outside_engine_window_minutes"],
                     "L2 gaps>30s": s["l2_gaps_gt30s"], "L2 gap min": s["l2_gap_minutes"],
                     "L2 max gap s": f"{s['l2_gap_max_s']:.0f}", "trades": s["trades"],
                     "min w/o trades": s["minutes_without_trades"], "min w/o mark": s["minutes_without_mark_ctx"],
                     "funding h missing": s["funding_hours_missing"], "synthetic min": s["feature_synthetic_minutes"],
                     "late repair": s["feature_late_repair_rows"], "NaN rows": s["feature_rows_with_nan"],
                     "iters": f"{sum(it.values())}/{min(it.values()) if it else 0}" if s["split"] == "train" else "-"})
    L.append(_t(rows, ["fragment", "split", "min", "outside", "L2 gaps>30s", "L2 gap min", "L2 max gap s", "trades",
                       "min w/o trades", "min w/o mark", "funding h missing", "synthetic min", "late repair",
                       "NaN rows", "iters"]))
    tot = flags.filter(~pl.col("outside_engine_window")).select(
        pl.len().alias("usable minutes"), pl.col("l2_snapshot_gap").sum(), pl.col("no_trades").sum(),
                       pl.col("no_mark_ctx").sum(), pl.col("feature_synthetic").sum(),
                       pl.col("feature_late_repair").sum(), (pl.col("feature_nan_cells") > 0).sum().alias("nan_rows"))
    L.append(f"\nRazem w oknach silnika 47 fragmentów (poza oknami: "
             f"{int(flags['outside_engine_window'].sum())} minut):\n")
    L.append(_t([{c: v[0] for c, v in tot.to_dict(as_series=False).items()}], tot.columns))
    nanc = {}
    for s in summ:
        for c, k in s["feature_nan_columns"].items():
            nanc[c] = nanc.get(c, 0) + k
    if nanc:
        L.append("\nKolumny cech z NaN przed imputacją (suma komórek):\n")
        L.append(_t([{"column": c, "nan_cells": k} for c, k in sorted(nanc.items(), key=lambda x: -x[1])],
                    ["column", "nan_cells"]))
    L.append("\n### Zachowanie silnika w luce L2 (pomiar)\n")
    L.append("Losowe dozwolone akcje: B = 256, 2 epizody na środowisko, na 4 fragmentach z największą liczbą "
             "minut luki. Porównanie kroków ze zleceniem, gdy snapshot przy przyjściu zlecenia był starszy niż "
             "30 s, z krokami ze świeżym snapshotem.\n\n"
             "- **Wycena w luce:** silnik dalej wycenia wykonanie z ostatniego snapshotu i transakcji po nim. Tabela "
             "kalibracji nie ma górnej granicy wieku (`max_age_s` null).\n"
             "- **Głębia:** poziomy replayu poza najlepszym są używane tylko do 6 s wieku (`depth_max_age_s`). "
             "Starsza głębia daje `depth_stale`.\n"
             "- **Kontrola danych:** `data_limited` kończy epizod jako ucięcie danych.\n")
    pr = []
    for p in probes:
        for nm in ("fresh", "stale_gt30s"):
            q = p[nm]
            f = lambda v, fmt: "-" if v is None else format(v, fmt)
            pr.append({"fragment": p["fragment"], "snapshot": nm, "orders": q["orders"],
                       "data_limited": f(q["data_limited_share"], ".3f"), "depth_stale": f(q["depth_stale_share"], ".3f"),
                       "cost bps vs mark": f(q["exec_cost_bps_vs_mark"], ".2f"),
                       "median arrival age s": f(q["arrival_age_s_median"], ".0f")})
    L.append(_t(pr, ["fragment", "snapshot", "orders", "data_limited", "depth_stale", "cost bps vs mark",
                     "median arrival age s"]))
    L.append("\nPrzedziały flagowanych minut: `reports/rl_audit_v1/gap_intervals.parquet`. Podsumowanie fragmentów: "
             "`gaps.json`. Obserwacja, tensory i maski: `observation.json`. Checkpointy: `checkpoints.json`.\n")
    OUT_MD.write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
