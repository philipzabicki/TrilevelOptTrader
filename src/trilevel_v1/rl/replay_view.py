"""Interactive replay of a saved PPO checkpoint (taker / SL-TP policies of the window study and the t136 pilots).

    python -m trilevel_v1.rl.replay_view serve [--port 8765]           # browser UI: choose checkpoint + period, watch
    python -m trilevel_v1.rl.replay_view run --ckpt <ckpt.pt> --start 2026-07-10T00:00 --end 2026-07-11T00:00 \
           --mode fresh|slice [--out <dir>]
    python -m trilevel_v1.rl.replay_view verify --ckpt <ckpt.pt> --segment eval_jul_0 --from ... --to ...

Two start modes (both through the standard PPO evaluation loop of hpo_eval.run_segment: same environment config,
observation, deterministic action choice and engine call):
  fresh  a new account of equity0 (100 USDC) at `start`, replayed until `end`;
  slice  the whole evaluation segment that contains [start, end) is replayed from its own start with 100 USDC (the
         ordinary evaluation account); the view shows [start, end) with the account's actual balance and position.

Recorded per decision inside the view window, during the same actor forward that chooses the action (forward hooks):
the activations of every leaf layer of the actor network (including its input = the 354 standardised market features,
the 87 t136 columns of the B variant and the 24 account fields), the probabilities of every categorical element,
the Beta parameters of the active continuous values (continuous mode), the chosen action before engine rounding,
and, from a separate critic forward on the same input (not used for the action), V(s) and the critic activations.
Engine outcomes come from the step records and the engine trace (fills, rejects, SL / TP). Book frames are not
stored: the order-book detail around the cursor is produced on demand by replaying the recorded actions through the
engine with book tracing on in a short window and rendering it with the existing renderer (render.py).
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import threading
import time
from pathlib import Path

import numpy as np

from . import cont_action as CA
from . import data as rldata
from . import hpo_data as HD

ROOT = Path(os.environ["REPLAY_VIEW_ROOT"]) if os.environ.get("REPLAY_VIEW_ROOT") else rldata.RL_ROOT / "runs" / "replay_view"
HOLDOUT = dt.datetime(2026, 8, 1, tzinfo=dt.timezone.utc)
CHUNK = 720                      # decisions per activation chunk file (12 h of minutes)
ASSETS = Path(__file__).with_name("replay_view_assets")
REJECT = {0: "", 1: "price tick", 2: "size zero after flooring to lots", 3: "below minimum notional (10 USD)",
          4: "insufficient margin", 5: "ALO would cross", 6: "no book", 7: "max open orders", 8: "leverage locked",
          9: "no position", 10: "IOC no fill", 11: "leverage change needs more margin than free",
          12: "SL/TP price not positive / wrong side after tick rounding"}
STATUS = {0: "no order", 1: "filled", 2: "partially filled", 3: "not filled", 4: "rejected", 5: "resting"}
STEP_KEEP = ("t_before", "t_after", "equity_before", "equity_after", "balance_after", "margin_after", "upnl_after",
             "mark_before", "mark_after", "pos_before", "pos_after", "realized", "fees", "funding", "turnover",
             "n_fills", "n_rejects", "last_reject", "liquidated", "lev_changed", "lev_reject", "act_req_lots",
             "act_fill_lots", "act_fill_notional", "act_status", "act_reason", "data_limited", "data_limit_reason",
             "sl_set", "sl_cancel", "sl_reject", "tp_set", "tp_cancel", "tp_reject", "sl_n", "tp_n", "sl_trig_px",
             "tp_trig_px", "sl_active", "tp_active", "fees_tpsl", "lev_after", "pos_act_before", "pos_act_after",
             "sl_px_end", "tp_px_end", "sl_px_set", "tp_px_set", "terminated", "truncated", "act_reversal")


def utc(s: str) -> dt.datetime:
    return HD.utc(s) if "T" in s else dt.datetime.fromisoformat(s).replace(tzinfo=dt.timezone.utc)


def _j(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def _jw(o, p):
    from hlhist.io import atomic_write_json
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(o, p)


# =================================================================================== checkpoints and tables
def checkpoints() -> list[dict]:
    """PPO checkpoints of the taker studies that this view can replay (newest studies first)."""
    out = []
    pats = [("t136_ppo_cont_v1", "t136_ppo_cont_v1/runs/*/*/ckpt_*.pt"),
            ("t136_ppo_pilot_v1", "t136_ppo_pilot_v1/runs/*/*/ckpt_*.pt"),
            ("arch_study_v1 s00", "arch_study_v1/ppo/runs/s00/*/ckpt_*.pt")]
    base = rldata.RL_ROOT / "runs"
    for study, pat in pats:
        for p in sorted(base.glob(pat)):
            rel = p.relative_to(base).as_posix()
            out.append({"id": rel, "study": study, "run": p.parent.name, "variant": p.parent.parent.name
                        if study.startswith("t136") else "s00", "ckpt": p.name})
    return out


def ckpt_path(cid: str) -> Path:
    p = (rldata.RL_ROOT / "runs" / cid).resolve()
    if not p.is_file() or p.suffix != ".pt":
        raise ValueError(f"unknown checkpoint {cid}")
    return p


def load_policy(path: Path, device):
    """(actor, critic, info) of a checkpoint; the feature table of its training (t136 columns when present)."""
    import torch
    from . import hpo_models as HM
    from . import hpo_run as R
    from . import hpo_v2 as V2
    from . import t136_ppo as T
    st = torch.load(path, map_location="cpu", weights_only=False)
    p = st["params"]
    cfg = V2.cfg()
    if st.get("cont_spec") is not None:
        cfg["research_parameters"]["continuous_actions"] = dict(st["cont_spec"])
    tag = p.get("extra_input")
    if tag is not None:
        variant = {"t136_zeros_87": "A", "t136_last_block_87": "B"}[tag]
        if st["block"] != "jul":
            raise ValueError("t136 tables exist for the jul training block only")
        if variant == "B":
            from . import t136_ppo_cont as C
            T.load_vectors = C.load_vectors_v1
        fs, X, tinfo = T.build_table(variant, int(st["seed"]))
    else:
        fs = R.feature_source()
        pp = fs.fit_scaler(*HD.scaler_range(cfg, st["block"]))
        X = torch.from_numpy(fs.standardised(pp)).to(device)
        tinfo = {"scaler_sha": pp["sha"], "variant": "none"}
    if fs.meta["sha256"] != st["features_sha256"]:
        raise RuntimeError("feature table of the checkpoint differs from the rebuilt one")
    fw = HM.FeatureWindow(X)
    actor, critic, holder = HM.build_any(p, st["F"], st["dims"], fw, device, st.get("cont_spec"))
    actor.load_state_dict(st["actor"])
    critic.load_state_dict(st["critic"])
    actor.eval()
    critic.eval()
    names = list(fs.names) + list(st["account_names"])
    return actor, critic, {"cfg": cfg, "fs": fs, "st": st, "table": tinfo, "input_names": names}


# ======================================================================================= network recording
class Recorder:
    """Forward hooks on every leaf module of the actor / critic network: output of the decision row."""

    def __init__(self, actor, critic):
        from . import hpo_models as HM
        self.nets = {"actor": next(m for m in actor.modules() if isinstance(m, HM.Net)),
                     "critic": next(m for m in critic.modules() if isinstance(m, HM.Net))}
        self.cur: dict[str, np.ndarray] = {}
        self.layers: list[dict] = []
        self.hooks = []
        for who, net in self.nets.items():
            first = [True]
            for name, m in net.named_modules():
                if len(list(m.children())) or name == "":
                    continue
                key = f"{who}.{name}"
                self.layers.append({"key": key, "net": who, "module": name, "type": type(m).__name__})
                self.hooks.append(m.register_forward_hook(self._hook(key)))
                if first[0]:                         # input of the first leaf = what the network receives
                    first[0] = False
                    self.layers.insert(len(self.layers) - 1, {"key": f"{who}.input", "net": who, "module": "input",
                                                              "type": "Input"})
                    self.hooks.append(m.register_forward_pre_hook(self._pre(f"{who}.input")))

    @staticmethod
    def _flat(t):
        x = t.detach().float()
        if x.dim() == 3:                             # [N, C, W] / [N, W, C]: newest time position
            x = x[:, :, -1] if x.shape[1] > x.shape[2] else x[:, -1, :]
        return x.reshape(x.shape[0], -1)[0].cpu().numpy().astype(np.float32)

    def _hook(self, key):
        def f(m, a, out):
            self.cur[key] = self._flat(out[0] if isinstance(out, tuple) else out)
        return f

    def _pre(self, key):
        def f(m, a):
            self.cur[key] = self._flat(a[0])
        return f

    def close(self):
        for h in self.hooks:
            h.remove()


def _masked_probs(logits, mask) -> np.ndarray:
    lg = logits.float().clone()
    lg[~mask] = -float("inf")
    return torch_softmax(lg)


def torch_softmax(x):
    import torch
    return torch.softmax(x, -1)[0].cpu().numpy().astype(np.float32)


# ================================================================================================ replay
def find_segment(cfg: dict, start: dt.datetime, end: dt.datetime) -> dict:
    for b in ("feb", "apr", "jul"):
        for s in HD.segments(cfg, b):
            if HD.utc(s["start"]) <= start and end <= HD.utc(s["end"]):
                return s
    raise ValueError("the period is not inside one evaluation segment (feb / apr / jul, development only)")


def periods(cfg: dict) -> list[dict]:
    return [{"segment": s["name"], "start": HD.utc(s["start"]).strftime("%Y-%m-%dT%H:%M"),
             "end": HD.utc(s["end"]).strftime("%Y-%m-%dT%H:%M")} for b in ("feb", "apr", "jul")
            for s in HD.segments(cfg, b)]


def replay(ckpt: Path, start: str, end: str, mode: str, out: Path | None = None, progress=None,
           device=None, threads: int = 8) -> Path:
    """Run a recorded replay; returns its directory."""
    import torch
    from torchrl.envs.utils import ExplorationType, set_exploration_type
    import hlsim
    from . import env as E
    from . import hpo_eval as EV
    from .hpo_train import Obs
    t_s, t_e = utc(start), utc(end)
    if t_e > HOLDOUT or t_s >= t_e:
        raise ValueError("period must end by 2026-08-01 (holdout closed) and start before it ends")
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    actor, critic, info = load_policy(ckpt, device)
    cfg, fs, st = info["cfg"], info["fs"], info["st"]
    seg = find_segment(cfg, t_s, t_e)
    sim_start = HD.utc(seg["start"]) if mode == "slice" else t_s
    sim_end = HD.utc(seg["end"]) if mode == "slice" else t_e
    run_seg = {**seg, "start": sim_start.strftime("%Y-%m-%dT%H:%M"), "end": sim_end.strftime("%Y-%m-%dT%H:%M")}
    env_cfg = EV.segment_env_cfg(cfg, run_seg, "central")
    cont = CA.is_continuous(env_cfg)
    sp = CA.spec(env_cfg) if cont else None
    key = hashlib.sha256(json.dumps([str(ckpt), start, end, mode]).encode()).hexdigest()[:12]
    out = out or ROOT / key
    out.mkdir(parents=True, exist_ok=True)
    market, mmeta = E.make_market(seg["name"])
    core = hlsim.HlEnv(market, env_cfg, 1, threads, [0])
    core.set_trace_window(0, 0, 0)                   # events only; book frames on demand (book detail)
    obs = Obs(env_cfg, fs, device)
    t0 = int(sim_start.timestamp()) * HD.NS
    o = core.reset_at([t0])
    n_steps = int(round(env_cfg["episode_len_ms"] / env_cfg["decision_interval_ms"]))
    w0 = int(round((t_s - sim_start).total_seconds() / 60.0))
    w1 = int(round((t_e - sim_start).total_seconds() / 60.0))
    rec = Recorder(actor, critic)
    steps = {k: [] for k in STEP_KEEP}
    acts, probs, values, logp, betas = [], {"order": [], "lev": [], "sl": [], "tp": []}, [], [], []
    chunk_buf: dict[str, list] = {}
    idx_rows, decided, all_acts = [], 0, []
    dist_keys = ["action_mask", "lev_mask", "sl_mask", "tp_mask"]
    for k in range(n_steps):
        td = obs.td(o)
        inside = w0 <= k < w1
        with torch.no_grad(), set_exploration_type(ExplorationType.DETERMINISTIC):
            rec.cur = {}
            ao = actor(td[0:1].clone(False))           # the forward that chooses the action (as hpo_eval)
            a = ao["action"].float().cpu().numpy()[0] if cont else ao["action"].cpu().numpy()[0]
            if inside:
                v = critic(td[0:1].select("feat_idx", "account").clone(False))["state_value"]
                values.append(float(v.reshape(-1)[0]))
                logp.append(float(ao["sample_log_prob"].reshape(-1)[0]) if "sample_log_prob" in ao.keys() else
                            float(ao.get("action_log_prob", torch.zeros(1)).reshape(-1)[0]))
                heads = ("logits", "lev_logits", "sl_logits", "tp_logits")
                for hname, lk, mk in zip(("order", "lev", "sl", "tp"), heads, dist_keys):
                    probs[hname].append(_masked_probs(ao[lk], ao[mk].bool() if mk != "action_mask" else ao["action_mask"].bool()))
                if cont:
                    bp = [CA.beta_params(ao[h]) for h in ("size_ab", "slv_ab", "tpv_ab")]
                    betas.append([float(x.reshape(-1)[0]) for pair in bp for x in pair])
                idx_rows.append(int(td["feat_idx"][0]))
                for lk, arr in rec.cur.items():
                    chunk_buf.setdefault(lk, []).append(arr.astype(np.float16))
        act = a[None, :].astype(np.float32 if cont else np.int64)
        all_acts.append(act[0])
        o = CA.engine_step(core, act, env_cfg)
        if inside:
            acts.append(a.astype(np.float64))
            for f in STEP_KEEP:
                steps[f].append(np.asarray(o[f])[0].item())
            decided += 1
            if len(next(iter(chunk_buf.values()))) == CHUNK:
                _flush(out, chunk_buf, (decided - 1) // CHUNK)
        if progress is not None and k % 200 == 0:
            progress(k / n_steps)
        if bool(np.asarray(o["terminated"])[0]) or bool(np.asarray(o["truncated"])[0]):
            break
    if decided == 0:
        raise RuntimeError("the account ended before the view window")
    if chunk_buf and len(next(iter(chunk_buf.values()))):
        _flush(out, chunk_buf, (decided - 1) // CHUNK)
    rec.close()
    tr = core.trace(0)
    _write(out, info, ckpt, start, end, mode, seg, run_seg, env_cfg, sp, w0, decided, steps, acts, probs, values, logp,
           betas, idx_rows, tr, market, mmeta, rec.layers, k + 1, np.asarray(all_acts))
    if progress is not None:
        progress(1.0)
    return out


def _flush(out: Path, buf: dict, chunk: int) -> None:
    d = out / "act"
    d.mkdir(exist_ok=True)
    np.savez_compressed(d / f"c{chunk:04d}.npz", **{k.replace(".", "__"): np.stack(v) for k, v in buf.items()})
    for v in buf.values():
        v.clear()


def candles(market_arrays: dict, t0: int, n: int) -> dict:
    """1-minute OHLCV of the historical trades for minutes [t0 + i min, t0 + (i + 1) min)."""
    tt, px, sz = market_arrays["tr_t"], market_arrays["tr_px"] / 10.0, market_arrays["tr_sz"] / 1e5
    edges = t0 + np.arange(n + 1, dtype=np.int64) * 60 * HD.NS
    lo = np.searchsorted(tt, edges, side="left")
    o = np.full(n, np.nan)
    h, low, c, v = o.copy(), o.copy(), o.copy(), np.zeros(n)
    for i in range(n):            # n <= period length in minutes; slices are contiguous
        a, b = lo[i], lo[i + 1]
        if b > a:
            p = px[a:b]
            o[i], h[i], low[i], c[i], v[i] = p[0], p.max(), p.min(), p[-1], float(sz[a:b].sum())
    return {"open": o, "high": h, "low": low, "close": c, "volume": v}


def _write(out, info, ckpt, start, end, mode, seg, run_seg, env_cfg, sp, w0, n, steps, acts, probs, values, logp,
           betas, idx_rows, tr, market, mmeta, layers, simulated, all_acts) -> None:
    import polars as pl
    from hlhist.io import atomic_write_parquet
    st = info["st"]
    S = {k: np.asarray(v) for k, v in steps.items()}
    A = np.asarray(acts)
    t_dec = S["t_before"].astype(np.int64)
    arr, _ = rldata.load_fragment(seg["name"])
    cd = candles(arr, int(t_dec[0]) if n else 0, n)
    np.savez_compressed(out / "steps.npz", **S, actions=A, values=np.asarray(values, np.float32),
                        logp=np.asarray(logp, np.float32), feat_idx=np.asarray(idx_rows, np.int64),
                        betas=np.asarray(betas, np.float32).reshape(n, -1),
                        **{f"p_{k}": np.asarray(v, np.float32) for k, v in probs.items()},
                        **{f"c_{k}": v for k, v in cd.items()})
    np.save(out / "all_actions.npy", all_acts)          # every simulated step (book detail replays them)
    ev = pl.DataFrame({k[2:]: np.asarray(tr[k]) for k in tr if k.startswith("e_")})
    atomic_write_parquet(ev, out / "events.parquet")
    lmeta = []
    with np.load(out / "act" / "c0000.npz") as z:
        for L in layers:
            kk = L["key"].replace(".", "__")
            if kk in z.files:
                lmeta.append({**L, "units": int(z[kk].shape[1])})
    meta = {"schema": "rl-replay-view-1.0", "ckpt": str(ckpt), "ckpt_sha256": hashlib.sha256(Path(ckpt).read_bytes()).hexdigest(),
            "study_params": st["params"], "block": st["block"], "seed": st["seed"], "table": info["table"],
            "action_mode": "continuous" if sp else "discrete", "cont_spec": sp,
            "grid": None if sp else {k: env_cfg[k] for k in ("size_fracs", "leverages", "sl_bps", "tp_bps")},
            "start": start, "end": end, "mode": mode, "segment": seg, "simulated": run_seg, "window_first_step": w0,
            "steps": n, "steps_simulated": simulated, "chunk": CHUNK,
            "t_first_ns": int(t_dec[0]) if n else None,
            "delays_ms": {"obs_delay": env_cfg["obs_delay_ms"], "action_latency": env_cfg["action_latency_ms"],
                          "decision_interval": env_cfg["decision_interval_ms"]},
            "equity0_usd": env_cfg["equity0_usd"], "equity_at_window_start": float(S["equity_before"][0]) if n else None,
            "input_names": info["input_names"], "n_market": int(info["fs"].fs.F if hasattr(info["fs"], "fs") else info["fs"].F),
            "n_t136": 87 if st["params"].get("extra_input") else 0, "layers": lmeta,
            "reject_names": REJECT, "status_names": STATUS, "fragment": seg["name"],
            "created_utc": dt.datetime.now(dt.timezone.utc).isoformat()}
    _jw(meta, out / "meta.json")
    run_json = {"fragment": seg["name"], "fragment_meta": mmeta, "config": {"env": env_cfg},
                "config_sha256": "", "reward_source_sha256": "", "policy": Path(ckpt).name}
    _jw(run_json, out / "render_run.json")


# ============================================================================================ book detail
def book_detail(rdir: Path, step: int, half_min: int = 10) -> Path:
    """Order-book view (existing renderer) for decisions [step - half, step + half] of a replay: the recorded actions are
    replayed through the engine from the start of the simulated range with book tracing on only in that window."""
    import polars as pl
    import hlsim
    from hlhist.io import atomic_write_json, atomic_write_parquet, atomic_write_text
    from . import env as E
    from . import render as RD
    from .rollout import trace_frames
    meta = _j(rdir / "meta.json")
    out = rdir / "book" / f"s{step:06d}"
    html = out / "book.html"
    if html.exists():
        return html
    rj = _j(rdir / "render_run.json")
    env_cfg = rj["config"]["env"]
    with np.load(rdir / "steps.npz") as z:
        S = {k: z[k] for k in z.files}
    a_win = S["actions"]
    w0, n = meta["window_first_step"], meta["steps"]
    lo, hi = max(0, step - half_min), min(n, step + half_min + 1)
    t_lo, t_hi = int(S["t_before"][lo]), int(S["t_after"][hi - 1])
    allacts = np.load(rdir / "all_actions.npy")          # every action from the simulated start
    market, _ = E.make_market(meta["fragment"])
    core = hlsim.HlEnv(market, env_cfg, 1, 2, [0])
    core.set_trace_window(0, t_lo, t_hi)
    core.reset_at([int(utc(meta["simulated"]["start"]).timestamp()) * HD.NS])
    if not np.array_equal(allacts[w0:w0 + n].astype(np.float64), a_win.astype(np.float64)):
        raise RuntimeError("all_actions.npy does not contain the window actions")
    stop = w0 + hi
    o = None
    for k in range(stop):
        o = CA.engine_step(core, allacts[k:k + 1].astype(np.float32 if meta["action_mode"] == "continuous" else np.int64), env_cfg)
    if abs(float(np.asarray(o["equity_after"])[0]) - float(S["equity_after"][hi - 1])) > 0:
        raise RuntimeError("book replay diverged from the recorded replay")
    fr = trace_frames(core.trace(0))
    d = out / "trace_0_0"
    ev = fr["events"].filter((pl.col("t") >= t_lo) & (pl.col("t") < t_hi))
    dec = fr["decisions"].filter((pl.col("t") >= t_lo) & (pl.col("t") < t_hi))
    for name, df in (("events", ev), ("book", fr["book"]), ("decisions", dec), ("orders", fr["orders"])):
        atomic_write_parquet(df, d / f"{name}.parquet")
    rows = []
    for i in range(lo, hi):
        rows.append({"env": 0, "episode": 0, "step": i - lo, "reward": float(S["equity_after"][i] - S["equity_before"][i]),
                     **{k: S[k][i].item() for k in ("t_before", "t_after", "equity_before", "equity_after", "pos_after",
                                                     "fees", "funding", "n_fills", "n_rejects", "lev_reject",
                                                     "data_limited", "data_limit_reason")},
                     "rc_equity_delta_usd": float(S["equity_after"][i] - S["equity_before"][i])})
    atomic_write_parquet(pl.DataFrame(rows), out / "transitions.parquet")
    atomic_write_json(rj, out / "run.json")
    p = RD.build_payload(out, "trace_0_0")
    for j, dd in enumerate(p["decisions"]):
        dd["desc"] = describe_step(meta, S, lo + j)
    heat = RD.depth_image(out, "trace_0_0")
    payload = json.dumps({**p, "heat": heat}, separators=(",", ":")).replace("</", "<\\/")
    from plotly.offline import get_plotlyjs_version
    page = (RD.TEMPLATE.replace("__TITLE__", f"order book · step {step}")
            .replace("__PLOTLY__", "/static/plotly.min.js").replace("__PAYLOAD__", payload))
    atomic_write_text(page, html)
    return html


def describe_step(meta: dict, S: dict, i: int) -> str:
    a = S["actions"][i]
    if meta["action_mode"] == "continuous":
        v = CA.values(a[None, :].astype(np.float32), meta["cont_spec"])
        return CA.describe(v, 0)
    g = meta["grid"]
    nf = len(g["size_fracs"])
    k = int(a[0])
    if k == 0:
        s = "NOOP"
    elif k == 1:
        s = "CLOSE"
    else:
        s = ("BUY " if k < 2 + nf else "SELL ") + f"{g['size_fracs'][(k - 2) % nf]:.0%}"
    s += f", lev {g['leverages'][int(a[1])]}x"
    for nm, x, b in (("SL", int(a[2]), g["sl_bps"]), ("TP", int(a[3]), g["tp_bps"])):
        s += f", {nm} " + ("KEEP" if x == 0 else "CANCEL" if x == 1 else f"SET {b[x - 2]} bps")
    return s


# ================================================================================================ verify
def verify(ckpt: Path, start: str, end: str, out: Path, threads: int = 8) -> dict:
    """Recorded replay (slice of a whole evaluation segment) vs the ordinary evaluation (hpo_eval.run_segment, no hooks)
    of the same checkpoint: actions, fills, rewards and PnL must be equal; plus the stored evaluation curve."""
    import torch
    from . import hpo_eval as EV
    m0 = _j(out / "meta.json") if (out / "meta.json").exists() else None
    if m0 and Path(m0["ckpt"]) == Path(ckpt) and (m0["start"], m0["end"], m0["mode"]) == (start, end, "slice"):
        rdir = out                                      # recorded replay already there
    else:
        rdir = replay(ckpt, start, end, "slice", out, threads=threads)
    meta = _j(rdir / "meta.json")
    actor, critic, info = load_policy(ckpt, torch.device("cuda"))
    seg = meta["segment"]
    r = EV.run_segment(info["cfg"], seg, [actor], info["fs"], "central", threads, torch.device("cuda"),
                       record_actions=True)
    w0, n = meta["window_first_step"], meta["steps"]
    with np.load(rdir / "steps.npz") as z:
        S = {k: z[k] for k in z.files}
    A0 = r["actions"][0][w0:w0 + n].astype(np.float64)
    rec = {f: v[0][w0:w0 + n] for f, v in r["records"].items()}
    ev = __import__("polars").read_parquet(rdir / "events.parquet")
    res = {"segment": seg["name"], "window_steps": n, "window_first_step": w0,
           "actions_equal": bool(np.array_equal(A0, S["actions"])),
           "equity_equal": bool(np.array_equal(rec["equity_after"], S["equity_after"])),
           "rewards_equal": bool(np.array_equal(np.diff(np.concatenate([[S["equity_before"][0]], rec["equity_after"]])),
                                                S["equity_after"] - S["equity_before"])),
           "pos_equal": bool(np.array_equal(rec["pos_after"], S["pos_after"].astype(np.float64))),
           "fees_equal": bool(np.array_equal(rec["fees"], S["fees"])),
           "funding_equal": bool(np.array_equal(rec["funding"], S["funding"])),
           "fill_lots_equal": bool(np.array_equal(rec["act_fill_lots"], S["act_fill_lots"].astype(np.float64))),
           "fills_in_window": int(((ev["kind"] == 3) & (ev["t"] >= int(S["t_before"][0])) & (ev["t"] < int(S["t_after"][-1]))).sum()),
           "pnl_window_usd": float(S["equity_after"][-1] - S["equity_before"][0])}
    runj = ckpt.parent / "run.json"
    if runj.exists():
        it = str(int(ckpt.stem.split("_")[1]))
        block = seg["name"].split("_")[1]
        key = it if (block == _j(runj)["block"]) else f"{block}:{it}"
        npz = ckpt.parent / (f"eval_{int(it):04d}_central.npz" if key == it else f"eval_{block}_{int(it):04d}_central.npz")
        if npz.exists():
            with np.load(npz) as z:            # window-study evals: one curve per segment; t136 cont: seg__equity_after
                cur = z[seg["name"]] if seg["name"] in z.files else z[f"{seg['name']}__equity_after"]
            mine = S["equity_after"].astype(cur.dtype)           # stored as float32 (window study) or float64
            res["stored_eval_curve_window_equal"] = bool(np.array_equal(cur[w0:w0 + n], mine))
    res["passed"] = all(v for k, v in res.items() if k.endswith("_equal"))
    _jw(res, rdir / "verify.json")
    return res


# ================================================================================================ server
class Jobs:
    def __init__(self):
        self.lock = threading.Lock()
        self.jobs: dict[str, dict] = {}
        self.gpu = threading.Lock()

    def start(self, ckpt: str, start: str, end: str, mode: str) -> str:
        jid = hashlib.sha256(json.dumps([ckpt, start, end, mode]).encode()).hexdigest()[:12]
        if (ROOT / jid / "meta.json").exists():
            with self.lock:
                self.jobs[jid] = {"state": "done", "progress": 1.0}
            return jid
        with self.lock:
            if jid in self.jobs and self.jobs[jid]["state"] == "running":
                return jid
            self.jobs[jid] = {"state": "running", "progress": 0.0}

        def work():
            try:
                with self.gpu:
                    replay(ckpt_path(ckpt), start, end, mode, ROOT / jid,
                           progress=lambda f: self.jobs[jid].update(progress=f))
                self.jobs[jid].update(state="done", progress=1.0)
            except Exception as e:      # shown in the page
                import traceback
                self.jobs[jid].update(state="error", error=f"{e}\n{traceback.format_exc()[-1500:]}")

        threading.Thread(target=work, daemon=True).start()
        return jid


def _clean(o):
    if isinstance(o, float):
        return None if not math.isfinite(o) else o
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    return o


def _np(x):
    a = np.asarray(x)
    if a.dtype.kind == "f":
        a = np.where(np.isfinite(a), a, np.nan).astype(np.float64)
        return [None if math.isnan(v) else float(f"{v:.9g}") for v in a.reshape(-1)] if a.ndim == 1 else \
            [[None if math.isnan(v) else float(f"{v:.6g}") for v in r] for r in a]
    return a.tolist()


def serve(port: int = 8765) -> None:
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from urllib.parse import parse_qs, urlparse
    import plotly
    jobs = Jobs()
    from . import replay_live as LV
    live = LV.Sessions()
    plotly_js = Path(plotly.__file__).parent / "package_data" / "plotly.min.js"
    from . import hpo_v2 as V2
    cfg0 = V2.cfg()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code: int, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, o, code=200):
            self._send(code, json.dumps(_clean(o), separators=(",", ":"), allow_nan=False, default=str).encode(),
                       "application/json")

        def do_GET(self):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            p = u.path
            try:
                if p in ("/", "/index.html"):
                    return self._send(200, (ASSETS / "index.html").read_bytes(), "text/html; charset=utf-8")
                if p == "/favicon.ico":
                    return self._send(204, b"", "image/x-icon")
                if p == "/static/app.js":
                    return self._send(200, (ASSETS / "app.js").read_bytes(), "text/javascript; charset=utf-8")
                if p == "/static/plotly.min.js":
                    return self._send(200, plotly_js.read_bytes(), "text/javascript")
                if p == "/api/models":
                    return self._json({"models": LV.models(), "range": LV.data_range(), "horizons": LV.HORIZONS})
                if p.startswith("/api/live/"):
                    parts = p.split("/")
                    ss = live.s.get(parts[3])
                    if ss is None:
                        return self._json({"error": "sesja wygasła lub nie istnieje"}, 404)
                    if parts[4] == "status":
                        return self._json({"state": ss.state, "progress": ss.progress, "error": ss.error,
                                           "meta": ss.meta if ss.state == "ready" else None})
                    if parts[4] == "next":
                        return self._json(ss.step(max(1, min(500, int(q.get("n", 10))))))
                    if parts[4] == "book":
                        rid = ss.save()
                        html = book_detail(ROOT / rid, int(q["i"]))
                        return self._json({"url": f"/api/r/{rid}/bookhtml/{html.parent.name}", "replay": rid})
                    if parts[4] == "save":
                        return self._json({"replay": ss.save()})
                    return self._json({"error": "unknown"}, 404)
                if p == "/api/checkpoints":
                    return self._json({"checkpoints": checkpoints(), "periods": periods(cfg0)})
                if p == "/api/replays":
                    out = []
                    for d in sorted(ROOT.glob("*/meta.json"), key=lambda x: x.stat().st_mtime, reverse=True):
                        m = _j(d)
                        out.append({"id": d.parent.name, "ckpt": m["ckpt"], "start": m["start"], "end": m["end"],
                                    "mode": m["mode"], "steps": m["steps"]})
                    return self._json({"replays": out})
                if p.startswith("/api/job/"):
                    return self._json(jobs.jobs.get(p.split("/")[-1], {"state": "unknown"}))
                if p.startswith("/api/r/"):
                    parts = p.split("/")
                    rid, what = parts[3], parts[4]
                    rdir = ROOT / rid
                    if not (rdir / "meta.json").exists() or "/" in rid or ".." in rid:
                        return self._json({"error": "no such replay"}, 404)
                    return self._replay(rdir, what, q, parts)
                return self._json({"error": "not found"}, 404)
            except Exception as e:
                import traceback
                return self._json({"error": f"{e}", "trace": traceback.format_exc()[-2000:]}, 500)

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(n) or b"{}")
            if self.path == "/api/live":
                try:
                    return self._json({"sid": live.start(body["model"], body["t0"], int(body["days"]))})
                except Exception as e:
                    return self._json({"error": str(e)}, 400)
            if self.path == "/api/replay":
                try:
                    jid = jobs.start(body["ckpt"], body["start"], body["end"], body["mode"])
                    return self._json({"id": jid})
                except Exception as e:
                    return self._json({"error": str(e)}, 400)
            return self._json({"error": "not found"}, 404)

        def _replay(self, rdir: Path, what: str, q: dict, parts):
            meta = _j(rdir / "meta.json")
            if what == "meta":
                v = dict(meta)
                if "nets" not in v and "ppo_study" in v["study_params"]:
                    from . import ppo_view as PV
                    v["nets"] = PV.nets_spec(v["layers"], v["cont_spec"])
                if "nets" not in v:
                    keys = {x["key"] for x in v["layers"]}
                    v["nets"] = LV.net_spec(v, has_t136="t136.input" in keys,
                                            t136_used=v["study_params"].get("extra_input") == "t136_last_block_87")
                if (rdir / "verify.json").exists():
                    v["verify"] = _j(rdir / "verify.json")
                return self._json(v)
            if what == "overview":
                with np.load(rdir / "steps.npz") as z:
                    S = {k: z[k] for k in z.files}
                eq0 = meta["equity0_usd"]
                pos_btc = S["pos_after"] / 1e5
                ov = {"t": _np((S["t_before"] // 1_000_000).astype(np.int64)), "open": _np(S["c_open"]),
                      "high": _np(S["c_high"]), "low": _np(S["c_low"]), "close": _np(S["c_close"]),
                      "volume": _np(S["c_volume"]), "mark": _np(S["mark_after"]), "mark_before": _np(S["mark_before"]),
                      "equity": _np(S["equity_after"]), "exposure": _np(pos_btc * S["mark_after"] / np.maximum(S["equity_after"], 1e-9)),
                      "pos_btc": _np(pos_btc), "pnl": _np(S["equity_after"] - eq0),
                      "fees_cum": _np(np.cumsum(S["fees"])), "funding_cum": _np(np.cumsum(S["funding"])),
                      "reward": _np(S["equity_after"] - S["equity_before"]), "sl": _np(S["sl_px_end"]),
                      "tp": _np(S["tp_px_end"]), "lev": _np(S["lev_after"]), "value": _np(S["values"]),
                      "kind": _np(S["actions"][:, 0].astype(np.int64)), "n_fills": _np(S["n_fills"]),
                      "act_status": _np(S["act_status"]),
                      "active": _np(((S["actions"][:, 0] != 0) | (S["actions"][:, 2] != 0) | (S["actions"][:, 3] != 0)
                                     | S["lev_changed"].astype(bool)).astype(np.int64))}
                return self._json(ov)
            if what == "events":
                import polars as pl
                ev = pl.read_parquet(rdir / "events.parquet")
                with np.load(rdir / "steps.npz") as z:
                    tb, ta = z["t_before"], z["t_after"]
                ev = ev.filter((pl.col("t") >= int(tb[0])) & (pl.col("t") < int(ta[-1])))
                step = np.searchsorted(tb, ev["t"].to_numpy(), side="right") - 1
                return self._json({"t_ms": (ev["t"].to_numpy() // 1_000_000).astype(np.int64).tolist(),
                                   "kind": _np(ev["kind"].to_numpy()),
                                   "side": _np(ev["side"].to_numpy()), "px": _np(ev["px"].to_numpy() / 10.0),
                                   "sz": _np(ev["sz"].to_numpy() / 1e5), "fee": _np(ev["fee"].to_numpy()),
                                   "code": _np(ev["code"].to_numpy()), "fill_kind": _np(ev["fill_kind"].to_numpy()),
                                   "step": _np(step), "oid": _np(ev["oid"].to_numpy())})
            if what == "step":
                i = int(q["i"])
                with np.load(rdir / "steps.npz") as z:
                    S = {k: z[k][i] for k in z.files if z[k].ndim >= 1 and len(z[k]) == meta["steps"]
                         and not k.startswith("c_")}
                d = {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in S.items()}
                d["desc"] = describe_step(meta, {"actions": np.asarray([S["actions"]])}, 0)
                if meta["action_mode"] == "continuous":
                    d["engine_values"] = {k: v[0].item() for k, v in
                                          CA.values(S["actions"][None, :].astype(np.float32), meta["cont_spec"]).items()}
                c, j = divmod(i, meta["chunk"])
                with np.load(rdir / "act" / f"c{c:04d}.npz") as z:
                    key = "actor__input"
                    d["input"] = _np(z[key][j].astype(np.float32)) if key in z.files else None
                return self._json(d)
            if what == "act":
                layer = q["layer"].replace(".", "__")
                a, b = int(q["from"]), int(q["to"])
                a, b = max(0, a), min(meta["steps"], b)
                rows = []
                for c in range(a // meta["chunk"], (b - 1) // meta["chunk"] + 1):
                    with np.load(rdir / "act" / f"c{c:04d}.npz") as z:
                        x = z[layer]
                    s0 = c * meta["chunk"]
                    rows.append(x[max(a - s0, 0):min(b - s0, len(x))])
                X = np.concatenate(rows).astype(np.float32)
                return self._json({"from": a, "to": a + len(X), "z": _np(X.T)})
            if what == "actstep":                    # every recorded layer at one decision
                i = int(q["i"])
                c, j = divmod(i, meta["chunk"])
                with np.load(rdir / "act" / f"c{c:04d}.npz") as z:
                    return self._json({k.replace("__", "."): _np(z[k][j].astype(np.float32)) for k in z.files})
            if what == "book":
                html = book_detail(rdir, int(q["i"]))
                return self._json({"url": f"/api/r/{rdir.name}/bookhtml/{html.parent.name}"})
            if what == "bookhtml":
                return self._send(200, (rdir / "book" / parts[5] / "book.html").read_bytes(), "text/html; charset=utf-8")
            return self._json({"error": "unknown"}, 404)

    srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    print(json.dumps({"serving": f"http://127.0.0.1:{port}/", "root": str(ROOT)}), flush=True)
    srv.serve_forever()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m trilevel_v1.rl.replay_view")
    ap.add_argument("cmd", choices=["serve", "run", "verify"])
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--ckpt")
    ap.add_argument("--start")
    ap.add_argument("--end")
    ap.add_argument("--mode", default="fresh", choices=["fresh", "slice"])
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    if a.cmd == "serve":
        serve(a.port)
    elif a.cmd == "run":
        cid = Path(a.ckpt)
        d = replay(cid, a.start, a.end, a.mode, Path(a.out) if a.out else None)
        print(json.dumps({"replay": str(d)}))
    else:
        print(json.dumps(verify(Path(a.ckpt), a.start, a.end, Path(a.out) if a.out else ROOT / "verify"), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
