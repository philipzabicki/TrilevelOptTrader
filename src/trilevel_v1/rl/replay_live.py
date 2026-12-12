"""Live inference of a trained PPO checkpoint from any moment of the development data (replay view, live mode).

A session = one fresh account (equity0 = 100 USDC) started at a chosen minute t0 and stepped decision by decision
on request (the browser asks for the next decisions while it plays; pause = no computation). Each step is the
standard evaluation step of hpo_eval.run_segment (same environment config, observation, deterministic action
choice, engine call); the network activations come from forward hooks on the same actor forward that chooses the
action, V(s) from a separate critic forward. Market data: a fragment [day(t0) - 1 h, day(t0) + horizon) built on
demand from the parsed daily history (as the evaluation fragments: seed book of up to 30 days), cached under
data/rl/fragments/live_*; the horizon is capped at the holdout start (2026-08-01, closed).
"""
from __future__ import annotations

import datetime as dt
import glob
import hashlib
import json
import threading
import time
from pathlib import Path

import numpy as np

from . import cont_action as CA
from . import data as rldata
from . import hpo_data as HD
from . import replay_view as RV

HOLDOUT = RV.HOLDOUT
HORIZONS = (1, 3, 7, 14, 31)


# ================================================================================================= models
STUDIES = [
    {"key": "t136_ppo_cont_v1", "glob": "t136_ppo_cont_v1/runs/*/*/ckpt_*.pt", "actions": "akcje ciągłe",
     "name": "Pilot t136 na akcjach ciągłych (2026-12-03)"},
    {"key": "t136_ppo_pilot_v1", "glob": "t136_ppo_pilot_v1/runs/*/*/ckpt_*.pt", "actions": "siatka akcji",
     "name": "Pierwszy pilot t136 (siatka akcji)"},
    {"key": "arch_study_v1", "glob": "arch_study_v1/ppo/runs/s00/*/ckpt_*.pt", "actions": "siatka akcji",
     "name": "Agent bazowy s00 z badania architektur (siatka akcji, bez t136)"},
]
BLOCK_PL = {"feb": "luty 2026", "apr": "kwiecień 2026", "jul": "lipiec 2026"}


FINAL_IT = 98


PPO_STUDY = "ppo_study_v1"
PPO_FINAL = 6021120


def study_models() -> list[dict]:
    """Finalists of the PPO study (configs/rl_ppo_study_v1.json), ranked by the mean July PnL of seeds 37 / 38 / 39,
    each seed's checkpoint at the full budget. July lies inside their training range."""
    base = rldata.RL_ROOT / "runs"
    fin = Path(__file__).resolve().parents[3] / "reports" / "rl_ppo_study_v1" / "finalists.json"
    if not fin.exists():
        return []
    from . import ppo_data as D
    out = []
    for rank, f in enumerate(RV._j(fin)["finalists"], 1):
        for seed, r in sorted(f["per_seed"].items()):
            p = base / PPO_STUDY / "runs" / f["trial"] / f"s{seed}" / f"ckpt_{PPO_FINAL}.pt"
            if not p.exists():
                continue
            label = (f"{rank}. {f['trial']} (średnio {f['mean_pnl_usd']:+.2f} USD) · ziarno {seed} · "
                     f"lipiec {r['pnl_usd']:+.2f}")
            out.append({"id": p.relative_to(base).as_posix(), "study": "Badanie PPO v1 — finaliści (2026-12-05)",
                        "study_key": PPO_STUDY, "actions": "akcje ciągłe, likwidacja taker_backstop_v1",
                        "version": f["trial"], "seed": int(seed), "iteration": PPO_FINAL, "stage": "6 021 120 decyzji",
                        "label": label, "rank": rank, "train_from": D.TRAIN_START[:10], "train_to": "2026-08-01",
                        "result": {"block": "lipiec 2026", "pnl_usd": r["pnl_usd"], "fees_usd": r["fees_usd"],
                                   "note": "w okresie treningu, nie poza nim"},
                        "eval_block": "lipiec 2026"})
    return out


def models(final_only: bool = True) -> list[dict]:
    """Trained models (the final checkpoint of each training); final_only=False adds the intermediate ones."""
    from . import hpo_v2 as V2
    cfg = V2.cfg()
    base = rldata.RL_ROOT / "runs"
    out = study_models()
    for st in STUDIES:
        for p in sorted(base.glob(st["glob"])):
            block, seed = p.parent.name.split("_s")
            it = int(p.stem.split("_")[1])
            if final_only and it != FINAL_IT:
                continue
            if st["key"].startswith("t136"):
                v = p.parent.parent.name
                version = "z sygnałami t136" if v == "B" else "bez sygnałów t136"
            else:
                version = "bez sygnałów t136"
            s0, s1 = HD.scaler_range(cfg, block)
            stage = "po pełnym treningu" if it == 98 else "po połowie treningu" if it == 49 else f"po {it} z 98 iteracji"
            res = None
            rj = p.parent / "run.json"
            if rj.exists():
                e = RV._j(rj).get("evals", {}).get(str(it))
                if e:
                    res = {"block": BLOCK_PL.get(block, block), "pnl_usd": e["pnl_usd"],
                           "fees_usd": sum(s["fees_usd"] for s in e["segments"])}
            label = f"{version} · ziarno losowe {seed}" + ("" if it == FINAL_IT else f" · {stage} ({it} it.)")
            out.append({"id": p.relative_to(base).as_posix(), "study": st["name"], "study_key": st["key"],
                        "actions": st["actions"], "version": version, "seed": int(seed), "iteration": it,
                        "stage": stage, "label": label,
                        "train_from": s0.strftime("%Y-%m-%d"), "train_to": s1.strftime("%Y-%m-%d"), "result": res,
                        "eval_block": BLOCK_PL.get(block, block)})
    return out


def data_range() -> dict:
    days = sorted(Path(p).stem for p in glob.glob(str(rldata.RL_ROOT / "history" / "l2book_daily" / "*.npz")))
    first = dt.datetime.strptime(days[0], "%Y%m%d").replace(tzinfo=dt.timezone.utc) + dt.timedelta(days=1)
    last = dt.datetime.strptime(days[-1], "%Y%m%d").replace(tzinfo=dt.timezone.utc) + dt.timedelta(days=1)
    return {"from": first.strftime("%Y-%m-%dT%H:%M"), "to": HOLDOUT.strftime("%Y-%m-%dT%H:%M"),
            "data_to": last.strftime("%Y-%m-%dT%H:%M"),
            "note": "dane od pierwszego dnia historii arkusza (+1 dzień na stan arkusza i cechy) do początku "
                    "holdoutu 2026-08-01 (zamknięty)"}


# ============================================================================================== fragments
_frag_lock = threading.Lock()


def live_fragment(t0: dt.datetime, days: int) -> tuple[str, dt.datetime]:
    d0 = t0.replace(hour=0, minute=0, second=0, microsecond=0)
    end = min(d0 + dt.timedelta(days=days), HOLDOUT)
    name = f"live_{d0:%Y%m%d}_{end:%Y%m%d}"
    d = rldata.RL_ROOT / "fragments" / name
    with _frag_lock:
        if not (d / "meta.json").exists():
            p = rldata.build_fragment(d0 - dt.timedelta(hours=1), end, name, daily=True, fund_start=d0,
                                      seed_book_days=30)
            m = json.loads((p / "meta.json").read_text(encoding="utf-8"))
            m["t_end_ns"] = int(end.timestamp()) * HD.NS
            m["segment"] = [d0.strftime("%Y-%m-%dT%H:%M"), end.strftime("%Y-%m-%dT%H:%M")]
            m["seed_book_days"] = 30
            (p / "meta.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
    return name, end


# ================================================================================================ session
_policy_cache: dict = {}


def _policy(path: Path, device):
    key = str(path)
    if key not in _policy_cache:
        _policy_cache.clear()
        import torch
        torch.cuda.empty_cache()
        _policy_cache[key] = (_study_policy(path, device) if PPO_STUDY in path.parts
                              else RV.load_policy(path, device))
    return _policy_cache[key]


def _study_policy(path: Path, device):
    """(actor, critic, info) of a PPO-study checkpoint: ppo_nets actor / critic on the study's t136 signal table."""
    import torch
    from . import ppo_data as D
    from . import ppo_nets as PN
    st = torch.load(path, map_location="cpu", weights_only=False)
    seed = int(st["seed"])
    rows = D.Rows()
    Z, tinfo = D.signal_table(seed, rows)
    tab = PN.SignalTable(torch.from_numpy(Z).to(device))
    actor, critic, _ = PN.build(st["P"]["actor"], st["P"]["critic"], tab.F, st["cont_spec"], tab, device)
    actor.load_state_dict(st["actor"])
    critic.load_state_dict(st["critic"])
    actor.eval()
    critic.eval()

    class _FS:
        F = 0
        meta = {}
    info = {"st": {"params": {"extra_input": "t136_last_block_87", "ppo_study": st["P"]}, "block": "jul", "seed": seed},
            "table": tinfo, "fs": _FS(), "rows": rows, "Z": Z, "ppo_study": True,
            "input_names": [f"t136_{i}" for i in range(87)] + list(st["account_names"])}
    return actor, critic, info


def _f(x, n=6):
    x = float(x)
    return None if not np.isfinite(x) else float(f"{x:.{n}g}")


class LiveSession:
    def __init__(self, sid: str, model_id: str, t0: str, days: int):
        self.sid, self.model_id, self.t0s, self.days = sid, model_id, t0, int(days)
        self.state, self.progress, self.error, self.meta = "building", 0.0, None, None
        self.lock = threading.Lock()
        threading.Thread(target=self._build, daemon=True).start()

    # ---------------------------------------------------------------------------------------------- build
    def _build(self):
        try:
            import torch
            import hlsim
            from . import env as E
            from . import hpo_eval as EV
            from .hpo_train import Obs
            t0 = RV.utc(self.t0s).replace(second=0, microsecond=0)
            rng = data_range()
            if not (RV.utc(rng["from"]) <= t0 < HOLDOUT - dt.timedelta(hours=1)):
                raise ValueError(f"moment poza zakresem danych {rng['from']} … {rng['to']} (bez ostatniej godziny)")
            self.progress = 0.05
            frag, end = live_fragment(t0, self.days)
            self.progress = 0.6
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            ckpt = RV.ckpt_path(self.model_id)
            actor, critic, info = _policy(ckpt, dev)
            self.progress = 0.85
            self.study = bool(info.get("ppo_study"))
            fs = info["rows"] if self.study else info["fs"]
            seg = {"name": frag, "start": t0.strftime("%Y-%m-%dT%H:%M"), "end": end.strftime("%Y-%m-%dT%H:%M"),
                   "days": (end - t0).total_seconds() / 86400.0}
            if self.study:                      # the study's environment (liquidation model, whole-range episode)
                from . import ppo_data as D
                from . import ppo_eval as PE
                env_cfg = PE.seg_env(D.env_cfg(), seg)
            else:
                env_cfg = EV.segment_env_cfg(cfg := info["cfg"], seg, "central")
            self.cont = CA.is_continuous(env_cfg)
            self.sp = CA.spec(env_cfg) if self.cont else None
            market, mmeta = E.make_market(frag)
            self.core = hlsim.HlEnv(market, env_cfg, 1, 4, [0])
            self.core.set_trace_window(0, 0, 0)
            self.obs = Obs(env_cfg, fs, dev)
            self.o = self.core.reset_at([int(t0.timestamp()) * HD.NS])
            arr, _ = rldata.load_fragment(frag)
            self.tr_t, self.tr_px, self.tr_sz = arr["tr_t"], arr["tr_px"] / 10.0, arr["tr_sz"] / 1e5
            self.actor, self.critic, self.info, self.env_cfg, self.seg, self.mmeta = actor, critic, info, env_cfg, seg, mmeta
            if self.study:
                from . import ppo_nets as PN
                from . import ppo_view as PV
                self.rec = PV.Recorder({"actor": next(m for m in actor.modules() if isinstance(m, PN.Net)),
                                        "critic": next(m for m in critic.modules() if isinstance(m, PN.Net))})
                self.t136 = None                 # the study's own standardisation of the signals (no pilot check)
            else:
                self.rec = RV.Recorder(actor, critic)
                self.t136 = T136.get(int(st_seed(info)), dev) if info["st"]["params"].get("extra_input") else None
            self.n_steps = int(round(env_cfg["episode_len_ms"] / env_cfg["decision_interval_ms"]))
            self.k, self.ev_seen, self.done, self.sent = 0, 0, False, 0
            self.steps = {f: [] for f in RV.STEP_KEEP}
            self.acts, self.values, self.logp, self.betas, self.idx = [], [], [], [], []
            self.probs = {"order": [], "lev": [], "sl": [], "tp": []}
            self.meta_n_market = 0 if self.study else int(fs.fs.F if hasattr(fs, "fs") else fs.F)
            self.variant_b = info["st"]["params"].get("extra_input") == "t136_last_block_87"
            self.t136_diff = []
            self.layer_rows: dict[str, list] = {}
            self.candles = {k: [] for k in ("open", "high", "low", "close", "volume")}
            st = info["st"]
            m = next(x for x in models(final_only=False) if x["id"] == self.model_id)
            self.meta = {"sid": self.sid, "model": m, "t0": seg["start"], "end": seg["end"], "steps_max": self.n_steps,
                         "fragment": frag, "action_mode": "continuous" if self.cont else "discrete",
                         "cont_spec": self.sp,
                         "grid": None if self.cont else {k: env_cfg[k] for k in ("size_fracs", "leverages", "sl_bps", "tp_bps")},
                         "delays_ms": {"obs_delay": env_cfg["obs_delay_ms"], "action_latency": env_cfg["action_latency_ms"],
                                       "decision_interval": env_cfg["decision_interval_ms"]},
                         "equity0_usd": env_cfg["equity0_usd"], "input_names": info["input_names"],
                         "n_market": self.meta_n_market,
                         "n_t136": 87 if st["params"].get("extra_input") else 0,
                         "layers": None, "reject_names": RV.REJECT, "status_names": RV.STATUS,
                         "in_training_period": m["train_from"] <= seg["start"][:10] < m["train_to"]}
            self.step(1, warm=True)             # first decision: layer list and sizes
            self.meta["layers"] = [{**L, "units": len(self.layer_rows[L["key"]][0])} for L in self.rec.layers
                                   if L["key"] in self.layer_rows]
            if self.study:
                from . import ppo_view as PV
                self.meta["nets"] = PV.nets_spec(self.meta["layers"], self.sp)
                self.meta["liquidation_model"] = env_cfg["liquidation_model"]
            else:
                self.meta["nets"] = net_spec(self.meta, has_t136=self.t136 is not None, t136_used=self.variant_b)
            self.state, self.progress = "ready", 1.0
        except Exception as e:
            import traceback
            self.state, self.error = "error", f"{e}\n{traceback.format_exc()[-1500:]}"

    # ----------------------------------------------------------------------------------------------- step
    def step(self, n: int, warm: bool = False) -> dict:
        import torch
        from torchrl.envs.utils import ExplorationType, set_exploration_type
        with self.lock:
            heads = ("logits", "lev_logits", "sl_logits", "tp_logits")
            masks = ("action_mask", "lev_mask", "sl_mask", "tp_mask")
            for _ in range(n):
                if self.done or self.k >= self.n_steps:
                    self.done = True
                    break
                td = self.obs.td(self.o)
                with torch.no_grad(), set_exploration_type(ExplorationType.DETERMINISTIC):
                    self.rec.cur = {}
                    ao = self.actor(td[0:1].clone(False))      # the forward that chooses the action
                    a = ao["action"].float().cpu().numpy()[0] if self.cont else ao["action"].cpu().numpy()[0]
                    v = self.critic(td[0:1].select("feat_idx", "account").clone(False))["state_value"]
                self.values.append(float(v.reshape(-1)[0]))
                lk = "sample_log_prob" if "sample_log_prob" in ao.keys() else "action_log_prob"
                self.logp.append(float(ao[lk].reshape(-1)[0]) if lk in ao.keys() else float("nan"))
                for h, hk, mk in zip(("order", "lev", "sl", "tp"), heads, masks):
                    self.probs[h].append(RV._masked_probs(ao[hk], ao[mk].bool()))
                if self.cont:
                    bp = [CA.beta_params(ao[h]) for h in ("size_ab", "slv_ab", "tpv_ab")]
                    self.betas.append([float(x.reshape(-1)[0]) for pair in bp for x in pair])
                self.idx.append(int(td["feat_idx"][0]))
                if self.study:
                    x_in = np.concatenate([self.info["Z"][int(td["feat_idx"][0])],
                                           td["account"][0].cpu().numpy()]).astype(np.float32)
                    self.rec.cur["actor.input"] = x_in
                    self.rec.cur["critic.input"] = x_in
                if self.t136 is not None:
                    self.rec.cur.update(self.t136.forward(int(td["feat_idx"][0])))
                    got = self.rec.cur["t136.block4"]
                    inp = self.rec.cur["actor.input"][self.meta_n_market:self.meta_n_market + 87]
                    self.t136_diff.append(float(np.abs(got - inp).max()) if self.variant_b else float("nan"))
                for key, arr in self.rec.cur.items():
                    self.layer_rows.setdefault(key, []).append(arr.astype(np.float16))
                act = a[None, :].astype(np.float32 if self.cont else np.int64)
                self.o = CA.engine_step(self.core, act, self.env_cfg)
                self.acts.append(act[0])
                for f in RV.STEP_KEEP:
                    self.steps[f].append(np.asarray(self.o[f])[0].item())
                tb = int(self.steps["t_before"][-1])
                lo, hi = np.searchsorted(self.tr_t, [tb, tb + 60 * HD.NS], side="left")
                if hi > lo:
                    p = self.tr_px[lo:hi]
                    c = (p[0], p.max(), p.min(), p[-1], float(self.tr_sz[lo:hi].sum()))
                else:
                    c = (np.nan, np.nan, np.nan, np.nan, 0.0)
                for kk, vv in zip(("open", "high", "low", "close", "volume"), c):
                    self.candles[kk].append(vv)
                self.k += 1
                if bool(np.asarray(self.o["terminated"])[0]) or bool(np.asarray(self.o["truncated"])[0]):
                    self.done = True
                    break
            if warm:
                return {}
            first, self.sent = self.sent, self.k        # everything not sent yet (incl. the first decision)
            return self._payload(first, self.k)

    def _payload(self, a: int, b: int) -> dict:
        S = {k: np.asarray(v[a:b]) for k, v in self.steps.items()}
        A = np.asarray(self.acts[a:b])
        eq0 = self.env_cfg["equity0_usd"]
        fees_prev = float(np.sum(self.steps["fees"][:a]))
        fund_prev = float(np.sum(self.steps["funding"][:a]))
        rows = {"t": (S["t_before"] // 1_000_000).astype(np.int64).tolist()}
        for k in ("open", "high", "low", "close", "volume"):
            rows[k] = [_f(x, 8) for x in self.candles[k][a:b]]
        pos_btc = S["pos_after"] / 1e5
        rows.update({"mark": [_f(x, 8) for x in S["mark_after"]], "equity": [_f(x, 9) for x in S["equity_after"]],
                     "exposure": [_f(x) for x in pos_btc * S["mark_after"] / np.maximum(S["equity_after"], 1e-9)],
                     "pos_btc": [_f(x) for x in pos_btc], "pnl": [_f(x, 9) for x in S["equity_after"] - eq0],
                     "fees_cum": [_f(x) for x in fees_prev + np.cumsum(S["fees"])],
                     "funding_cum": [_f(x) for x in fund_prev + np.cumsum(S["funding"])],
                     "reward": [_f(x) for x in S["equity_after"] - S["equity_before"]],
                     "sl": [_f(x, 8) for x in S["sl_px_end"]], "tp": [_f(x, 8) for x in S["tp_px_end"]],
                     "lev": S["lev_after"].astype(int).tolist(), "value": [_f(x) for x in self.values[a:b]],
                     "kind": A[:, 0].astype(int).tolist() if len(A) else [],
                     "n_fills": S["n_fills"].astype(int).tolist(), "act_status": S["act_status"].astype(int).tolist(),
                     "active": (((A[:, 0] != 0) | (A[:, 2] != 0) | (A[:, 3] != 0) | S["lev_changed"].astype(bool))
                                .astype(int).tolist() if len(A) else [])})
        details = []
        for j in range(b - a):
            i = a + j
            d = {k: (v[j].item() if hasattr(v[j], "item") else v[j]) for k, v in S.items()}
            d.update({"actions": [float(x) for x in A[j]], "values": self.values[i], "logp": self.logp[i],
                      "p_order": self.probs["order"][i].tolist(), "p_lev": self.probs["lev"][i].tolist(),
                      "p_sl": self.probs["sl"][i].tolist(), "p_tp": self.probs["tp"][i].tolist(),
                      "betas": self.betas[i] if self.cont else [], "feat_idx": self.idx[i],
                      "t136_vs_agent_input_max_abs": self.t136_diff[i] if self.t136_diff else None})
            mm = {"action_mode": "continuous" if self.cont else "discrete", "cont_spec": self.sp,
                  "grid": self.meta["grid"] if self.meta else None}
            d["desc"] = RV.describe_step(mm, {"actions": A[j:j + 1]}, 0)
            if self.cont:
                d["engine_values"] = {k: v[0].item() for k, v in CA.values(A[j:j + 1].astype(np.float32), self.sp).items()}
            details.append(d)
        acts = {k: [[_f(x, 4) for x in r] for r in v[a:b]] for k, v in self.layer_rows.items()}
        tr = self.core.trace(0)
        e_k = np.asarray(tr["e_kind"])
        new = slice(self.ev_seen, len(e_k))
        self.ev_seen = len(e_k)
        t_dec = np.asarray(self.steps["t_before"], np.int64)
        et = np.asarray(tr["e_t"])[new]
        ev = {"t_ms": (et // 1_000_000).astype(np.int64).tolist(), "kind": e_k[new].astype(int).tolist(),
              "side": np.asarray(tr["e_side"])[new].astype(int).tolist(),
              "px": (np.asarray(tr["e_px"])[new] / 10.0).tolist(), "sz": (np.asarray(tr["e_sz"])[new] / 1e5).tolist(),
              "fee": np.asarray(tr["e_fee"])[new].tolist(), "code": np.asarray(tr["e_code"])[new].astype(int).tolist(),
              "fill_kind": np.asarray(tr["e_fill_kind"])[new].astype(int).tolist(),
              "step": (np.searchsorted(t_dec, et, side="right") - 1).astype(int).tolist()}
        return {"from": a, "to": b, "done": self.done, "rows": RV._clean(rows), "details": RV._clean(details),
                "acts": acts, "events": RV._clean(ev)}

    # ----------------------------------------------------------------------------------------------- save
    def save(self) -> str:
        """Write the session in the stored-replay format (listable, order-book detail)."""
        with self.lock:
            rid = f"live_{self.sid}"
            out = RV.ROOT / rid
            out.mkdir(parents=True, exist_ok=True)
            buf = {}
            for c in range(0, self.k, RV.CHUNK):
                buf = {k: v[c:c + RV.CHUNK] for k, v in self.layer_rows.items()}
                RV._flush(out, {k: list(v) for k, v in buf.items()}, c // RV.CHUNK)
            run_seg = dict(self.seg)
            RV._write(out, self.info, RV.ckpt_path(self.model_id), self.seg["start"],
                      dt.datetime.fromtimestamp(int(self.steps["t_after"][-1]) / 1e9, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M"),
                      "fresh", self.seg, run_seg, self.env_cfg, self.sp, 0, self.k, self.steps, self.acts, self.probs,
                      self.values, self.logp, self.betas, self.idx, self.core.trace(0), None, self.mmeta,
                      self.rec.layers + [{"key": k, "net": "t136", "module": k[5:], "type": "t136"}
                                         for k in self.layer_rows if k.startswith("t136.")],
                      self.k, np.asarray(self.acts))
            return rid


def st_seed(info) -> int:
    return int(info["st"]["seed"])


class T136Net:
    """Frozen t136 of a seed (rl_tcn_oracle_v3, the checkpoint the pilots used) with forward hooks: the activations of
    one decision row r (window rows r-1, r, the row the agent's observation uses)."""

    def __init__(self, seed: int, device):
        import torch
        from trilevel_v1.students.market_only import prep
        from . import t136_ppo as T
        fs, n = T.features_dev()
        st = RV._j(T.T136_RUN / "scalers" / f"{T.T136_BLOCK}.json")
        pp = prep.from_json(st)
        self.n = n
        self.Z = torch.from_numpy(T.t136_Z(fs, n, pp)).to(device)
        self.model, _, _ = T.load_t136(seed, str(device))
        self.dev, self.T = device, T
        self.cur: dict = {}
        for k, b in enumerate(self.model.blocks):
            b.register_forward_hook(lambda m, a, o, k=k: self.cur.__setitem__(f"t136.block{k + 1}", o[0, :, -1]))
        self.model.head[1].register_forward_hook(lambda m, a, o: self.cur.__setitem__("t136.head_hidden", o[0]))

    def forward(self, r: int) -> dict:
        import torch
        if r < 1 or r >= self.n:
            return {}
        with self.T.t136_numerics(), torch.no_grad():
            x = self.Z[torch.tensor([r - 1, r], device=self.Z.device)].reshape(1, -1)
            self.cur = {}
            z, h = self.model.tcn(x)
            logits = self.model.head(h[:, :, -1])
            out = {"t136.input": x[0, -self.Z.shape[1]:], "t136.proj": z[0, -1, :]}
            out.update(self.cur)
            out["t136.prob"] = torch.softmax(logits.double(), -1)[0].float()
        return {k: v.float().cpu().numpy().astype(np.float32) for k, v in out.items()}


class _T136Cache:
    def __init__(self):
        self.c: dict = {}

    def get(self, seed: int, device) -> T136Net:
        if seed not in self.c:
            self.c.clear()
            self.c[seed] = T136Net(seed, device)
        return self.c[seed]


T136 = _T136Cache()


def net_spec(meta: dict, has_t136: bool, t136_used: bool) -> list[dict]:
    """Networks drawn as blocks of neurons (left to right): t136 signals, actor, critic. Linear layers followed by an
    activation are shown after the activation; the actor output layer is split into its action elements."""
    L = {x["key"]: x for x in meta["layers"]}
    nm, nt = meta["n_market"], meta["n_t136"]
    out = []
    if has_t136:
        t = [{"key": "t136.input", "title": "wejście: cechy rynku", "units": 354, "scale": "z"},
             {"key": "t136.proj", "title": "projekcja", "units": 87}]
        t += [{"key": f"t136.block{k}", "title": f"blok {k}" + (" = sygnały" if k == 4 else ""),
               "units": 87} for k in range(1, 5)]
        t += [{"key": "t136.head_hidden", "title": "głowica", "units": 58},
              {"key": "t136.prob", "title": "prognoza t136", "units": 3, "scale": "prob",
               "names": ["FLAT (z boku)", "LONG (wzrost)", "SHORT (spadek)"]}]
        out.append({"name": "Sieć sygnałów t136 (zamrożona)" + ("" if t136_used else " — ta wersja agenta jej NIE dostaje (zera)"),
                    "layers": t})
    for who, title in (("actor", "Aktor (wybiera akcję)"), ("critic", "Krytyk (ocena V(s))")):
        ks = [k for k in L if k.startswith(who + ".")]
        lay = []
        for i, k in enumerate(ks):
            x = L[k]
            nxt = L[ks[i + 1]] if i + 1 < len(ks) else None
            if x["type"] == "Linear" and nxt is not None and nxt["type"] in ("Tanh", "ReLU", "GELU", "SiLU"):
                continue                                   # shown after its activation
            if who == "critic" and x["type"] in ("Input",):
                continue                                   # same input as the actor
            d = {"key": k, "units": x["units"]}
            if x["type"] == "Input":
                d["title"] = "wejście: rynek" + (" + t136 (żółte)" if nt else "") + " + konto"
                d["segments"] = [[0, nm, "rynek"]] + ([[nm, nm + nt, "t136"]] if nt else []) + [[nm + nt, x["units"], "konto"]]
                d["scale"] = "z"
            elif x["type"] == "LayerNorm":
                d["title"] = "LayerNorm wejścia"
            elif nxt is None and who == "actor":
                d["title"] = "wyjście (akcje)"
                if meta.get("action_mode") == "continuous":
                    lm = meta["cont_spec"]["lev_max"]
                    d["segments"] = [[0, 4, "zlecenie"], [4, 4 + lm, "dźwignia"], [4 + lm, 7 + lm, "SL"],
                                     [7 + lm, 10 + lm, "TP"], [10 + lm, 16 + lm, "Beta"]]
            elif nxt is None:
                d["title"] = "V(s)"
            else:
                d["title"] = f"ukryta ({x['type']})"
            lay.append(d)
        out.append({"name": title, "layers": lay})
    return out


class Sessions:
    def __init__(self):
        self.s: dict[str, LiveSession] = {}

    def start(self, model_id: str, t0: str, days: int) -> str:
        for k in list(self.s):                      # one live session at a time (GPU / memory)
            try:
                self.s[k].rec.close()
            except Exception:
                pass
            del self.s[k]
        sid = hashlib.sha256(f"{model_id}|{t0}|{days}|{time.time()}".encode()).hexdigest()[:10]
        self.s[sid] = LiveSession(sid, model_id, t0, days)
        return sid


# ================================================================================================= verify
def verify_live(model_id: str, t0: str, days: int, n: int = 600) -> dict:
    """Live session (first n decisions) vs the ordinary evaluation (hpo_eval.run_segment, no hooks) of the same
    checkpoint on the same fragment and start: actions, equity, positions, fees and funding must be equal."""
    import torch
    from . import hpo_eval as EV
    s = LiveSession("verify", model_id, t0, days)
    while s.state == "building":
        time.sleep(0.5)
    if s.state != "ready":
        raise RuntimeError(s.error)
    s.step(n - 1)
    r = EV.run_segment(s.info["cfg"], s.seg, [s.actor], s.info["fs"], "central", 4,
                       torch.device("cuda" if torch.cuda.is_available() else "cpu"), record_actions=True)
    k = s.k
    A0 = r["actions"][0][:k].astype(np.float64)
    rec = {f: v[0][:k] for f, v in r["records"].items()}
    S = {f: np.asarray(v, np.float64) for f, v in s.steps.items()}
    res = {"model": model_id, "t0": t0, "decisions": k, "actions_equal": bool(np.array_equal(A0, np.asarray(s.acts, np.float64))),
           "equity_equal": bool(np.array_equal(rec["equity_after"], S["equity_after"])),
           "pos_equal": bool(np.array_equal(rec["pos_after"], S["pos_after"])),
           "fees_equal": bool(np.array_equal(rec["fees"], S["fees"])),
           "funding_equal": bool(np.array_equal(rec["funding"], S["funding"])),
           "fills": int(np.sum(S["n_fills"])), "pnl_usd": float(S["equity_after"][-1] - s.env_cfg["equity0_usd"])}
    res["passed"] = all(v for kk, v in res.items() if kk.endswith("_equal"))
    s.rec.close()
    return res


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(prog="python -m trilevel_v1.rl.replay_live")
    ap.add_argument("--model", required=True)
    ap.add_argument("--t0", required=True)
    ap.add_argument("--days", type=int, default=1)
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--out")
    a = ap.parse_args()
    r = verify_live(a.model, a.t0, a.days, a.n)
    if a.out:
        RV._jw(r, a.out)
    print(json.dumps(r, indent=1))
