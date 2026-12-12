"""Recorded replays of PPO-study checkpoints (configs/rl_ppo_study_v1.json) for the replay viewer (replay_view serve).

    python -m trilevel_v1.rl.ppo_view --trial t67 --seed 37 [--decisions 6021120]

One replay directory per July segment of the study (eval_jul_0, eval_jul_1), each a fresh 100 USDC account from the
segment start, exactly as ppo_eval.replay: the same environment config (taker_backstop_v1 liquidation, episode = whole
segment, data_limit_continue), the same observation and the same deterministic action (masked argmax / Beta modes,
the arithmetic of ppo_nets.deterministic_action). Recorded per decision: engine step fields, probabilities of the
categorical elements, Beta parameters, V(s) of the critic (separate forward, not used for the action) and the leaf
activations of both networks. The PnL of every segment is compared with the study's stored evaluation (run.json).
Output root: data/rl/runs/ppo_study_v1/replay_view (serve with REPLAY_VIEW_ROOT pointing there).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from . import cont_action as CA
from . import hpo_data as HD
from . import ppo_data as D
from . import ppo_eval as EV
from . import ppo_nets as PN
from . import replay_view as RV

STUDY = D.rldata.RL_ROOT / "runs" / "ppo_study_v1"
ROOT = STUDY / "replay_view"
EXTRA = ("liq_attempts", "liq_market_fills", "liq_market_lots", "liq_vault", "liq_gap", "liq_transfer", "fees_liq",
         "exec_vs_mark", "pnl_move")


class Recorder(RV.Recorder):
    """Leaf activations of the two ppo_nets.Net (dropouts skipped; attention modules hooked as a whole)."""

    def __init__(self, nets: dict):
        from torch import nn
        self.nets, self.cur, self.layers, self.hooks = nets, {}, [], []
        for who, net in nets.items():
            self.layers.append({"key": f"{who}.input", "net": who, "module": "input", "type": "Input"})
            for name, m in net.named_modules():
                leaf = not len(list(m.children()))
                if name == "" or isinstance(m, nn.Dropout) or not (leaf or isinstance(m, nn.MultiheadAttention)):
                    continue
                key = f"{who}.{name}"
                self.layers.append({"key": key, "net": who, "module": name, "type": type(m).__name__})
                self.hooks.append(m.register_forward_hook(self._hook(key)))


def _title(L: dict) -> str:
    t, m = L["type"], L["module"]
    return {"Linear": f"liniowa {m}", "LayerNorm": f"LayerNorm {m}", "MultiheadAttention": f"uwaga {m}",
            "GRU": "GRU", "Conv1d": f"splot {m}"}.get(t, f"{t} {m}")


def nets_spec(layers: list[dict], spec: dict) -> list[dict]:
    lm = spec["lev_max"]
    out = []
    for who, title in (("actor", "Aktor (wybiera akcję)"), ("critic", "Krytyk (ocena V(s))")):
        ks = [x for x in layers if x["net"] == who]
        lay = []
        for i, x in enumerate(ks):
            d = {"key": x["key"], "units": x["units"]}
            if x["type"] == "Input":
                d.update(title="wejście: 87 sygnałów t136 (najnowsza minuta) + konto", scale="z",
                         segments=[[0, 87, "t136"], [87, x["units"], "konto"]])
            elif i == len(ks) - 1:
                d["title"] = "wyjście (akcje)" if who == "actor" else "V(s)"
                if who == "actor":
                    d["segments"] = [[0, 4, "zlecenie"], [4, 4 + lm, "dźwignia"], [4 + lm, 7 + lm, "SL"],
                                     [7 + lm, 10 + lm, "TP"], [10 + lm, 16 + lm, "Beta"]]
            else:
                d["title"] = _title(x)
            lay.append(d)
        out.append({"name": title, "layers": lay})
    return out


class _FS:
    F = 0
    meta = {}


def record(trial: str, seed: int, decisions: int, device=None, threads: int = 8) -> list[dict]:
    import torch
    import hlsim
    from . import env as E
    from .hpo_train import Obs
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rdir = STUDY / "runs" / trial / f"s{seed}"
    run = json.loads((rdir / "run.json").read_text(encoding="utf-8"))
    ckpt = rdir / f"ckpt_{decisions}.pt"
    st = torch.load(ckpt, map_location="cpu", weights_only=False)
    rows = D.Rows()
    Z, tinfo = D.signal_table(seed, rows)
    tab = PN.SignalTable(torch.from_numpy(Z).to(device))
    actor, critic, _ = PN.build(st["P"]["actor"], st["P"]["critic"], tab.F, st["cont_spec"], tab, device)
    actor.load_state_dict(st["actor"])
    critic.load_state_dict(st["critic"])
    actor.eval()
    critic.eval()
    anet = next(m for m in actor.modules() if isinstance(m, PN.Net))
    cnet = next(m for m in critic.modules() if isinstance(m, PN.Net))
    stored = {s["segment"]: s for s in run["evals"][str(decisions)]["segments"]}
    env0 = D.env_cfg()
    results = []
    for seg in D.segments():
        env_cfg = EV.seg_env(env0, seg)
        sp = CA.spec(env_cfg)
        market, mmeta = E.make_market(seg["name"])
        core = hlsim.HlEnv(market, env_cfg, 1, threads, [0])
        core.set_trace_window(0, 0, 0)
        obs = Obs(env_cfg, rows, device)
        o = core.reset_at([int(HD.utc(seg["start"]).timestamp()) * HD.NS])
        n_steps = int(round(env_cfg["episode_len_ms"] / env_cfg["decision_interval_ms"]))
        key = hashlib.sha256(json.dumps([str(ckpt), seg["name"]]).encode()).hexdigest()[:12]
        out = ROOT / f"{trial}_s{seed}_{seg['name']}_{key}"
        out.mkdir(parents=True, exist_ok=True)
        rec = Recorder({"actor": anet, "critic": cnet})
        keep = list(RV.STEP_KEEP) + [f for f in EXTRA if f not in RV.STEP_KEEP]
        steps = {k: [] for k in keep}
        acts, probs, values, betas, idx_rows, all_acts = [], {"order": [], "lev": [], "sl": [], "tp": []}, [], [], [], []
        buf: dict[str, list] = {}
        k = -1
        for k in range(n_steps):
            td = obs.td(o)
            fi, ac = td["feat_idx"], td["account"]
            with torch.no_grad():
                rec.cur = {}
                outs = anet(fi, ac)
                cats = []
                for hname, logits, mk in zip(("order", "lev", "sl", "tp"), outs[:4],
                                             ("action_mask", "lev_mask", "sl_mask", "tp_mask")):
                    lg = logits.masked_fill(~td[mk].bool(), float("-inf"))
                    cats.append(lg.argmax(-1).float())
                    probs[hname].append(torch.softmax(lg.float(), -1)[0].cpu().numpy().astype(np.float32))
                us = [CA.beta_mode(CA._beta(ab)) for ab in outs[4:]]
                a = torch.stack(cats + us, -1).float().cpu().numpy()[0]
                bp = [CA.beta_params(ab) for ab in outs[4:]]
                betas.append([float(x.reshape(-1)[0]) for pair in bp for x in pair])
                values.append(float(cnet(fi, ac).reshape(-1)[0]))
                x_in = np.concatenate([Z[int(fi[0])], ac[0].cpu().numpy()]).astype(np.float32)
                rec.cur["actor.input"] = x_in
                rec.cur["critic.input"] = x_in
            idx_rows.append(int(fi[0]))
            for lk, arr in rec.cur.items():
                buf.setdefault(lk, []).append(arr.astype(np.float16))
            act = a[None, :].astype(np.float32)
            all_acts.append(act[0])
            o = CA.step(core, act, sp)
            acts.append(a.astype(np.float64))
            for f in keep:
                steps[f].append(np.asarray(o[f])[0].item())
            if len(buf["actor.input"]) == RV.CHUNK:
                RV._flush(out, buf, k // RV.CHUNK)
            if bool(np.asarray(o["terminated"])[0]) or bool(np.asarray(o["truncated"])[0]):
                break
        n = k + 1
        if buf and len(buf["actor.input"]):
            RV._flush(out, buf, k // RV.CHUNK)
        rec.close()
        info = {"st": {"params": {"extra_input": "t136_last_block_87", "ppo_study": st["P"]}, "block": "jul",
                       "seed": seed},
                "table": tinfo, "fs": _FS(), "input_names": [f"t136_{i}" for i in range(87)] + list(st["account_names"])}
        start = HD.utc(seg["start"]).strftime("%Y-%m-%dT%H:%M")
        end = HD.utc(seg["end"]).strftime("%Y-%m-%dT%H:%M")
        RV._write(out, info, ckpt, start, end, "slice", seg, seg, env_cfg, sp, 0, n, steps, acts, probs, values,
                  [0.0] * n, betas, idx_rows, core.trace(0), market, mmeta, rec.layers, n, np.asarray(all_acts))
        meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
        pnl = float(steps["equity_after"][-1]) - float(env_cfg["equity0_usd"])
        ref = stored.get(seg["name"])
        chk = {"pnl_usd": pnl, "stored_pnl_usd": ref["pnl_usd"] if ref else None,
               "equal": bool(ref is not None and pnl == ref["pnl_usd"]),
               "abs_diff": abs(pnl - ref["pnl_usd"]) if ref else None, "steps": n,
               "stored_steps": ref["steps"] if ref else None}
        meta.update({"nets": nets_spec(meta["layers"], sp), "study": "ppo_study_v1", "trial": trial,
                     "decisions": decisions, "liquidation_model": env_cfg["liquidation_model"],
                     "title": f"{trial} · ziarno {seed} · {decisions:,} decyzji · {seg['name']}".replace(",", " "),
                     "check_vs_study": chk})
        RV._jw(meta, out / "meta.json")
        results.append({"dir": str(out), **chk, "segment": seg["name"]})
        print(json.dumps(results[-1]), flush=True)
    return results


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m trilevel_v1.rl.ppo_view")
    ap.add_argument("--trial", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--decisions", type=int, default=6021120)
    a = ap.parse_args(argv)
    record(a.trial, a.seed, a.decisions)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
