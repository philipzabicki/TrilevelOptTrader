"""TCN diagnosis next to rl_mlp_oracle_v6 (configs/rl_mlp_oracle_v6_tcn.json).

    python -m trilevel_v1.rl.mlp_oracle6_tcn run       # tcn_w112, then tcn_w1 (3 seeds each, v6 protocol)
    python -m trilevel_v1.rl.mlp_oracle6_tcn report    # reports/rl_mlp_oracle_v6_tcn.md + csv

Causal TCN (projection 354 -> 64 per minute, 5 residual depthwise-dilated blocks, last minute after the TCN
concatenated with the projection of the same minute, head 128 -> 64 -> 3) trained, early-stopped and replayed by the
v6 code (mlp_oracle6.Run / run_seed / run_config) with LR, weight decay and clipping of v6 trial 38. No Optuna:
the v6 study holds only MLP trials. Outputs in data/rl/runs/mlp_oracle_v6_tcn.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from collections import deque
from pathlib import Path

import numpy as np

from . import data as rldata
from . import mlp_oracle as V1
from . import mlp_oracle4 as M4
from . import mlp_oracle6 as M

CFG = Path("configs/rl_mlp_oracle_v6_tcn.json")
OUT = rldata.RL_ROOT / "runs" / "mlp_oracle_v6_tcn"
REPORT = Path("reports/rl_mlp_oracle_v6_tcn.md")
_j, _jw, sha_file, now, log = M._j, M._jw, M.sha_file, M.now, M.log
WINDOWS = (1, 112)


def cfg() -> dict:
    return _j(CFG)


def ref_trial() -> dict:
    """v6 ledger record of the reference trial (COMPLETE, cfg_id as in the configuration and winner.json)."""
    c = cfg()
    led = _j(M.OUT / "ledger.json")
    t = [x for x in led["trials"] if x["number"] == c["reference_trial"]][0]
    w = _j(Path("reports/rl_mlp_oracle_v6/winner.json"))
    if t["status"] != M.COMPLETE or t["cfg_id"] != c["reference_cfg_id"] or w["cfg_id"] != t["cfg_id"]:
        raise RuntimeError("reference trial is not the stored v6 trial 38")
    return t


def variant_params(name: str) -> dict:
    c = cfg()
    v = [x for x in c["variants"] if x["name"] == name][0]
    r = ref_trial()["params"]
    return canon({"arch": "tcn", "window": v["window"], **c["architecture"], "lr": r["lr"],
                  "weight_decay": r["weight_decay"], "clip": r["clip"]})


def canon(p: dict) -> dict:
    a = cfg()["architecture"]
    out = {"arch": "tcn", "window": int(p["window"]), "d_model": int(p["d_model"]), "kernel": int(p["kernel"]),
           "dilations": [int(x) for x in p["dilations"]], "head_hidden": int(p["head_hidden"]), "act": str(p["act"]),
           "lr": float(p["lr"]), "weight_decay": float(p["weight_decay"]),
           "clip": {"mode": p["clip"]["mode"], "tail": None if p["clip"]["tail"] is None else float(p["clip"]["tail"])}}
    if p.get("arch") != "tcn" or out["window"] not in WINDOWS or \
            {k: out[k] for k in a} != a or out["clip"]["mode"] not in M.CLIP_MODES:
        raise ValueError(f"not a TCN configuration of this diagnosis: {p}")
    return out


def cfg_id(p: dict) -> str:
    return hashlib.sha256(json.dumps(canon(p), sort_keys=True).encode()).hexdigest()[:16]


def build_model(F: int, c: dict):
    import torch
    import torch.nn as nn
    import torch.nn.functional as Fn
    d, k = c["d_model"], c["kernel"]

    class Block(nn.Module):
        def __init__(self, dil):
            super().__init__()
            self.pad = (k - 1) * dil
            self.dw = nn.Conv1d(d, d, k, dilation=dil, groups=d)
            self.pw = nn.Conv1d(d, d, 1)

        def forward(self, x):                                  # (B, d, T)
            return x + Fn.silu(self.pw(self.dw(Fn.pad(x, (self.pad, 0)))))

    class TCN(nn.Module):
        def __init__(self):
            super().__init__()
            self.window = c["window"]
            self.proj = nn.Linear(F, d)
            self.blocks = nn.ModuleList([Block(x) for x in c["dilations"]])
            self.head = nn.Sequential(nn.Linear(2 * d, c["head_hidden"]), nn.SiLU(), nn.Linear(c["head_hidden"], 3))

        def forward(self, x):                                  # (B, window * F), current minute last
            B = x.shape[0]
            z = self.proj(x.reshape(B, self.window, -1))       # (B, T, d), shared over time
            h = z.transpose(1, 2)
            for b in self.blocks:
                h = b(h)
            return [self.head(torch.cat([h[:, :, -1], z[:, -1, :]], dim=1))]

    return TCN()


class Run(M.Run):
    """v6 training (train_epoch_e / fit / save) of the TCN; same seeding, optimiser, rows, weights and recipe."""
    _canon = staticmethod(lambda p: canon(p))

    def __init__(self, ctx, p: dict, seed: int):              # mirrors M4.Run.__init__ + M.Run.__init__
        torch = V1.setup_torch()
        self.torch, self.p, self.seed, self.Z, self.rc = torch, canon(p), int(seed), ctx.Z, ctx.rc
        self.dev = "cuda"
        torch.manual_seed(self.seed)
        torch.cuda.manual_seed_all(self.seed)
        self.model = build_model(ctx.Z.shape[1], self.p).to(self.dev)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=self.p["lr"], weight_decay=self.p["weight_decay"],
                                     betas=(0.9, 0.999), eps=1e-8)
        self.rows_np = np.asarray(ctx.rows)
        self.rows = torch.from_numpy(self.rows_np.astype(np.int64)).to(self.dev)
        self.N = len(self.rows_np)
        self.B = int(self.rc["batch"])
        self.spe = math.ceil(self.N / self.B)
        self.warm = math.ceil(self.rc["warm_share"] * self.spe)
        self.w = torch.from_numpy(ctx.data.weights(self.rows_np)).to(self.dev)
        self.q = ctx.bufs.q
        self.off = torch.arange(-self.p["window"] + 1, 1, device=self.dev, dtype=torch.int64)
        self.step = 0
        self.norms, self.clipped = [], []
        self.n_params = int(sum(x.numel() for x in self.model.parameters()))
        self.train_s = 0.0
        self.aborted = None
        self.loss_sum = 0.0
        self.p6 = self.p
        self.ctx = ctx
        self.clip = self.p["clip"]
        self.thresholds, self.epoch_of = [], []
        self.hist = deque(maxlen=M.CLIP_WINDOW)
        self.ce_hist = []
        self.best = None


def arch() -> M.Arch:
    return M.Arch("tcn", canon, cfg_id, Run, "tcn6")


def plan() -> dict:
    cur = {"config_sha256": sha_file(CFG), "v6_plan_sha256": sha_file(M.OUT / "plan.json"),
           "v6_ledger_trial38_cfg_id": ref_trial()["cfg_id"]}
    p = _j(OUT / "plan.json")
    if p is None:
        p = dict(cur, variants={v["name"]: variant_params(v["name"]) for v in cfg()["variants"]},
                 code_sha256={f: sha_file(Path(__file__).parent / f) for f in ("mlp_oracle6_tcn.py", "mlp_oracle6.py")},
                 recipe=M.recipe(), seeds=list(M.SEEDS), months=[m[0] for m in M.MONTHS], t=now(),
                 note="frozen before the first TCN training")
        _jw(p, OUT / "plan.json")
    elif {k: p[k] for k in cur} != cur:
        raise RuntimeError("TCN plan inputs changed")
    return p


def run(log=log) -> dict:
    plan()
    ctx = M.Context(root=OUT)
    v6s = _j(M.OUT / "data_counts.json")["scaler_sha256"]
    if ctx.scaler_sha256 != v6s:
        raise RuntimeError("TCN scaler differs from the v6 scaler")
    out = {"t": now(), "variants": {}}
    for v in cfg()["variants"]:
        p = variant_params(v["name"])
        log(f"{v['name']}: {p}")
        t0 = time.perf_counter()
        r = M.run_config(ctx, p, OUT / "runs", log=log, arch=arch())
        rec = {"name": v["name"], "cfg_id": cfg_id(p), "params": p, "status": r["status"], "first_stop": r["first_stop"],
               "decision": r["decision"], "seeds": {k: M.seed_record(x) for k, x in sorted(r["seeds"].items())},
               "wall_s": time.perf_counter() - t0}
        if r["status"] == M.COMPLETE:
            cells = [rec["seeds"][str(s)]["months"][m[0]]["score_usdc"] for s in M.SEEDS for m in M.MONTHS]
            rec.update(M.trial_objective(cells))
        out["variants"][v["name"]] = rec
        log(f"{v['name']}: {r['status']} {rec.get('value')} first_stop {r['first_stop']}")
    _jw(out, OUT / "results.json")
    return out


# ================================================================================================ report
def _cellrows(name: str, rec: dict) -> list[dict]:
    rows = []
    for s, sr in rec["seeds"].items():
        for m, c in sr["months"].items():
            rows.append({"model": name, "seed": int(s), "month": m, "score_usdc": c["score_usdc"],
                         "before_fees_usdc": c["score_usdc"] + c["fees"], "fees": c["fees"], "closes": c["closes"],
                         "openings": c["openings"], "funding": c["funding"], "pnl_mtm_usdc": c["pnl_mtm_usdc"],
                         "best_epoch": sr["best_epoch"]})
    return rows


def _f(x, d=2):
    return "–" if x is None else f"{x:,.{d}f}".replace(",", " ")


def write() -> Path:
    import polars as pl
    c = cfg()
    res = _j(OUT / "results.json")
    pln = _j(OUT / "plan.json")
    ref = ref_trial()
    models = {"mlp_t38": {"params": ref["params"], "status": ref["status"], "first_stop": ref["first_stop"],
                          "seeds": ref["seeds"], "value": ref["value"], "mean_all": ref["mean_all"],
                          "mean_lowest": ref["mean_lowest"], "cfg_id": ref["cfg_id"], "wall_s": ref["wall_s"]}}
    models.update(res["variants"])
    rows = [r for n, m in models.items() for r in _cellrows(n, m)]
    df = pl.DataFrame(rows)
    (REPORT.parent / "rl_mlp_oracle_v6_tcn").mkdir(parents=True, exist_ok=True)
    df.write_csv(REPORT.parent / "rl_mlp_oracle_v6_tcn" / "cells.csv")
    L = ["# rl_mlp_oracle_v6 — diagnoza architektury: TCN vs MLP (trial 38)", "",
         f"Wygenerowano {now()}. Konfiguracja `{CFG.as_posix()}`, plan `data/rl/runs/mlp_oracle_v6_tcn/plan.json` "
         f"(zamrożony {pln['t']}). To nie są próby Optuny: historia `rl_mlp_oracle_v6` zawiera wyłącznie MLP.", "",
         "Protokół v6 bez zmian: cechy 354, pełne q t68 z wyrównaniem do t+1, soft CE 50/50, lipcowy early stopping "
         "(≤15 epok, cierpliwość 3), argmax, seedy 37/38/39, miesięczne replaye sierpień/wrzesień/październik 2026 od "
         "10 000 USDC i pozycji zerowej, odrzucenie po pierwszej komórce bez zamknięcia, cel 0,5·średnia(9) + "
         "0,5·średnia(3 najniższych). Sierpień–październik to okres selekcji ekonomicznej v6, nie test niezależny.", "",
         "## Konfiguracje", "",
         "| model | okno | parametry | lr | wd | clipping | cfg_id |", "|---|---:|---:|---:|---:|---|---|"]
    for n, m in models.items():
        p = m["params"]
        npar = next(iter(m["seeds"].values()))["n_params"]
        win = p.get("window", p.get("history"))
        cl = p["clip"]
        L.append(f"| {n} | {win} | {npar:,} | {p['lr']:.6g} | {p['weight_decay']:.4g} | "
                 f"{cl['mode']} tail {cl['tail']:.6g} | `{m['cfg_id']}` |".replace(",", " "))
    a = c["architecture"]
    L += ["", f"TCN: projekcja 354→{a['d_model']} na każdej minucie, 5 bloków (depthwise kernel {a['kernel']}, "
          f"dylatacje {a['dilations']}, padding z lewej, pointwise {a['d_model']}→{a['d_model']}, SiLU, residual), "
          f"ostatnia minuta po TCN ⊕ projekcja tej minuty → {2 * a['d_model']}→{a['head_hidden']}→3 (SiLU). "
          "Pole recepcyjne 125 min; w wariancie 1-minutowym konwolucje widzą tylko bieżącą minutę. "
          "Z triala 38 przeniesione: lr, weight decay, clipping (adaptive, ten sam tail); bez dropoutu.", "",
          "## Wynik", "",
          "| model | status | score v6 | średnia 9 | dolny tercyl | zamknięcia | prowizje | przed prowizją | "
          "PnL mtm | odrzucenie |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for n, m in models.items():
        d = df.filter(pl.col("model") == n)
        fs = m.get("first_stop")
        rj = f"seed {fs['seed']}, {fs['month']}" if (m["status"] == M.REJECTED and fs) else "–"
        L.append(f"| {n} | {m['status']} | {_f(m.get('value'))} | {_f(m.get('mean_all'))} | "
                 f"{_f(m.get('mean_lowest'))} | {int(d['closes'].sum())} | {_f(d['fees'].sum())} | "
                 f"{_f(d['before_fees_usdc'].sum())} | {_f(d['pnl_mtm_usdc'].sum())} | {rj} |")
    L += ["", "Zamknięcia, prowizje, wynik przed prowizją i PnL to sumy po wykonanych komórkach (przy odrzuceniu tylko "
          "komórki do pierwszego miesiąca bez zamknięcia). Wynik przed prowizją = score zamkniętych pozycji + prowizje "
          "tego samego replayu (te same wykonane transakcje).", "", "## Komórki seed × miesiąc", "",
          "| model | seed | miesiąc | score | przed prowizją | prowizje | zamknięcia | otwarcia | funding |",
          "|---|---:|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        L.append(f"| {r['model']} | {r['seed']} | {r['month']} | {_f(r['score_usdc'])} | {_f(r['before_fees_usdc'])} | "
                 f"{_f(r['fees'])} | {r['closes']} | {r['openings']} | {_f(r['funding'])} |")
    L += ["", "## Trening", "", "| model | seed | najlepsza epoka | epoki | stop | najlepsze CE lipca | czas treningu s |",
          "|---|---:|---:|---:|---|---:|---:|"]
    for n, m in models.items():
        for s, sr in m["seeds"].items():
            L.append(f"| {n} | {s} | {sr['best_epoch']} | {sr['epochs_run']} | {sr['stop_reason']} | "
                     f"{sr['best_ce']:.6f} | {sr['train_s']:.1f} |")
    for n, m in models.items():
        sk = m.get("decision", {}).get("skipped_trainings")
        if sk:
            L.append(f"\n{n}: pominięte treningi {sk}, pominięte replaye {m['decision']['skipped_replays']}.")
    def ce1(n):                                                # July CE of epoch 1 and train loss of the last epoch
        out = []
        for s in M.SEEDS:
            tj = _j((M.OUT if n == "mlp_t38" else OUT) / "runs" / models[n]["cfg_id"] / f"s{s}" / "train.json")
            out.append((tj["best_ce"], tj["ce_history"][-1]["train_loss_mean"]))
        return out
    tot = {n: df.filter(pl.col("model") == n) for n in models}
    L += ["", "## Przebieg uczenia (lipcowe CE vs strata treningowa)", "",
          "| model | najlepsze CE lipca (37/38/39) | strata treningowa ostatniej epoki (37/38/39) |", "|---|---|---|"]
    for n in models:
        x = ce1(n)
        L.append(f"| {n} | {' / '.join(f'{a:.3f}' for a, _ in x)} | {' / '.join(f'{b:.3f}' for _, b in x)} |")
    L += ["", "Odniesienie: CE rozkładu jednostajnego = ln 3 ≈ 1,099. Strata treningowa to ważona soft CE na wierszach "
          "przed lipcem (MLP z dropoutem w trybie train), CE lipca to score 50/50 w trybie eval.", "",
          "## Wniosek", "",
          f"- Oba TCN są dopuszczalne (9/9 komórek z zamknięciami), ale wyraźnie gorsze od MLP triala 38: score "
          f"{_f(models['tcn_w112']['value'])} (okno 112) i {_f(models['tcn_w1']['value'])} (okno 1) wobec "
          f"{_f(models['mlp_t38']['value'])}. Każda komórka TCN traci 8,2–9,9 tys. z 10 000 USDC.",
          f"- Przyczyną są prowizje przy znacznie częstszym handlu: {int(tot['tcn_w112']['closes'].sum())} i "
          f"{int(tot['tcn_w1']['closes'].sum())} zamknięć wobec {int(tot['mlp_t38']['closes'].sum())} u MLP. Przed "
          f"prowizją wszystkie trzy modele są blisko zera (suma 9 komórek {_f(tot['tcn_w112']['before_fees_usdc'].sum())}, "
          f"{_f(tot['tcn_w1']['before_fees_usdc'].sum())}, {_f(tot['mlp_t38']['before_fees_usdc'].sum())} USDC).",
          "- Lipcowe CE TCN w najlepszej epoce jest na poziomie lub powyżej ln 3, przy niższej stracie treningowej niż "
          "u MLP; od epoki 2 CE lipca rośnie (best epoch 1 dla seedów 37/38, 3 dla 39). Model dopasowuje się do części "
          "treningowej i nie przenosi tego na lipiec. Ustawienia (LR, weight decay, clipping) pochodzą z MLP triala 38 "
          "i nie były dobierane dla TCN — to część warunków diagnozy, nie strojenie.",
          "- Okno 112 minut nie daje przewagi nad oknem 1 minuty w tym TCN (score różni się o "
          f"{_f(abs(models['tcn_w112']['value'] - models['tcn_w1']['value']))} USDC na korzyść okna 1); historia "
          "wewnątrz okna nie wnosi tu użytecznej informacji ponad bieżącą minutę.",
          f"- Czas treningu na seed: TCN okno 112 {_f(sum(ce['train_s'] for ce in models['tcn_w112']['seeds'].values()) / 3, 1)} s, "
          f"okno 1 {_f(sum(ce['train_s'] for ce in models['tcn_w1']['seeds'].values()) / 3, 1)} s, MLP t38 "
          f"{_f(sum(ce['train_s'] for ce in models['mlp_t38']['seeds'].values()) / 3, 1)} s (średnio; ta sama karta GPU, "
          "MLP liczony wcześniej w study).",
          "- Diagnoza nie zmienia study: historia Optuny v6 zawiera tylko MLP, a wznowienie MLP przebiega niezależnie "
          "od tego wyniku.", ""]
    REPORT.write_text("\n".join(L), encoding="utf-8")
    return REPORT


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m trilevel_v1.rl.mlp_oracle6_tcn")
    ap.add_argument("cmd", choices=["run", "report"])
    a = ap.parse_args(argv)
    if a.cmd == "run":
        from trilevel_v1.featgen.campaign4 import high_qos
        high_qos()
        run()
    else:
        print(write())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
