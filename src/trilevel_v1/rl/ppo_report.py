"""Report of the PPO study (configs/rl_ppo_study_v1.json): reports/rl_ppo_study_v1.md + tables (json)."""
from __future__ import annotations

import datetime as dt
import json

import numpy as np

from . import ppo_study as P

REPORT = P.REPORT
THR = P.THR
FULL = P.FULL
SEEDS = (37, 38, 39)


def _f(x, nd=2, sign=True):
    if x is None:
        return "–"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def _mln(T):
    return {THR[0]: "2 mln", THR[1]: "4 mln", THR[2]: "6 mln"}[int(T)]


def _utc(s):
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00"))


def collect() -> dict:
    runs = {}
    for f in sorted((P.OUT / "runs").glob("*/s*/run.json")):
        r = P._j(f)
        runs[(r["trial"], r["seed"])] = r
    return {"L": P.ledger(), "plan": P.the_plan(), "runs": runs}


def time_stats(runs: dict, L: dict) -> dict:
    tot = {"collect_s": 0.0, "update_s": 0.0, "gae_s": 0.0, "market_s": 0.0, "train_wall_s": 0.0, "replay_s": 0.0}
    dec, n_replays = 0, 0
    for r in runs.values():
        for t in r["train"]:
            for k in ("collect_s", "update_s", "gae_s", "market_s"):
                tot[k] += t.get(k, 0.0)
            tot["train_wall_s"] += t["wall_s"]
        for e in r["evals"].values():
            tot["replay_s"] += e.get("eval_s", 0.0)
            n_replays += 1
        dec += max([int(k) for k in r["checkpoints"]] or [0])
    st = [_utc(v["started_utc"]) for v in L["jobs"].values() if v.get("started_utc")]
    fi = [_utc(v["finished_utc"]) for v in L["jobs"].values() if v.get("finished_utc")]
    launches = sorted(P.OUT.glob("launch-*.json"))
    t0 = dt.datetime.strptime(launches[0].stem.split("-")[1], "%Y%m%dT%H%M%SZ").replace(tzinfo=dt.timezone.utc) \
        if launches else min(st)
    t1 = max(fi) if fi else None
    return {**{k: round(v, 1) for k, v in tot.items()}, "decisions": dec, "runs": len(runs), "replays": n_replays,
            "start_utc": t0.isoformat()[:16], "end_utc": t1.isoformat()[:16] if t1 else None,
            "wall_h": round((t1 - t0).total_seconds() / 3600, 2) if t1 else None,
            "jobs_done": sum(v.get("state") == "done" for v in L["jobs"].values())}


def liq_stats(runs: dict) -> dict:
    out = {"replays": 0, "with_liquidation": 0, "liquidations": 0, "market_fills": 0, "vault": 0, "gap_adl_approx": 0,
           "bad_debt_usd": 0.0, "examples": []}
    for (t, s), r in sorted(runs.items()):
        for T, e in r["evals"].items():
            out["replays"] += 1
            if e.get("liquidations"):
                out["with_liquidation"] += 1
                out["examples"].append({"trial": t, "seed": s, "at": int(T), "pnl_usd": e["pnl_usd"],
                                        "liquidations": e["liquidations"], "market_fills": e.get("liq_market_fills", 0),
                                        "vault": e.get("liq_vault", 0), "gap": e.get("liq_gap", 0)})
            out["liquidations"] += e.get("liquidations", 0)
            out["market_fills"] += e.get("liq_market_fills", 0)
            out["vault"] += e.get("liq_vault", 0)
            out["gap_adl_approx"] += e.get("liq_gap", 0)
            out["bad_debt_usd"] += e.get("bad_debt_usd", 0.0) or 0.0
    return out


def net_desc(n: dict) -> str:
    f = n["family"]
    if f == "mlp":
        s = f"MLP {n['layers']}×{n['units']} {n['act']}"
    elif f == "gru":
        s = f"GRU {n['layers']}×{n['hidden']}"
    elif f == "tcn":
        s = f"TCN {n['blocks']} bl.×{n['channels']} k{n['kernel']}"
    else:
        s = f"Transformer {n['blocks']} bl.×{n['width']} h{n['heads']} FFN{n['ffn']}×"
    if f != "mlp" and n.get("head_layers"):
        s += f" + głowa {n['head_units']} {n['head_act']}"
    return f"{s}, okno {n['window']} min"


def ppo_desc(p: dict) -> str:
    vc = "wył." if p.get("value_clip") is None else f"{p['value_clip']:.3g}"
    gc = "wył." if p.get("grad_clip") is None else f"{p['grad_clip']:.3g}"
    return (f"lr aktor {p['lr_actor']:.2e} / krytyk {p['lr_critic']:.2e}; γ {p['gamma']:.5f}; λ {p['gae_lambda']:.3f}; "
            f"entropia {p['entropy_coef']:.2e}; clip {p['clip_epsilon']:.3f}; strata krytyka {p['critic_loss']} × "
            f"{p['critic_coef']:.2f}; przycinanie wartości {vc}; {p['num_envs']} środowisk × {p['rollout_len']} kroków; "
            f"{p['ppo_epochs']} epok × minibatch {p['minibatch']}; normalizacja przewag {p['adv_norm']}; "
            f"przycinanie gradientu {gc}; {p['optimizer']} β1 {p['beta1']:.3f} β2 {p['beta2']:.4f} eps "
            f"{p['adam_eps']:.1e} wd {p['weight_decay']:.1e}")


def seed_row(e: dict | None) -> dict | None:
    if e is None:
        return None
    keys = ("pnl_usd", "fees_usd", "funding_usd", "turnover_usd", "closes", "closes_agent", "closes_trigger", "reversals",
            "sl_exits", "tp_exits", "liquidations", "liq_market_fills", "liq_vault", "liq_gap", "bad_debt_usd",
            "time_in_position", "minutes_in_position", "sharpe", "sortino", "exhausted_segments")
    return {k: e.get(k) for k in keys}


def _mean(vals):
    v = [x for x in vals if x is not None]
    return float(np.mean(v)) if v else None


def main() -> int:
    C = collect()
    L, plan, runs = C["L"], C["plan"], C["runs"]
    sd = P._jo(P.OUT / "decisions" / "screening_threshold.json")
    fs = P._jo(P.OUT / "decisions" / "full_budget_selection.json")
    fn = P._jo(P.OUT / "decisions" / "finalists.json")
    chk = P._jo(P.OUT / "checks.json") or {}
    bench = P._jo(P.OUT / "bench.json")
    amend = [P._j(f) | {"_file": f.name} for f in sorted((P.OUT / "amendments").glob("*.json"))]
    REPORT.mkdir(parents=True, exist_ok=True)
    thr = sd["threshold"] if sd else None
    cal = set(plan["calibration"]["trials"])

    # ---------------------------------------------------------------- per-trial table
    tab = []
    for name, t in sorted(L["trials"].items(), key=lambda x: (x[0][0] != "s", int(x[0][1:]))):
        r = runs.get((name, 37), {"evals": {}})
        row = {"trial": name, "origin": t["origin"], "calibration": name in cal, "actor": t["config"]["actor"],
               "critic": t["config"]["critic"], "ppo": t["config"]["ppo"], "size": t.get("size"),
               "screen_score": t.get("screen_score")}
        for T_ in THR:
            e = r["evals"].get(str(T_))
            for k in ("pnl_usd", "closes", "liquidations", "fees_usd", "turnover_usd", "time_in_position"):
                row[f"{k}_{T_}"] = None if e is None else e.get(k)
        tab.append(row)
    P._jw({"trials": tab}, REPORT / "trials.json")
    by = {r["trial"]: r for r in tab}

    # ---------------------------------------------------------------- finalists
    fin_rows = []
    if fn:
        for t in fn["finalists"]:
            per = {str(s): seed_row(runs.get((t, s), {"evals": {}})["evals"].get(str(FULL))) for s in SEEDS}
            ok = all(v is not None for v in per.values())
            pn = [per[str(s)]["pnl_usd"] for s in SEEDS] if ok else None
            fin_rows.append({"trial": t, "origin": L["trials"][t]["origin"], "per_seed": per,
                             "mean_pnl_usd": float(np.mean(pn)) if ok else None,
                             "worst_seed_pnl_usd": float(min(pn)) if ok else None,
                             "seeds_positive": int(sum(x > 0 for x in pn)) if ok else None})
        fin_rows.sort(key=lambda r: (r["mean_pnl_usd"] is None, -(r["mean_pnl_usd"] or 0), int(r["trial"][1:])))
        P._jw({"finalists": fin_rows, "flat_pnl_usd": 0.0, "rule": fn["rule"]}, REPORT / "finalists.json")

    ts = time_stats(runs, L)
    lq = liq_stats(runs)
    st = P.status(as_json=True)
    n_tpe = sum(t["origin"] == "tpe" for t in L["trials"].values())
    n_st = sum(t["origin"] == "startup" for t in L["trials"].values())
    seeds_runs = {s: sum(1 for (_, ss) in runs if ss == s) for s in SEEDS}

    def leader(origin, T):
        c = [r for r in tab if r["origin"] == origin and r[f"pnl_usd_{T}"] is not None]
        if not c:
            return None
        c.sort(key=lambda r: (-r[f"pnl_usd_{T}"], int(r["trial"][1:]) if r["trial"][0] == "t" else int(r["trial"][1:]) - 1000))
        return c[0]

    def leader_admissible(origin, T):
        c = [r for r in tab if r["origin"] == origin and r[f"pnl_usd_{T}"] is not None and (r[f"closes_{T}"] or 0) > 0]
        c.sort(key=lambda r: -r[f"pnl_usd_{T}"])
        return c[0] if c else None

    L_ = []
    a = L_.append
    a("# PPO na sygnałach t136 z nową likwidacją — lokalne badanie (`ppo_study_v1`)")
    a("")
    a(f"Stan na {dt.datetime.now(dt.timezone.utc).isoformat()[:16]} UTC; badanie "
      f"{'zakończone' if st['finished'] else 'w toku'}. Holdout (od 2026-08-01) przez całe badanie zamknięty: "
      "dane treningowe i replaye kończą się przed 2026-08-01.")
    a("")
    a("## Najważniejsze")
    a("")
    if fin_rows and fin_rows[0]["mean_pnl_usd"] is not None:
        b = fin_rows[0]
        a(f"- Najlepszy finalista po średniej z trzech ziaren: **{b['trial']}** ({b['origin']}), średni lipcowy PnL "
          f"**{b['mean_pnl_usd']:+.2f} USDC** na koncie 100 USDC, najgorsze ziarno {b['worst_seed_pnl_usd']:+.2f}, "
          f"dodatnie ziarna {b['seeds_positive']}/3. FLAT (brak handlu) = 0,00 USDC.")
    if fin_rows:
        es = [e for r in fin_rows for e in r["per_seed"].values() if e is not None]
        ca, ct = sum(e["closes_agent"] or 0 for e in es), sum(e["closes_trigger"] or 0 for e in es)
        a(f"- Zamknięcia finalistów (wszystkie gotowe replaye pełnego budżetu): decyzją agenta {ca}, przez SL / TP {ct}, "
          f"odwrócenia {sum(e['reversals'] or 0 for e in es)}.")
    a("- Lipcowe replaye (2026-07-01 → 2026-08-01) leżą **wewnątrz okresu treningu** (fragmenty do 2026-08-01). "
      "To porównanie konfiguracji na danych, które PPO widziało w treningu, a nie wynik poza próbą.")
    if sd:
        a(f"- Próg przesiewu: {sd['threshold']:,} decyzji. Ranking po 2 mln słabo przewidywał wynik po 6 mln "
          f"(Spearman {sd['spearman'][f'{THR[0]}_vs_{FULL}']:+.2f}); 4 mln zgadzało się lepiej "
          f"({sd['spearman'][f'{THR[1]}_vs_{FULL}']:+.2f}), ale 11 z 12 konfiguracji kalibracyjnych miało po 6 mln "
          "dokładnie 0 USDC (brak pozycji), więc ta zgodność opiera się głównie na remisach.")
    a("")
    a("## Liczby")
    a("")
    a(f"- unikalne konfiguracje: **{len(L['trials'])}** (startowe {n_st}, TPE {n_tpe})")
    a(f"- treningi (konfiguracja × ziarno): **{ts['runs']}** (ziarno 37: {seeds_runs[37]}, 38: {seeds_runs[38]}, "
      f"39: {seeds_runs[39]}); zadań treningowych ukończonych: {ts['jobs_done']}; replayów lipca: {ts['replays']}")
    a(f"- decyzje środowiska zapisane w checkpointach: **{ts['decisions']:,}**")
    if ts["wall_h"] is not None:
        a(f"- czas ścienny: od {ts['start_utc']} do {ts['end_utc']} UTC = **{ts['wall_h']:.1f} h** (3 workery na jednym GPU)")
    a(f"- suma czasu treningu po workerach {ts['train_wall_s'] / 3600:.1f} h: zbieranie rolloutów "
      f"{ts['collect_s'] / 3600:.1f} h, aktualizacje sieci {ts['update_s'] / 3600:.1f} h, GAE {ts['gae_s'] / 3600:.2f} h; "
      f"replaye {ts['replay_s'] / 3600:.1f} h")
    a("")

    # ---- leaders
    a("## Lider TPE a lider prób startowych")
    a("")
    if thr:
        a(f"Wynik przesiewu = lipcowy PnL ziarna 37 po {_mln(thr)} decyzji. Wynik po pełnym budżecie = ziarno 37 po 6 mln.")
        a("")
        a("| kryterium | lider startowy | PnL | zamknięcia | lider TPE | PnL | zamknięcia |")
        a("|---|---|---|---|---|---|---|")
        for lab, T, fnc in ((f"przesiew ({_mln(thr)})", thr, leader),
                            (f"przesiew, ≥ 1 zamknięcie", thr, leader_admissible),
                            ("pełny budżet (6 mln)", FULL, leader),
                            ("pełny budżet, ≥ 1 zamknięcie", FULL, leader_admissible)):
            s_, t_ = fnc("startup", T), fnc("tpe", T)
            cell = lambda r: ("–", "–", "–") if r is None else (r["trial"], _f(r[f"pnl_usd_{T}"]), str(r[f"closes_{T}"]))  # noqa
            a(f"| {lab} | " + " | ".join(cell(s_)) + " | " + " | ".join(cell(t_)) + " |")
        a("")
        if fin_rows:
            fs_ = [r for r in fin_rows if r["origin"] == "startup" and r["mean_pnl_usd"] is not None]
            ft_ = [r for r in fin_rows if r["origin"] == "tpe" and r["mean_pnl_usd"] is not None]
            if fs_ or ft_:
                a("Wśród finalistów (średnia z trzech ziaren): "
                  + (f"najlepszy startowy {fs_[0]['trial']} {fs_[0]['mean_pnl_usd']:+.2f} USDC" if fs_ else "brak startowych")
                  + "; " + (f"najlepszy z TPE {ft_[0]['trial']} {ft_[0]['mean_pnl_usd']:+.2f} USDC" if ft_ else "brak z TPE")
                  + ".")
                a("")
        for lab, r in (("lider TPE (przesiew, ≥ 1 zamknięcie)", leader_admissible("tpe", thr)),
                       ("lider startowy (przesiew, ≥ 1 zamknięcie)", leader_admissible("startup", thr))):
            if r:
                a(f"- {lab} **{r['trial']}**: aktor {net_desc(r['actor'])}; krytyk {net_desc(r['critic'])}; "
                  f"parametrów {r['size']['actor']:,} / {r['size']['critic']:,}. PPO: {ppo_desc(r['ppo'])}.")
        a("")

    # ---- screening threshold
    if sd:
        a("## Wybór progu przesiewu (zapisany przed TPE)")
        a("")
        a(f"Reguła: {sd['rule']}")
        a("")
        a(f"Trzy najlepsze konfiguracje kalibracyjne po 6 mln: {', '.join(sd['top3_at_6M'])}; górna połowa po 2 mln: "
          f"{', '.join(sd['upper_half_at_2M'])}. Warunek {'spełniony' if sd['condition_met'] else 'niespełniony'} → "
          f"próg **{sd['threshold']:,}**. Zgodność rankingów (Spearman): "
          + ", ".join(f"{_mln(k.split('_vs_')[0])} vs {_mln(k.split('_vs_')[1])} {v:+.3f}" for k, v in sd["spearman"].items()) + ".")
        a("")
        a("Słabość: 11 z 12 konfiguracji kalibracyjnych nie otworzyło po 6 mln żadnej pozycji (PnL 0,00), więc „top 3” "
          "po 6 mln wynika głównie z reguły remisu (wcześniejsza próba). Ta decyzja jest słabo poparta danymi.")
        a("")
        a("| kalibracja | PnL 2 mln | PnL 4 mln | PnL 6 mln | zamknięcia 6 mln |")
        a("|---|---|---|---|---|")
        for t in plan["calibration"]["trials"]:
            r = by[t]
            a(f"| {t} | {_f(r[f'pnl_usd_{THR[0]}'])} | {_f(r[f'pnl_usd_{THR[1]}'])} | {_f(r[f'pnl_usd_{FULL}'])} | "
              f"{r[f'closes_{FULL}']} |")
        a("")

    # ---- full budget
    if fn:
        a("## Pełny budżet (24 konfiguracje) i reguła zerowych zamknięć")
        a("")
        a(f"Reguła: {fn['rule']}. Dopuszczonych: **{fn['n_admissible']}**; do finału idzie do 8 najlepszych.")
        a("")
        a("| konfiguracja | pochodzenie | PnL 4 mln | zamkn. 4 mln | PnL 6 mln | zamkn. 6 mln | dopuszczona |")
        a("|---|---|---|---|---|---|---|")
        for x in fn["full_budget_ranking"]:
            r = by[x["trial"]]
            org = "kalibracja" if r["calibration"] else ("TPE" if r["origin"] == "tpe" else "startowa")
            a(f"| {x['trial']} | {org} | {_f(r[f'pnl_usd_{THR[1]}'])} | {r[f'closes_{THR[1]}']} | {_f(x['pnl_usd'])} | "
              f"{x['closes']} | {'tak' if x['admissible'] else 'nie'} |")
        a("")

    # ---- finalists
    if fin_rows:
        a("## Finaliści: trzy ziarna, pełny budżet 6 021 120 decyzji, lipcowe replaye")
        a("")
        a("Ziarno 37 pochodzi z badania; ziarna 38 i 39 to treningi od zera z tą samą konfiguracją. FLAT = 0,00 USDC. "
          "Sharpe i Sortino z dziennych zwrotów × √365.")
        a("")
        a("| konfiguracja | średni PnL | najgorsze ziarno | 37 | 38 | 39 | prowizje | obrót | zamknięcia | likwidacje | "
          "czas w pozycji | Sharpe | Sortino |")
        a("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for r in fin_rows:
            ps = r["per_seed"]
            if r["mean_pnl_usd"] is None:
                done = [s for s in ("37", "38", "39") if ps[s] is not None]
                a(f"| {r['trial']} | w toku (gotowe ziarna: {', '.join(done) or '–'}) | | | | | | | | | | | |")
                continue
            m = lambda k: _mean([ps[s][k] for s in ("37", "38", "39")])  # noqa: E731
            a(f"| {r['trial']} | **{r['mean_pnl_usd']:+.2f}** | {r['worst_seed_pnl_usd']:+.2f} | "
              f"{ps['37']['pnl_usd']:+.2f} | {ps['38']['pnl_usd']:+.2f} | {ps['39']['pnl_usd']:+.2f} | "
              f"{m('fees_usd'):.2f} | {m('turnover_usd'):,.0f} | {m('closes'):.1f} | {m('liquidations'):.1f} | "
              f"{m('time_in_position'):.1%} | {_f(m('sharpe'))} | {_f(m('sortino'))} |")
        a("")
        a("Wartości prowizji, obrotu, zamknięć, likwidacji, czasu w pozycji, Sharpe i Sortino to średnie z trzech ziaren; "
          "pełne wartości każdego ziarna są w `reports/rl_ppo_study_v1/finalists.json`.")
        a("")
        a("| konfiguracja | ziarno | PnL | prowizje | obrót | zamknięcia (agent / SL-TP) | odwrócenia | likwidacje (rynek / "
          "skarbiec / luka) | czas w pozycji | Sharpe | Sortino |")
        a("|---|---|---|---|---|---|---|---|---|---|---|")
        for r in fin_rows:
            for s in ("37", "38", "39"):
                e = r["per_seed"][s]
                if e is None:
                    continue
                a(f"| {r['trial']} | {s} | {e['pnl_usd']:+.2f} | {e['fees_usd']:.2f} | {e['turnover_usd']:,.0f} | "
                  f"{e['closes']} ({e['closes_agent']} / {e['closes_trigger']}) | {e['reversals']} | {e['liquidations']} "
                  f"({e['liq_market_fills']} / {e['liq_vault']} / {e['liq_gap']}) | {e['time_in_position']:.1%} | "
                  f"{_f(e['sharpe'])} | {_f(e['sortino'])} |")
        a("")

    # ---- liquidations
    a("## Likwidacje w replayach")
    a("")
    a(f"We wszystkich {lq['replays']} lipcowych replayach: replayów z likwidacją {lq['with_liquidation']}, likwidacji "
      f"{lq['liquidations']}; zleceń likwidacyjnych wykonanych na rynku {lq['market_fills']}, przejęć przez skarbiec "
      f"{lq['vault']}, luk przez zero (przybliżenie ADL) {lq['gap_adl_approx']}, niedobór (bad debt) "
      f"{lq['bad_debt_usd']:.2f} USDC.")
    if lq["examples"]:
        a("")
        a("| konfiguracja | ziarno | po | PnL | likwidacje | rynek | skarbiec | luka |")
        a("|---|---|---|---|---|---|---|---|")
        for x in lq["examples"][:30]:
            a(f"| {x['trial']} | {x['seed']} | {_mln(x['at'])} | {x['pnl_usd']:+.2f} | {x['liquidations']} | "
              f"{x['market_fills']} | {x['vault']} | {x['gap']} |")
    a("")

    # ---- data schedule
    sc = chk.get("schedule", {})
    if sc:
        a("## Dane: wspólny harmonogram fragmentów")
        a("")
        a(f"Trening używa {plan['n_train_fragments']} fragmentów całego okresu przed holdoutem. Każda konfiguracja "
          "dostaje te same fragmenty w tej samej kolejności i z tymi samymi kwotami decyzji; liczba środowisk i długość "
          "rolloutu zmieniają tylko sposób zbierania danych.")
        a("")
        a("| próg | odwiedzin fragmentów | różnych fragmentów | rozkład krótkiej (128 środowisk) = długiej (2048) |")
        a("|---|---|---|---|")
        for T, v in sc["thresholds"].items():
            k1, k2 = f"B128_{T}", f"B2048_{T}"
            eq = sc["distribution_by_fragment"].get(k1) == sc["distribution_by_fragment"].get(k2)
            a(f"| {int(T):,} | {v['visits_touched']} | {v['fragments_touched']} | {'tak' if eq else 'nie'} |")
        a("")
        a(f"Na poziomie pojedynczych minut przy 2 mln różni się {sc['minute_level_differences_at_2M_short_vs_long']:,} "
          f"decyzji: {sc['minute_level_note']}. Pełny rozkład na fragmenty: `checks.json` → `schedule`.")
        a("")
        d6 = sc["distribution_by_fragment"].get(f"B128_{FULL}", {})
        if d6:
            a("Rozkład po 6 mln (decyzje na fragment, identyczny dla krótkiej i długiej konfiguracji):")
            a("")
            a("| fragment | decyzje | fragment | decyzje | fragment | decyzje |")
            a("|---|---|---|---|---|---|")
            items = sorted(d6.items())
            for i in range(0, len(items), 3):
                cells = []
                for k, v in items[i:i + 3]:
                    cells += [k, f"{v:,}"]
                cells += [""] * (6 - len(cells))
                a("| " + " | ".join(cells) + " |")
            a("")

    # ---- time
    a("## Czas i zasoby")
    a("")
    if bench:
        a("Pomiar przed badaniem (jeden proces): ")
        a("")
        a("| konfiguracja | decyzji/s | zbieranie [s] | aktualizacje [s] | replay [s] |")
        a("|---|---|---|---|---|")
        for name_b, b in bench.get("cases", {}).items():
            a(f"| {name_b} | {b['decisions_per_s']:,.0f} | {b['collect_s']} | {b['update_s']} | {b.get('replay_s')} |")
        a("")
    a(f"W badaniu: 3 workery, każdy z limitem {plan.get('bench', {}).get('gpu_fraction', 0.307)} pamięci GPU i 6 wątkami "
      "silnika. Zbieranie rolloutów (silnik Rust) i aktualizacje sieci (GPU, bf16) liczone osobno w `run.json` każdego "
      "treningu.")
    a("")

    # ---- amendments
    a("## Zmiany i zdarzenia w trakcie")
    a("")
    for x in amend:
        a(f"- `{x['_file']}`: " + (x.get("why") or x.get("bug") or "") + " Zmiana: " + (x.get("change") or x.get("fix") or "")
          + " Wpływ: " + (x.get("effect") or x.get("effect_on_results") or ""))
        if x.get("trigger"):
            a(f"  Zdarzenie: {x['trigger']}")
    a("")

    a("## Kontrole przed startem")
    a("")
    names = {"liquidation": "likwidacja (pełne, częściowe, ponowienie, skarbiec, luka, saldo wolne, suma nagród)",
             "replay_vs_train": "replay = środowisko treningowe", "time_shift": "przesunięcie czasu i dostępność sygnałów",
             "networks": "sieci (kolejność sekwencji, przyczynowość)", "schedule": "harmonogram danych",
             "resume": "wznawianie bit w bit", "wiring": "każdy parametr wpływa na trening",
             "smoke": "smoke test (różne rodziny aktora i krytyka, odtworzenie aktora z checkpointu)"}
    for k, v in names.items():
        a(f"- {v}: {'zaliczona' if chk.get(k, {}).get('passed') else 'NIE'}")
    a("")
    a("## Ścieżki")
    a("")
    a(f"- raport: `reports/rl_ppo_study_v1.md`, tabele `reports/rl_ppo_study_v1/` (trials.json, finalists.json, plan.json)")
    a(f"- badanie: `{P.OUT}` (plan.json, ledger.json, decisions/, amendments/, logs/)")
    a(f"- Optuna: `{P.OUT / 'optuna.db'}` (study SQLite)")
    a(f"- checkpointy: `{P.OUT / 'runs'}/<konfiguracja>/s<ziarno>/ckpt_<decyzje>.pt` (+ metrics_*.parquet, run.json)")
    a("- kod: worktree `TrilevelOptTrader-rlp`, gałąź `rl/ppo-study-v1` (bez commita)")
    a("")
    (REPORT.parent / "rl_ppo_study_v1.md").write_text("\n".join(L_), encoding="utf-8")
    print(json.dumps({"report": str(REPORT.parent / "rl_ppo_study_v1.md"), "finished": st["finished"],
                      "configs": len(L["trials"]), "runs": ts["runs"], "decisions": ts["decisions"],
                      "wall_h": ts["wall_h"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
