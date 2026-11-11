"""Report of the L2 own-states pilot (reports/l2_own_states_pilot_20261111.md). PnL first; hand-written answers from
reports/l2_own_states_pilot_answers.md (if present) are inserted after the first table."""
from __future__ import annotations

import json
from pathlib import Path

from . import common as C
from . import ownstates as OW
from . import v2common as V

REPORT = C.ROOT / "reports" / "l2_own_states_pilot_20261111.md"
ANSWERS = C.ROOT / "reports" / "l2_own_states_pilot_answers.md"
MONTHS = ("2026-08", "2026-09", "2026-10", "2026-11")


def _j(p: Path):
    return json.loads(Path(p).read_text()) if Path(p).exists() else None


def _pos(S):
    op = S.get("open_position")
    if not op:
        return "FLAT"
    return f"{'LONG' if op['side'] > 0 else 'SHORT'} {abs(op['qty']):.5f} BTC"


def _oc(S):
    return f"{S.get('n_openings', S['n_trades'])} / {S.get('n_closes', '?')} / {_pos(S)}"


def build(cfg: dict) -> str:
    rd = OW.run_dir(cfg)
    rid = OW.run_id(cfg)
    v2 = OW.v2_dir(cfg)
    plan = _j(rd / "plan.json") or {}
    bud = _j(rd / "budget.json") or {}
    kills = _j(rd / "kills.json") or []
    L = ["# L2 uczony również na własnych stanach — pilot 30 minut (2026-11-11)\n"]
    L.append(f"Run `{rid}` (`{cfg['run']['root']}/{rid}/`, poza gitem). Config "
             "[`configs/l2_own_states_pilot.json`](../configs/l2_own_states_pilot.json), kontrakt "
             "[`docs/l2_own_states_contract.md`](../docs/l2_own_states_contract.md), kod "
             "`src/trilevel_v1/students/ownstates.py`. Baseline = zapisane modele L2 z etapu B v2 (run "
             "`107aab04d0db`), niezmienione. Semantyka końca **`mtm_v2`** (bez zamknięcia na końcu okresu, bez "
             "hipotetycznej opłaty wyjścia). Okres oceny 2026-08-01 … 2026-11-03 (94 dni, FLAT / 10 000 USDC) był "
             "już oglądany i jest użyty ponownie za zgodą użytkownika — to ocena porównawcza, **nie niezależny test "
             "końcowy**.\n")
    L.append("## 1. PnL holdoutu — przed / po\n")
    L.append("| Oracle | Status/liczba własnych stanów | PnL baseline USDC/% | PnL po dodaniu stanów USDC/% | "
             "Różnica USDC | MDD przed/po | Otwarcia / rzeczywiste wyjścia / pozycja na T |")
    L.append("| --- | --- | --- | --- | --- | --- | --- |")
    res = {}
    for o in cfg["oracles"]:
        d = rd / "oracles" / o
        s = _j(d / "status.json") or {"status": "NOT_STARTED"}
        b = _j(v2 / "B" / "variants" / cfg["inputs"]["baseline_variant"].format(oracle=o) / "result.json")
        n = _j(d / "model_l2_own_states" / "result.json")
        res[o] = (s, b, n)
        Sb = b["summary"]
        own = s.get("own") or {}
        stt = f"**{s.get('status')}**, N_S = {s.get('N_S', own.get('states_complete', 0))} / " \
              f"{own.get('states_planned', '?')} plan."
        pb = Sb["equity_final"] - Sb["equity0"]
        if n and "summary" in n:
            Sn = n["summary"]
            pn = Sn["equity_final"] - Sn["equity0"]
            L.append(f"| {o} | {stt} | {pb:+,.2f} / {100 * Sb['net_return']:+.2f}% | {pn:+,.2f} / "
                     f"{100 * Sn['net_return']:+.2f}% | {pn - pb:+,.2f} | {100 * Sb['max_drawdown_close']:.2f}% / "
                     f"{100 * Sn['max_drawdown_close']:.2f}% | {_oc(Sb)} → {_oc(Sn)} |")
        else:
            L.append(f"| {o} | {stt} | {pb:+,.2f} / {100 * Sb['net_return']:+.2f}% | brak modelu | — | "
                     f"{100 * Sb['max_drawdown_close']:.2f}% / — | {_oc(Sb)} → — |")
    L.append("")
    if ANSWERS.exists():
        L.append(ANSWERS.read_text(encoding="utf-8").strip() + "\n")
    # ---- economics ----
    ctr = (_j(v2 / "A" / "controls" / "controls.json") or {}).get("controls", {})
    L.append("## 2. Rozbicie wyniku (jedno ciągłe konto na wariant, MTM na T)\n")
    L.append("| wariant | PnL cenowy zreal. | PnL cenowy niezreal. | prowizje | funding | kapitał końcowy | "
             + " | ".join(MONTHS) + " |")
    L.append("|---|---:|---:|---:|---:|---:|" + "---:|" * len(MONTHS))

    def econ(name, S):
        ms = {m["month"]: m["equity_end"] - m["equity_start"] for m in S.get("months", [])}
        L.append(f"| {name} | {S.get('realized_price_pnl', 0):+,.2f} | {S.get('unrealized_price_pnl', 0):+,.2f} | "
                 f"{S['fees']:,.2f} | {S['funding']:+,.2f} | {S['equity_final']:,.2f} | "
                 + " | ".join(f"{ms[k]:+,.0f}" if k in ms else "—" for k in MONTHS) + " |")
    for o in cfg["oracles"]:
        s, b, n = res[o]
        econ(f"{o} L2 baseline", b["summary"])
        if n and "summary" in n:
            econ(f"{o} L2_own_states", n["summary"])
    if "HOLD_LONG" in ctr:
        econ("kontrola HOLD_LONG (v2 A, ta sama wycena MTM)", ctr["HOLD_LONG"]["summary"])
    L.append("\nKażdy wiersz to osobny rachunek; wierszy nie sumujemy. Miesiące: zmiana kapitału (mark na close "
             "ostatniej minuty miesiąca; ostatni miesiąc kończy się kapitałem końcowym).\n")
    L.append("Transakcje (wejście → wyjście / wycena):\n")
    import polars as pl
    for o in cfg["oracles"]:
        s, b, n = res[o]
        for nm, dd in (("baseline", v2 / "B" / "variants" / cfg["inputs"]["baseline_variant"].format(oracle=o)),
                       ("L2_own_states", rd / "oracles" / o / "model_l2_own_states")):
            f = dd / "trades.parquet"
            if not f.exists():
                continue
            t = pl.read_parquet(f)
            cols = [c for c in ("side", "qty", "entry_time_ns", "exit_time_ns", "entry_px", "exit_px", "status", "net")
                    if c in t.columns]
            rows = []
            for r in t.select(cols).to_dicts():
                import datetime as dt
                et = dt.datetime.fromtimestamp(r["entry_time_ns"] / 1e9, dt.timezone.utc).strftime("%Y-%m-%d %H:%M")
                xt = (dt.datetime.fromtimestamp(r["exit_time_ns"] / 1e9, dt.timezone.utc).strftime("%Y-%m-%d %H:%M")
                      if r.get("exit_time_ns") else "T (MTM)")
                rows.append(f"{'LONG' if r['side'] > 0 else 'SHORT'} {et} @ {r.get('entry_px')} → {xt}"
                            f"{' @ ' + str(r.get('exit_px')) if r.get('exit_px') else ''} ({r.get('status')})")
            L.append(f"- {o} {nm}: " + ("; ".join(rows) if rows else "brak transakcji"))
    L.append("")
    # ---- own states ----
    L.append("## 3. Własne stany: plan, wyceny, kompletność\n")
    L.append("| Oracle | kandydaci | stany plan. | kompletne | niekompletne | zapytania plan. / unikalne | cache "
             "(duplikaty) | próby (w tym retry) | statusy wycen (unikalne) | poza pasmem | koniec wycen |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|")
    for o in cfg["oracles"]:
        d = rd / "oracles" / o
        spj = _j(d / "sample_plan.json") or {}
        s = res[o][0]
        own = s.get("own") or {}
        if not own:
            L.append(f"| {o} | {spj.get('candidates', '—')} | {spj.get('states_planned', '—')} | — | — | "
                     f"{spj.get('queries_planned', '—')} / {spj.get('queries_unique', '—')} | — | — | — | — | "
                     f"{s.get('status')} |")
            continue
        qe = own.get("queries_end") or {}
        L.append(f"| {o} | {spj.get('candidates')} | {own['states_planned']} | {own['states_complete']} | "
                 f"{own['states_incomplete']} | {own['queries_planned']} / {own['queries_unique']} | "
                 f"{own['cache_hits_in_plan']} | {own['attempts']} ({own['retried']} retry) | "
                 f"{own['query_status_unique']} | {own['out_of_band_queries']} | {qe.get('stop')} |")
    L.append("")
    for o in cfg["oracles"]:
        d = rd / "oracles" / o
        spj = _j(d / "sample_plan.json") or {}
        own = res[o][0].get("own") or {}
        ro = _j(d / "rollout.json") or {}
        cs = _j(d / "cost_sample.json")
        if ro:
            L.append(f"- **{o}** rollout baseline'u na calibration (in-sample, diagnostyka): {ro.get('openings')} "
                     f"otwarć, {ro.get('closes_real')} rzeczywistych zamknięć, otwarta pozycja na końcu: "
                     f"{ro.get('open_at_end')}; minuty LONG {ro.get('minutes_long')}, SHORT {ro.get('minutes_short')}; "
                     f"kontrole stanu {ro.get('state_check', {}).get('ok')}, księgowanie vs kernel "
                     f"{ro.get('booking_vs_kernel_rel', float('nan')):.1e}.")
        if spj:
            L.append(f"  Grupy planu: {spj.get('groups')}; kompletne wg grup: {own.get('complete_by_group')}.")
        if cs:
            L.append(f"  Pierwsza próbka kosztu ({cs['states']} stanów, {cs['queries']} zapytań): przygotowanie granic "
                     f"{cs['relaxed_bounds_seconds']:.1f} s, zapytania {cs['query_seconds']:.1f} s, statusy "
                     f"{cs['status']}.")
    L.append("")
    # ---- training mixture ----
    L.append("## 4. Mieszanina treningowa 50 / 50\n")
    L.append("| Oracle | N_H | N_S | suma wag H | suma wag S | udział S | wiersze H / S per głowa (waga) |")
    L.append("|---|---:|---:|---:|---:|---:|---|")
    for o in cfg["oracles"]:
        n = res[o][2]
        if not (n and "train" in n):
            s = res[o][0]
            L.append(f"| {o} | {s.get('N_H', '—')} | {s.get('N_S', 0)} | — | — | — | {s.get('status')} |")
            continue
        t = n["train"]
        hd = "; ".join(f"{h}: {v['teacher_rows']} / {v['own_rows']} ({v['teacher_weight']:,.1f} / {v['own_weight']:,.1f})"
                       for h, v in t["weights_by_head"].items())
        L.append(f"| {o} | {t['N_H']} | {t['N_S']} | {t['weights_total']['teacher']:,.2f} | "
                 f"{t['weights_total']['own']:,.2f} | {t['share_own']:.4f} | {hd} |")
    L.append("\nWagi: w_H = 0,5 / k_i, w_S = 0,5 · (N_H / N_S) / k_i na legalną parę stan–akcja poza KEEP; suma = N_H "
             "(jak baseline z wagą 1/k), bez normalizacji per głowa. Parametry LightGBM identyczne z zapisanym "
             "baseline'em (sprawdzane), model fitowany od zera raz na Oracle'a.\n")
    # ---- cost ----
    L.append("## 5. Czas i pamięć (limit 1800 s / 32 GB, zegar kumulowany)\n")
    L.append(f"- Zużyty czas produkcyjny: **{bud.get('spent_seconds', 0):.0f} s z {bud.get('limit_seconds', 1800):.0f} s**; "
             f"szczyt RAM drzewa procesów {bud.get('peak_tree_rss_gb', 0):.1f} GB; status zegara {bud.get('status')}; "
             f"uruchomienia workera {bud.get('worker_launches', 0)}.")
    if kills:
        L.append(f"- Przerwania watchdogiem: {[(k.get('reason'), round(k.get('spent', 0), 1), (k.get('inflight') or {}).get('portion')) for k in kills]}.")
    else:
        L.append("- Przerwania watchdogiem: brak.")
    sh = _j(rd / "timing_shared.json") or {}
    L.append(f"- Wczytanie wspólnych danych (sumarycznie po sesjach): {sh.get('load_shared', 0):.1f} s.")
    L.append("\n| Oracle | " + " | ".join(("wejścia", "kontrola baseline", "rollout", "próbka", "granice", "zapytania",
                                           "retry", "złożenie", "kontrola refitu", "refit", "replay holdoutu")) + " |")
    L.append("|---|" + "---:|" * 11)
    for o in cfg["oracles"]:
        tm = _j(rd / "oracles" / o / "timing.json") or {}
        L.append(f"| {o} | " + " | ".join(f"{tm.get(k, 0):.1f}" for k in (
            "load_inputs", "baseline_check", "rollout", "sampling", "relaxed_bounds", "queries", "retries", "assemble",
            "baseline_refit_check", "refit", "holdout_replay")) + " |")
    for o in cfg["oracles"]:
        bj = _j(rd / "oracles" / o / "band.json")
        if bj:
            L.append(f"- {o} granice relaksacji: " + "; ".join(
                f"{x['seconds']:.1f} s, {x['bytes'] / 1e9:.1f} GB (pasmo −{x['band_down']}/+{x['band_up']} wokół r_S), "
                f"RSS {x['rss_gb']:.1f} GB" for x in bj["sessions"]))
    L.append("")
    # ---- checks ----
    L.append("## 6. Kontrole\n")
    for o in cfg["oracles"]:
        d = rd / "oracles" / o
        bc, br = _j(d / "baseline_check.json"), _j(d / "baseline_refit_check.json")
        n = res[o][2] or {}
        L.append(f"- {o}: replay zapisanego baseline'u obecnym kodem: {bc and bc['ok']} (rel {bc and bc['rel']:.1e}, "
                 f"decyzje równe {bc and bc['actions_equal']}); ścieżka fitu odtwarza baseline z samego H: "
                 f"{br and br['ok']}; predykcje kernel vs biblioteka (nowy model): "
                 f"{(n.get('prediction_check') or {}).get('ok')}; ograniczenia K/h_min i księgowanie: "
                 f"{n.get('checks')}.")
    L.append("")
    L.append("## 7. Zakres interpretacji\n")
    L.append("- Jedna runda, jeden refit na Oracle'a, dwa Oracle'e; holdout nie jest niezależny. Różnica PnL to wynik "
             "jednego ciągłego rachunku na 94 dniach — przy 1–3 transakcjach jest bardzo wrażliwa na pojedyncze "
             "decyzje i nie jest dowodem skuteczności ani nieskuteczności metody.")
    L.append("- Próbka własnych stanów jest celowo dobraną mieszanką do uczenia (czas / LONG / SHORT), nie bezstronną "
             "próbą do pomiaru PnL.")
    L.append("- Status PARTIAL_SAMPLE oznacza model z mniejszą niż planowana liczbą kompletnych stanów; brak modelu z "
             "powodu kosztu nie dowodzi nieskuteczności metody.\n")
    L.append("## 8. Komendy\n")
    L.append("```powershell\nscripts\\run_l2_own_states.ps1 -Tests     # celowane testy\n"
             "scripts\\run_l2_own_states.ps1 -Run       # przebieg / resume (zegar 1800 s nie jest otwierany ponownie)\n"
             "scripts\\run_l2_own_states.ps1            # status\n"
             "scripts\\run_l2_own_states.ps1 -Report    # odtworzenie raportu z artefaktów\n```\n")
    L.append(f"Plan zamrożony: commit `{plan.get('git_head')}`, klucz kodu `{plan.get('code_key')}`, "
             f"{plan.get('frozen_at')}.\n")
    txt = "\n".join(L)
    REPORT.write_text(txt, encoding="utf-8")
    return txt
