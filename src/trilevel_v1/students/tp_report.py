"""Report of the target pilot (reports/student_target_pilot_20261111.md, reports/tables/student_target_pilot_20261111.csv)
from the run artefacts. A block between the markers <!-- manual:start --> and <!-- manual:end --> of an existing
report is preserved (hand-written interpretation)."""
from __future__ import annotations

import json
from pathlib import Path

import polars as pl

from . import common as C

REPORT = C.ROOT / "reports" / "student_target_pilot_20261111.md"
TABLE = C.ROOT / "reports" / "tables" / "student_target_pilot_20261111.csv"
ORDER = ("L2_SAVED", "M1_POSITION", "M2_ACTION_RANK", "M3_NEXT_EVENT", "M4_CONTROL", "M4_DELAY_AUX", "M5_CONTROL",
         "M5_ROLLOUT", "CONTROL_FLAT", "CONTROL_HOLD_LONG", "CONTROL_HOLD_SHORT")
TOL = 1e-12


def _j(p: Path):
    return json.loads(Path(p).read_text()) if Path(p).exists() else None


def table(cfg: dict) -> list[dict]:
    from .tp_run import run_dir
    rd = run_dir(cfg)
    rows = []
    for o in cfg["oracles"]:
        for v in ORDER:
            if v not in cfg["matrix"][o] and not v.startswith("CONTROL_"):
                continue
            r = _j(rd / "oracles" / o / v / "result.json")
            row = {"oracle": o, "method": v, "status": r.get("status") if r else "NOT_RUN"}
            if r and "metrics" in r:
                m, e = r["metrics"], r["economics"]
                row.update({"J": m["J"], "L_position": m["L_position"], "accuracy": m["accuracy"],
                            "f1_exact": m["exact"]["f1"], "precision_tol5": m["tol5"]["precision"],
                            "recall_tol5": m["tol5"]["recall"], "f1_tol5": m["tol5"]["f1"],
                            "changes_student": m["events_student"], "changes_oracle": m["events_ref"],
                            "matched_tol5": m["tol5"]["matched"], "missed_tol5": m["missed_tol5"],
                            "extra_tol5": m["extra_tol5"], "lag_mean_tol5": m["lag_tol5"]["mean"],
                            "pnl_usdc": e["pnl_usdc"], "pnl_pct": e["pnl_pct"], "mdd": e["max_drawdown_close"],
                            "fees": e["fees"], "funding": e["funding"], "openings": e["openings"],
                            "closes_real": e["closes_real"], "reversals": e["reversals"],
                            "open_side_at_end": e["open_side_at_end"], "seconds": r.get("seconds")})
            rows.append(row)
    return rows


def verdict(new: dict, base: dict) -> str:
    """Frozen rule (contract §11.3): J drop >= 0.02 and neither component worse -> SIGNAL."""
    if new.get("J") is None or base.get("J") is None:
        return "n/a"
    dJ = new["J"] - base["J"]
    lp_ok = new["L_position"] <= base["L_position"] + TOL
    f1_ok = new["f1_tol5"] >= base["f1_tol5"] - TOL
    if dJ <= -0.02 and lp_ok and f1_ok:
        return "SIGNAL"
    if dJ < 0 and lp_ok and f1_ok:
        return "SMALL_IMPROVEMENT"
    if dJ < 0:
        return "TRADE_OFF"
    if dJ == 0 and lp_ok and f1_ok:
        return "NO_CHANGE"
    better = new["L_position"] < base["L_position"] - TOL or new["f1_tol5"] > base["f1_tol5"] + TOL
    return "WORSE_J_TRADE_OFF" if better else "WORSE"


def _f(x, nd=4):
    if x is None:
        return "–"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def build(cfg: dict) -> str:
    from .tp_run import STAGES, run_dir, run_id, stage_file
    rd = run_dir(cfg)
    rows = table(cfg)
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        pl.DataFrame(rows).write_csv(TABLE)
    plan = _j(rd / "plan.json") or {}
    bud = _j(rd / "budget.json") or {}
    stg = {s: _j(stage_file(cfg, s)) or {} for s in STAGES}
    by = {(r["oracle"], r["method"]): r for r in rows}
    L = []
    L.append("# Pilot: pięć sposobów uczenia na wyniku Oracle'a — imitacja (2026-11-11)")
    L.append("")
    L.append(f"Run `{run_id(cfg)}` (`{cfg['run']['root']}/{run_id(cfg)}/`), commit planu `{plan.get('git_head')}`, "
             f"kontrakt [docs/student_target_pilot_contract.md](../docs/student_target_pilot_contract.md), config "
             f"`configs/student_target_pilot_20261111.json`. Ocena na okresie 2026-08-01 … 2026-11-03, który był już "
             "oglądany — to porównanie na oglądanym okresie, nie niezależny test. Semantyka `mtm_v2` (bez zamknięcia na "
             "końcu). Główne kryterium: imitacja (J = 0,5·L_position + 0,5·(1 − F1_TOL5), mniejsze lepsze); PnL tylko "
             "raportowany.")
    L.append("")
    L.append("## 1. Czy któryś sposób poprawił naśladowanie Oracle'a?")
    L.append("")
    L.append("Zamrożona reguła: SIGNAL = spadek J ≥ 0,02 względem L2_SAVED i żaden składnik (L_position, F1_TOL5) "
             "nie gorszy; M4 dodatkowo względem M4_CONTROL, M5 względem M5_CONTROL. SMALL_IMPROVEMENT = mniejszy "
             "spadek bez pogorszenia składnika; TRADE_OFF = J lepsze kosztem składnika; WORSE_J_TRADE_OFF = J gorsze, "
             "jeden składnik lepszy; WORSE = J i oba składniki nie lepsze.")
    L.append("")
    L.append("| Oracle | metoda | status | ΔJ vs L2 | werdykt vs L2 | vs własna kontrola |")
    L.append("|---|---|---|---:|---|---|")
    for o in cfg["oracles"]:
        base = by.get((o, "L2_SAVED"), {})
        for v in cfg["matrix"][o]:
            if v == "L2_SAVED":
                continue
            r = by.get((o, v), {})
            ctrl = {"M4_DELAY_AUX": "M4_CONTROL", "M5_ROLLOUT": "M5_CONTROL"}.get(v)
            vc = verdict(r, by.get((o, ctrl), {})) + f" (vs {ctrl})" if ctrl else "–"
            dj = (r["J"] - base["J"]) if r.get("J") is not None and base.get("J") is not None else None
            L.append(f"| {o} | {v} | {r.get('status')} | {_f(dj)} | {verdict(r, base)} | {vc} |")
    L.append("")
    L.append("<!-- manual:start -->")
    manual = None
    if REPORT.exists():
        txt = REPORT.read_text(encoding="utf-8")
        if "<!-- manual:start -->" in txt and "<!-- manual:end -->" in txt:
            manual = txt.split("<!-- manual:start -->", 1)[1].split("<!-- manual:end -->", 1)[0].strip("\n")
    L.append(manual if manual else "_(interpretacja: uzupełniana ręcznie po przebiegu)_")
    L.append("<!-- manual:end -->")
    L.append("")
    L.append("## 2. Tabela główna (okres oceny, własny replay Studenta)")
    L.append("")
    L.append("| Oracle | metoda | status | J | błąd pozycji | F1 EXACT | P TOL5 | R TOL5 | F1 TOL5 | zmiany S/O | "
             "PnL USDC | czas s |")
    L.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        L.append(f"| {r['oracle']} | {r['method']} | {r['status']} | {_f(r.get('J'))} | {_f(r.get('L_position'))} | "
                 f"{_f(r.get('f1_exact'))} | {_f(r.get('precision_tol5'))} | {_f(r.get('recall_tol5'))} | "
                 f"{_f(r.get('f1_tol5'))} | {r.get('changes_student', '–')}/{r.get('changes_oracle', '–')} | "
                 f"{_f(r.get('pnl_usdc'), 2)} | {_f(r.get('seconds'), 1)} |")
    L.append("")
    L.append("Kontrole CONTROL_* (stałe żądanie FLAT / LONG / SHORT) są tłem: ich PnL lub zgodność jednej klasy nie "
             "jest dowodem imitacji zmian.")
    L.append("")
    L.append("## 3. Zdarzenia i ekonomia")
    L.append("")
    L.append("| Oracle | metoda | trafione TOL5 | pominięte | nadmiarowe | śr. opóźnienie (min) | dokładność minut | "
             "PnL % | MDD | opłaty | funding | otwarcia | zamknięcia | odwrócenia | strona na końcu |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        if r.get("J") is None:
            continue
        L.append(f"| {r['oracle']} | {r['method']} | {r['matched_tol5']} | {r['missed_tol5']} | {r['extra_tol5']} | "
                 f"{_f(r['lag_mean_tol5'], 2)} | {_f(r['accuracy'])} | {_f(r['pnl_pct'], 2)} | {_f(r['mdd'], 4)} | "
                 f"{_f(r['fees'], 2)} | {_f(r['funding'], 2)} | {r['openings']} | {r['closes_real']} | "
                 f"{r['reversals']} | {r['open_side_at_end']} |")
    L.append("")
    # M4
    o4 = cfg["m4_sample"]["oracle"]
    ds = _j(rd / "m4" / "delay_summary.json")
    m4a = _j(rd / "oracles" / o4 / "M4_DELAY_AUX" / "result.json") or {}
    m4c = _j(rd / "oracles" / o4 / "M4_CONTROL" / "result.json") or {}
    L.append(f"## 4. M4 — koszt zwlekania ({o4})")
    L.append("")
    if ds:
        aux = m4a.get("aux") or m4c.get("aux") or {}
        L.append(f"- Stany zaplanowane {ds['states_planned']} (8 przedziałów × 64), wartości {ds['values_planned']}; "
                 f"z referencji bez zapytania (referencja sama trzyma, D = 0 dokładnie): {ds['reference_free_values']}; "
                 f"zapytania {ds['queries_planned']}, próby {ds['attempts_total']} (pierwsze {ds['first_attempts']}, "
                 f"ponowienia {ds['retry_attempts']}), statusy {ds['query_status']}.")
        L.append(f"- Wartości dokładne {ds['values_exact']}/{ds['values_planned']}, stany kompletne "
                 f"{ds['states_complete']}, przedziały z kompletnymi stanami {ds['bins_complete']}/8; ujemne poza "
                 f"tolerancją {ds['negative_beyond_tolerance']}, wyzerowany szum {ds['negative_noise_zeroed']}.")
        L.append(f"- Dodatnie D per horyzont: {ds['positive_values']}; aktywne horyzonty {aux.get('active_horizons')}, "
                 f"b_d = {aux.get('b')}; status etykiet **{aux.get('label_status')}**.")
        qe = ds.get("queries_end") or {}
        bd = (ds.get("band") or {}).get("sessions") or [{}]
        L.append(f"- Czas: granice relaksacji {_f(bd[-1].get('seconds'), 1)} s "
                 f"({_f((bd[-1].get('bytes') or 0) / 1e9, 2)} GB), granice + zapytania "
                 f"{_f(qe.get('seconds_queries_incl_bounds'), 1)} s, zatrzymanie: {qe.get('stop')}.")
    else:
        L.append("- brak wyników etapu M4")
    if m4a.get("metrics") and m4c.get("metrics"):
        L.append(f"- M4_DELAY_AUX vs M4_CONTROL (ta sama sieć): J {m4a['metrics']['J']:.4f} vs "
                 f"{m4c['metrics']['J']:.4f}, werdykt {verdict(by[(o4, 'M4_DELAY_AUX')], by[(o4, 'M4_CONTROL')])}.")
    L.append("")
    es = _j(rd / "m5" / "es.json")
    L.append(f"## 5. M5 — uczenie trajektorii ({o4})")
    L.append("")
    if es:
        L.append(f"- Status {es['status']}, generacje {es['generations']}/12, pełne przebiegi fitness "
                 f"{es['fitness_runs']} (≤ 416), czas jednego przebiegu {es['per_run_seconds']:.3f} s, s0 = "
                 f"{es['s0']:.4g}.")
        L.append(f"- J treningowe: kontrola {es['J_train_control']:.4f} → najlepszy {es['J_train_best']:.4f} "
                 f"(kandydat {es['best_idx']}, {'zmieniony' if es['changed'] else 'bez zmiany — optymalizacja nic nie poprawiła'}); "
                 f"L_position {es['train_control']['L_position']:.4f} → {es['train_best']['L_position']:.4f}, F1_TOL5 "
                 f"{es['train_f1_tol5']['control']:.4f} → {es['train_f1_tol5']['best']:.4f}, zmiany Studenta "
                 f"{es['train_control']['events_student']} → {es['train_best']['events_student']}.")
        L.append(f"- Kontrole zgodności fitness z modułem raportującym i księgowością: {es['checks']['ok']}. Holdout nie "
                 "uczestniczył w wyborze.")
        m5r, m5c = by.get((o4, "M5_ROLLOUT"), {}), by.get((o4, "M5_CONTROL"), {})
        if m5r.get("J") is not None and m5c.get("J") is not None:
            L.append(f"- Okres oceny: M5_ROLLOUT J {m5r['J']:.4f} vs M5_CONTROL {m5c['J']:.4f} — werdykt "
                     f"{verdict(m5r, m5c)}.")
    else:
        L.append("- brak wyników etapu M5")
    L.append("")
    L.append("## 6. Czas, zasoby, odtworzenie")
    L.append("")
    ss = bud.get("stage_spent", {})
    L.append(f"- Czas produkcyjny łącznie {_f(bud.get('spent_seconds'), 1)} s z {cfg['budget']['wall_seconds']} s; "
             f"szczyt RAM drzewa procesów {_f(bud.get('peak_tree_rss_gb'), 2)} GB (limit 32); status zegara "
             f"{bud.get('status')}; uruchomienia workera {bud.get('worker_launches')}.")
    L.append("")
    L.append("| etap | limit s | zużyte s | status |")
    L.append("|---|---:|---:|---|")
    for s in STAGES:
        L.append(f"| {s} | {cfg['budget']['stages'][s]} | {_f(ss.get(s), 1)} | {stg[s].get('status', 'NOT_STARTED')} |")
    L.append("")
    L.append("- Odtworzenie: `scripts/run_student_target_pilot.ps1 -Run` (wznawia wyłącznie niewyczerpany plan; po "
             "limicie lub ukończeniu: „budget not reopened”), status: skrypt bez przełączników, raport: `-Report`.")
    L.append(f"- Wyniki (poza gitem): `{cfg['run']['root']}/{run_id(cfg)}/`; tabela: "
             "`reports/tables/student_target_pilot_20261111.csv`.")
    L.append("")
    L.append("## 7. Kontrole przygotowania")
    L.append("")
    for o in cfg["oracles"]:
        p = _j(rd / "oracles" / o / "prepare.json")
        if p:
            ck = {k: v for k, v in p["checks"].items() if k != "seconds"}
            L.append(f"- {o}: {json.dumps(ck)}")
            L.append(f"  - etykiety: {json.dumps(p['labels'])}")
    l2 = [(o, _j(rd / "oracles" / o / "L2_SAVED" / "result.json")) for o in cfg["oracles"]]
    for o, r in l2:
        if r:
            pc = r.get("prediction_check", {})
            L.append(f"- L2_SAVED {o}: equity teraz {pc.get('equity_final_now')}, zapisane {pc.get('equity_final_stored')}, "
                     f"akcje równe {pc.get('actions_equal')}, oczekiwany PnL {pc.get('pnl_expected_instruction')}.")
    L.append("")
    txt = "\n".join(L) + "\n"
    REPORT.write_text(txt, encoding="utf-8")
    return str(REPORT)
