"""reports/student_market_only_repair_20261112.md from the artefacts of the run (nothing is recomputed)."""
from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

from .. import common as C

REPORT = C.ROOT / "reports" / "student_market_only_repair_20261112.md"
REMOVED = [
    ("8 kolumn konta w głowie (is_long, is_short, log1p czasu w pozycji, pozostały hold / h_min, pozostałe sloty / K, "
     "log1p tempa budżetu, pozostały czas okresu, zwrot pozycji)", "głowa przyjmuje tylko embedding; forward(x)",
     "test 1, 6"),
    ("stan konta referencji w przykładach uczących", "X = wyłącznie okna rynku", "test 2"),
    ("wsparcie tylko z legalną alternatywą KEEP (bez minut wymuszonego KEEP)", "wszystkie minuty [warm, L − 1]",
     "test 2"),
    ("CE maskowana stronami osiągalnymi nauczyciela", "CE po trzech klasach", "test 4"),
    ("wykonanie z K, h_min i maskami akcji nauczyciela", "wykonawca bez K / h_min (nieograniczone otwarcia, "
     "fizyczna minuta)", "test 7, 11"),
    ("J z trajektorii filtrowanej ograniczeniami", "J z surowej serii docelowych pozycji (open t + 1)", "test 9"),
    ("oceny decyzji / preferencje decyzji (stan konta nauczyciela, legalne akcje)", "wstrzymane", "—"),
]


def _j(p: Path):
    return json.loads(Path(p).read_text(encoding="utf-8")) if Path(p).exists() else None


def _f(x, d=4):
    return "—" if x is None else (f"{x:.{d}f}" if isinstance(x, float) else str(x))


def _tests(rd: Path) -> str:
    f = rd / "tests_junit.xml"
    if not f.exists():
        return "wynik testów nie zapisany"
    r = ET.parse(f).getroot()
    s = r if r.tag == "testsuite" else r.find("testsuite")
    t, fl, er, sk = (int(s.get(k, 0)) for k in ("tests", "failures", "errors", "skipped"))
    return f"{t - fl - er - sk}/{t} zaliczone, {fl} błędów asercji, {er} błędów, {sk} pominiętych ({s.get('timestamp', '')})"


def build(cfg: dict, rd: Path) -> str:
    plan, sel = _j(rd / "plan.json"), _j(rd / "selection.json")
    prep = _j(rd / "inputs" / "prepare.json") or {}
    inp = _j(rd / "inputs" / "f4_h120" / "inputs.json") or {}
    fam = _j(rd / "family_table.json")
    L = []
    w = L.append
    status = ("COMPLETE" if (rd / "campaign_complete.json").exists() else
              "SELECTION_FROZEN" if sel else "COMPARISON_RUNNING" if plan else "PREPARED")
    w("# Naprawa Studenta: wejścia wyłącznie rynkowe (2026-11-12)\n")
    w(f"Protokół `{cfg['protocol_version']}`, run `{rd.name}`, status **{status}**. Kontrakt "
      "[`docs/student_market_only_contract.md`](../docs/student_market_only_contract.md), config "
      "`configs/student_market_only_20261112.json`. Holdout 2026-08-01…2026-11-03 był wcześniej oglądany i teraz, z "
      "decyzji użytkownika, jest kryterium wyboru: wybór jest **eksploracyjny**, nie niezależnym ani ślepym "
      "potwierdzeniem. PnL nie bierze udziału w wyborze.\n")
    w("Zakres: zadanie *historia rynku → docelowa pozycja Oracle'a (FLAT / LONG / SHORT)*. Oceny decyzji i preferencje "
      "decyzji (dawne T2 / T3) są wstrzymane. Kampania `c4d3541dc211` (`COMPLETE_NO_SIGNAL`) dotyczy protokołu "
      "zależnego od konta i ograniczeń nauczyciela; jej ranking nie jest tu przenoszony.\n")
    # 1
    w("## 1. Usunięte kanały i testy niezależności\n")
    w("| Dawny kanał | Teraz | Test |\n| --- | --- | --- |")
    for a, b, c in REMOVED:
        w(f"| {a} | {b} | {c} |")
    w(f"\nTesty `tests/test_student_market_only.py`: {_tests(rd)}. Historyczne 26 testów "
      "(`tests/test_neural_students.py`) dotyczą dawnej ścieżki i nie są dowodem poprawności nowej.\n")
    # 2
    c = prep.get("counts", {})
    ls = prep.get("legacy_support", {})
    w("## 2. Wejścia i trening\n")
    if c:
        aud = inp.get("audit", {})
        w(f"- Cechy: zamrożony BASE+ f4_h120 (`{inp.get('features_spec')}`), **{c['n_features']} kolumn**: "
          f"15 BASE + {', '.join(f'{k} {v}' for k, v in aud.get('generator_columns', {}).items())}. Audyt nazw kolumn "
          f"i parametrów generatorów: {'OK' if aud.get('ok') else 'BŁĄD'}; kolumn konta w X: 0.")
        w(f"- Trening: wiersze decyzji [{c['first_row']}, {c['last_row']}] = {c['first_minute_utc']} … ostatnia "
          f"etykieta {c['last_label_minute_utc']}: **{c['support_rows']:,} minut**, wyłączenia: {c['excluded_rows']} "
          f"({c['exclusion_rule']}); z niewykonalnym open t + 1: {c['rows_next_open_not_executable']:,} (zostają). "
          f"Klasy: {', '.join(f'{k} {v:,}' for k, v in c['class_rows'].items())}; zmiany etykiety: {c['label_changes']}.")
        w(f"- Dawny protokół miał {ls.get('support_rows'):,} minut wsparcia (usuwał {ls.get('forced_keep_rows_removed'):,} "
          "minut wymuszonego KEEP) — tylko do kontroli różnicy, nie do fitu.")
        w(f"- Sygnatura danych: `{json.dumps(prep.get('signature'))}`.")
        w("- Pełna lista kolumn i pochodzenie: `inputs/f4_h120/inputs.json` (provenance).\n")
    # 3
    if plan:
        w("## 3. Porównanie: 20 konfiguracji × checkpointy 3 / 6 / 12 (holdout)\n")
        w("J niższe = lepsze; seria surowa. `ev` = zdarzenia predykcji / referencji, `m5` = dopasowane w ±5 min.\n")
        w("| Konfiguracja | szer. | param. | pass | J | L_pos | F1_TOL5 | ev | m5 | J wyk. | transakcje | PnL USDC |")
        w("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        n_done = 0
        for sp in plan["specs"]:
            ev = _j(rd / "compare" / "fits" / sp["id"] / "evals.json")
            if not ev:
                w(f"| {sp['id']} | {sp['width']} | {sp['params']:,} | — | NOT_RUN | | | | | | | |")
                continue
            n_done += 1
            for e, r in ev["evals"].items():
                m, x = r["metrics"], r["economics"]
                w(f"| {sp['id']} | {sp['width']} | {sp['params']:,} | {e} | {m['J']:.4f} | {m['L_position']:.4f} | "
                  f"{m['tol5']['f1']:.4f} | {m['events_student']}/{m['events_ref']} | {m['tol5']['matched']} | "
                  f"{r['metrics_executed']['J']:.4f} | {x['trades']} | {x['pnl_usdc']:+,.0f} |")
        w(f"\nUkończone fity: {n_done}/20.\n")
        w("Kontrole (holdout):\n")
        w("| Kontrola | J | L_pos | F1_TOL5 | ev | m5 | transakcje | PnL USDC |\n| --- | --- | --- | --- | --- | --- | --- | --- |")
        for cid in ("CONST_FLAT", "CONST_LONG", "CONST_SHORT", "LGBM15_POSITION"):
            r = _j(rd / "compare" / "controls" / cid / "holdout.json")
            if r:
                m, x = r["metrics"], r["economics"]
                w(f"| {cid} | {m['J']:.4f} | {m['L_position']:.4f} | {m['tol5']['f1']:.4f} | "
                  f"{m['events_student']}/{m['events_ref']} | {m['tol5']['matched']} | {x['trades']} | {x['pnl_usdc']:+,.0f} |")
        w("")
    # 4 / 5
    if sel:
        wi = sel["winner"]
        sp = wi["spec"]
        w("## 4. Zwycięzca według J holdoutu\n")
        w(f"**{wi['id']}, checkpoint {wi['epoch']}**: J {wi['J']:.4f}, L_position {wi['L_position']:.4f}, F1_TOL5 "
          f"{wi['F1_TOL5']:.4f}; rodzina {sp['family']}, okno {sp['L']}, szerokość {sp['width']}, głębokość "
          f"{sp['depth']}, pole recepcyjne {sp['receptive_field']}, {sp['params']:,} parametrów. Wybór zamrożony "
          f"{sel['frozen_at']} (sha `{sel['sha256'][:16]}`), przed etapem rodziny. {sel['status_note']}.\n")
        ctl = {cid: _j(rd / "compare" / "controls" / cid / "holdout.json") for cid in
               ("CONST_FLAT", "CONST_LONG", "CONST_SHORT", "LGBM15_POSITION")}
        best = min((r["metrics"]["J"], k) for k, r in ctl.items() if r)
        w(f"Najlepsza kontrola: {best[1]} J {best[0]:.4f}; dystans zwycięzcy {wi['J'] - best[0]:+.4f} "
          "(ujemny = lepszy od kontroli). Jeśli dystans jest mały, zwycięzca to tylko najlepsza sprawdzona "
          "konfiguracja, nie potwierdzony dobry predyktor.\n")
        r = _j(rd / "compare" / "fits" / wi["id"] / f"holdout_ep{wi['epoch']}.json")
        if r:
            x = r["economics"]
            w("## 5. Ekonomia tych samych zapisanych predykcji (nie zmienia zwycięzcy)\n")
            w(f"PnL netto {x['pnl_usdc']:+,.2f} USDC ({x['pnl_pct']:+.2f} %), equity {x['equity_final']:,.2f}, MDD "
              f"{x['max_drawdown_close']:.4f}, opłaty {x['fees']:,.2f}, funding {x['funding']:+,.2f}, obrót "
              f"{x['turnover_usdc']:,.0f} USDC, otwarcia {x['openings']}, rzeczywiste zamknięcia {x['closes_real']}, "
              f"odwrócenia {x['reversals']}, pozycja otwarta na końcu: {x['open_side_at_end']}. Odmowy wykonania: "
              f"{x['refused_rows']} {x['refused_by_reason']}; wiersze, w których seria wykonana ≠ surowa: "
              f"{r['raw_vs_executed_rows_differ']}. sha predykcji `{r['prediction']['sha256'][:16]}`.\n")
    # 6 / 7
    if fam:
        w("## 6. Rodzina Oracle'ów (zamrożona recepta)\n")
        w("| Oracle | model | F | J trening | J holdout | L_pos | F1_TOL5 | m5 / ev ref | transakcje | PnL USDC | MDD | "
          "opłaty | funding | X ref. | status |")
        w("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for x in fam["rows"]:
            if x.get("status") == "NOT_RUN":
                w(f"| {x['oracle']} | — | | | | | | | | | | | | | NOT_RUN |")
                continue
            w(f"| {x['oracle']} | {x['model'].split(' (')[0]} | {x['n_features']} | {x['J_train']:.4f} | "
              f"{x['J_holdout']:.4f} | {x['L_position_holdout']:.4f} | {x['F1_TOL5_holdout']:.4f} | "
              f"{x['matched_tol5_holdout']}/{x['events_ref_holdout']} | {x['trades_holdout']} | "
              f"{x['pnl_usdc_holdout']:+,.0f} | {x['mdd_holdout']:.3f} | {x['fees_holdout']:,.0f} | "
              f"{x['funding_holdout']:+,.0f} | {x['reference_net_return_holdout']:+.3g} | {x['status']} |")
        p = fam["pareto"]
        w("\n## 7. Front Pareto (X = referencja Oracle'a, Y = Student; obie osie maksymalizowane)\n")
        w(f"Front: {', '.join(p.get('front', []))}. Kolano: **{p.get('knee')}** ({p.get('status')}). "
          f"{fam['pareto_note']}.\n")
    # 8
    w("## 8. Czas, zasoby, ścieżki, komendy\n")
    if plan:
        w(f"- Plan zamrożony {plan['frozen_at']}, git `{plan['git_head']}`, code key `{plan['code_key']}`, "
          f"środowisko {json.dumps(plan['environment'])}.")
        tot = 0.0
        for sp in plan["specs"]:
            tr = _j(rd / "compare" / "fits" / sp["id"] / "train.json")
            if tr:
                tot += tr.get("seconds_total", 0.0)
        w(f"- Czas treningu porównania (suma ukończonych fitów): {tot / 3600:.2f} h.")
    w(f"- Wyniki: `data/results/students/market_only/{rd.name}/` (poza gitem).")
    w("- Komendy: `scripts/run_student_market_only.ps1 -Tests | -Prepare | -First | -Compare | -Refs | -Family | "
      "-Report`; wznowienie = ta sama komenda (ukończone pliki pomijane, fit wraca z `last.pt`).\n")
    txt = "\n".join(L) + "\n"
    REPORT.write_text(txt, encoding="utf-8")
    return str(REPORT)
