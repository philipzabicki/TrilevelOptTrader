"""Report of the v4 rescore: reports/rl_mlp_oracle_v4_rescore.md and reports/rl_mlp_oracle_v4_rescore/seeds.csv."""
from __future__ import annotations

import json
from pathlib import Path

import polars as pl

from . import closed_score as CS
from . import mlp_oracle4_rescore as R

REPORT = Path("reports/rl_mlp_oracle_v4_rescore.md")
CSV = Path("reports/rl_mlp_oracle_v4_rescore/seeds.csv")
SEEDS = R.SEEDS
FOCUS = (46, 70, 76, 83)


def u(x) -> str:
    return "—" if x is None else f"{x:,.2f}".replace(",", " ")


def side(s: int) -> str:
    return {1: "LONG", -1: "SHORT", 0: "—"}[int(s)]


def status_pl(ok: bool) -> str:
    return "dopuszczalna" if ok else "niedopuszczalna"


def csv_rows(r: dict) -> list:
    out = []

    def add(kind, t, src):
        for s in SEEDS:
            v = t["seeds"][s]
            out.append({"trial": t["number"], "kind": kind, "source": src, "seed": int(s),
                        "old_pnl_usdc": round(v["old_pnl_usdc"], 6), "new_score_usdc": round(v["score_usdc"], 6),
                        "closes": v["closes"], "openings": v["openings"], "fees": round(v["fees"], 6),
                        "funding_closed": round(v["funding_closed"], 6), "funding_open": round(v["funding_open"], 6),
                        "funding_open_counted": round(v["funding_open_counted"], 6),
                        "realized_price_closed": round(v["realized_price_closed"], 6),
                        "open_side_at_end": side(v["open_side"]), "unrealized_open_not_counted":
                        round(v["unrealized_open"], 6), "seed_has_close": v["closes"] >= CS.MIN_CLOSES,
                        "trial_status": t["status"], "trial_value_usdc": None if t["value"] is None else
                        round(t["value"], 6), "trial_accounting_mean_usdc": round(t["accounting_mean"], 6),
                        "new_place": t.get("place"), "old_place": t.get("old_place")})
    for t in r["trials"]:
        add("v4", t, t["phase"])
    add("v3_ref", r["reference_t82"], "v3 trial 82, outside the budget")
    return out


def seed_table(t: dict) -> list:
    L = ["| seed | stary PnL (mtm_v2) | **nowy wynik** | zamknięcia | otwarcia | opłaty | funding zamkniętych | "
         "funding otwartej (liczony) | PnL ceny zamkniętych | otwarta na końcu | niezrealizowany (nieliczony) |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in SEEDS:
        v = t["seeds"][s]
        L.append(f"| {s} | {u(v['old_pnl_usdc'])} | **{u(v['score_usdc'])}** | {v['closes']} | {v['openings']} | "
                 f"{u(v['fees'])} | {u(v['funding_closed'])} | {u(v['funding_open'])} ({u(v['funding_open_counted'])})"
                 f" | {u(v['realized_price_closed'])} | {side(v['open_side'])} | {u(v['unrealized_open'])} |")
    return L


def write() -> None:
    r = json.loads((R.OUT / "rescore.json").read_text(encoding="utf-8"))
    T = {t["number"]: t for t in r["trials"]}
    CSV.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(csv_rows(r), infer_schema_length=None).write_csv(CSV)
    adm = sorted((t for t in r["trials"] if t["admissible"]), key=lambda t: t["place"])
    inad = [t for t in r["trials"] if not t["admissible"]]
    zero_all = [t["number"] for t in inad if t["min_closes"] == 0 and len(t["violating_seeds"]) == 3]
    part = [t for t in inad if len(t["violating_seeds"]) < 3]
    w = T[r["winner"]] if r["winner"] is not None else None
    ref = r["reference_t82"]
    ref_place = 1 + sum(1 for t in adm if t["value"] > ref["value"]) if ref["admissible"] else None
    old_win = min(r["trials"], key=lambda t: t["old_place"])
    best_inad = max(inad, key=lambda t: (t["accounting_mean"], -t["number"])) if inad else None
    L = [
        "# Ponowna ocena prób v4 wybranych przez stary cel TPE: wynik zamkniętych pozycji i twarda reguła zamknięć",
        "",
        "Polecenie użytkownika z 2026-11-28. Gałąź `study/mlp-oracle-v4-rescore` (worktree `TrilevelOptTrader-mlp4r`) "
        "od `study/mlp-oracle-v4` `4ff6524`, bez merge. Kod: `src/trilevel_v1/rl/closed_score.py` (punktacja i reguła "
        "dopuszczalności), `mlp_oracle4_rescore.py` (przeliczenie), `mlp_oracle4_rescore_report.py` (ten raport); "
        "testy `tests/test_rl_closed_score.py`. Bez treningu i bez nowego HPO.",
        "",
        "**To jest ponowna ocena prób zaproponowanych przez stary cel TPE** (średni PnL mtm_v2 z wyceną otwartej "
        "pozycji). Kolejne propozycje TPE w v4 zależały od starego wyniku, więc zbiór 100 prób nie jest próbą "
        "optymalizacji nowego celu. Okres oceny to nadal okres selekcji ekonomicznej v4, "
        "**[2026-08-01 00:00, 2026-11-03 00:00) UTC**, oglądany już wcześniej. To nie jest test poza próbą.",
        "",
        "## Wyniki w skrócie",
        "",
        f"- Odtworzenie: **{r['reproduced_seeds']}/{r['seeds_total']}** seedów (100 prób × 3 + próba 82 z v3 × 3) "
        "dokładnie odtwarza zapisane transakcje i wyniki v4, także FLAT.",
        f"- **Dopuszczalnych prób: {r['admissible']}/100** (każdy z seedów 37, 38, 39 ma ≥ {CS.MIN_CLOSES} "
        f"rzeczywiste zamknięcie). Niedopuszczalnych {100 - r['admissible']}: {len(zero_all)} bez zamknięć na "
        f"wszystkich trzech seedach, {len(part)} z naruszeniem na jednym lub dwóch seedach.",
        f"- **FLAT pobiło {r['admissible_beat_flat']}/{r['admissible']} dopuszczalnych prób.** FLAT ma wynik "
        f"księgowy {u(r['flat']['score_usdc'])} USDC i 0 zamknięć, więc sam jest niedopuszczalny. Porównanie z FLAT "
        "dotyczy jego wyniku księgowego.",
    ]
    if w:
        L.append(f"- **Prowadzi po korekcie: próba {w['number']}** ({w['phase']}), średni wynik **{u(w['value'])} "
                 f"USDC** (seedy 37 / 38 / 39: " + " / ".join(u(w["seeds"][s]["score_usdc"]) for s in SEEDS) +
                 f"; zamknięcia " + " / ".join(str(w["closes"][s]) for s in SEEDS) + f"). Według starego celu była "
                 f"na miejscu {w['old_place']} ({u(w['old_value'])} USDC). Prowadzi wśród prób ze stratą. To "
                 "nie jest model do wdrożenia.")
    else:
        L.append("- **Brak zwycięzcy:** żadna próba nie jest dopuszczalna.")
    L += [
        f"- Stary zwycięzca, próba {old_win['number']}, i cała grupa 28 prób z remisem 1 933.57 USDC to stała pozycja "
        "LONG bez zamknięcia. Po korekcie mają −282.59 USDC na seed (opłata wejścia 4.50 i funding −278.09) i są "
        "niedopuszczalne.",
        f"- **Próba 82 z v3** (poza budżetem): {status_pl(ref['admissible'])}, średnio **{u(ref['value'])} USDC** "
        f"(stary wynik {u(ref['old_value'])}). Wśród dopuszczalnych prób v4 zajęłaby miejsce {ref_place} z "
        f"{r['admissible'] + 1}.",
    ]
    if best_inad:
        L.append(f"- Najwyższy wynik księgowy wśród niedopuszczalnych ma próba {best_inad['number']} "
                 f"({u(best_inad['accounting_mean'])} USDC). Służy tylko do diagnostyki i nie wchodzi do rankingu.")
    L += [
        "",
        "## 1. Reguła punktacji",
        "",
        "Koniec okresu zostawia ostatnią pozycję otwartą (mtm_v2, bez wymuszonego zamknięcia). Wynik jednego "
        "replayu:",
        "",
        "```",
        "  zrealizowany PnL ceny zamkniętych pozycji (przed opłatami i fundingiem)",
        "− wszystkie faktycznie pobrane opłaty (wejście każdej pozycji, także otwartej; wyjście zamkniętych)",
        "+ funding netto zamkniętych pozycji",
        "+ min(0, funding netto ostatniej otwartej pozycji)",
        "```",
        "",
        "- Zamknięcie liczy się tylko wtedy, gdy wynika z decyzji modelu i zostało wykonane w okresie. Należą tu "
        "wyjście do FLAT (`fill_exit`) i zamknięcie starej strony przy odwróceniu (`fill_reverse_close`). Nowa "
        "strona po odwróceniu jest osobną pozycją. W mtm_v2 nie ma zamknięć terminalnych (sprawdzane).",
        "- Zmiana ceny otwartej pozycji wnosi zero, także gdy jest ujemna. Jej funding netto to suma zaksięgowanych "
        "obciążeń i uznań od wejścia do końca okresu. Liczy się tylko część ujemna.",
        "- Pola ledgera (`replay.trades`): `realized` to PnL ceny samego wyjścia (`sim._apply_fill`; opłata "
        "księgowana osobno). `entry_fee` / `exit_fee` to pobrane kwoty. `funding` to suma wycenionych przepływów "
        "ściśle między wejściem a wyjściem albo końcem okresu. Żadne z nich nie jest polem netto, więc opłaty ani "
        "funding nie są odejmowane dwa razy. Opłata wejścia jest odejmowana raz.",
        f"- Kontrole na każdym seedzie (tolerancja {r['tolerance_usdc']:g} USDC, ustalona przed przeliczeniem): suma "
        "opłat, fundingu, PnL zrealizowanego i niezrealizowanego jest zgodna z podsumowaniem replayu. Tożsamość: "
        "wynik = PnL mtm_v2 − niezrealizowany PnL otwartej − max(0, jej funding).",
        "",
        "**Twarda reguła zamknięć.** Próba jest dopuszczalna, gdy każdy z seedów 37, 38 i 39 ma co najmniej jedno "
        "rzeczywiste zamknięcie. Wynikiem dopuszczalnej próby jest średnia z trzech seedów (remis → wcześniejsza "
        "próba). Próba z naruszeniem jest **niedopuszczalna**, bez miejsca i poniżej każdej dopuszczalnej, także "
        "stratnej. Cały okres we FLAT i jedno otwarcie do końca dostają tę samą karę. Wynik księgowy zostaje do "
        "diagnostyki. Dla kolejnego study reguła jest zapisana jako ograniczenie Optuny "
        "(`closed_score.set_optuna_constraint`: `Trial.set_constraint(\"min_closes\", 1 − min zamknięć)`, "
        "dopuszczalne ≤ 0). Odczytują je TPE i `Study.best_trial` w Optunie 5.0.0. `constraints_func` jest w tej "
        "wersji przestarzałe. Test sprawdza, że próba z najwyższą wartością i zerem zamknięć nie zostaje "
        "`best_trial`.",
        "",
        "## 2. Przeliczenie i kontrola odtworzenia",
        "",
        "Zapisane `trades.parquet` i `result.json` mają transakcje i sumy replayu, ale nie rozbijają PnL ceny, opłat "
        "i fundingu na pozycje. Dlatego każdy seed odtworzono z zapisanej predykcji. Sha256 predykcji sprawdzono z "
        "`result.json`. Strony to argmax z zapisu, a wykonanie i księgowanie przeszło przez kod v4 bez zmian "
        "(`evaluate.execute`, `replay.py` mtm_v2, ta sama siatka rynku). Każdy seed musiał dokładnie odtworzyć "
        "zapisane wejścia, wyjścia, strony i flagi terminalne oraz PnL, opłaty, funding, liczbę transakcji, "
        "otwarcia, zamknięcia i odwrócenia. Tak było na "
        f"{r['reproduced_seeds']}/{r['seeds_total']} seedach i FLAT. Odrzucenia wykonawcy, czyli żądania "
        "nielegalne w danej minucie i zastąpione KEEP, należą do wykonania v4 i są takie same jak w zapisie. "
        f"Czas przeliczenia {r['wall_s']:.0f} s na CPU, bez treningu.",
        "",
        "## 3. Próby 46, 70, 76, 83 i próba 82 z v3",
        "",
        "Kwoty w USDC na rachunku 10 000. Kolumna „funding otwartej” podaje sumę, a w nawiasie część wliczoną "
        "(min(0, ·)). Niezrealizowany PnL otwartej pozycji pokazano tylko do diagnostyki.",
        "",
    ]
    for n in FOCUS:
        t = T[n]
        L += [f"### Próba {n} ({t['phase']})", "",
              f"Stary średni PnL {u(t['old_value'])} (miejsce {t['old_place']}). Status: **{status_pl(t['admissible'])}**"
              + (f", wynik {u(t['value'])}, miejsce {t['place']}" if t["admissible"] else
                 f"; seedy bez zamknięcia: {', '.join(t['violating_seeds'])}; wynik księgowy (diagnostyka) "
                 f"{u(t['accounting_mean'])}") + ".", ""] + seed_table(t) + [""]
    L += [f"### Próba 82 z v3 (poza budżetem, protokół v4)", "",
          f"Stary średni PnL {u(ref['old_value'])}. Status: **{status_pl(ref['admissible'])}**"
          + (f", wynik {u(ref['value'])}" if ref["admissible"] else "") + ".", ""] + seed_table(ref) + [""]
    L += ["Próba 82 z v3 nie jest próbą 82 z ledgera v4. Próba 82 v4 jest "
          f"{status_pl(T[82]['admissible'])} (" + ("wynik " + u(T[82]["value"]) if T[82]["admissible"] else
                                                   "seedy bez zamknięcia: " + ", ".join(T[82]["violating_seeds"]))
          + ") i jest w tabeli pełnej.", ""]
    L += [
        "## 4. Wszystkie próby",
        "",
        "Miejsce nowe nadano tylko dopuszczalnym próbom. Pełna tabela per seed, z opłatami i fundingiem, jest w "
        "`reports/rl_mlp_oracle_v4_rescore/seeds.csv`.",
        "",
        "| próba | źródło | stary PnL s37 / s38 / s39 | stary średni | stare miejsce | nowy s37 / s38 / s39 | "
        "zamknięcia | opłaty (śr.) | status | **nowy wynik** | nowe miejsce |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for t in sorted(r["trials"], key=lambda t: CS.rank_key(t["number"], t)):
        sd = t["seeds"]
        fees = sum(sd[s]["fees"] for s in SEEDS) / 3
        L.append(f"| {t['number']} | {t['phase']} | " + " / ".join(u(sd[s]["old_pnl_usdc"]) for s in SEEDS) +
                 f" | {u(t['old_value'])} | {t['old_place']} | " + " / ".join(u(sd[s]["score_usdc"]) for s in SEEDS)
                 + " | " + " / ".join(str(sd[s]["closes"]) for s in SEEDS) + f" | {u(fees)} | "
                 f"{status_pl(t['admissible'])} | **{u(t['value'])}** | {t['place'] or '—'} |")
    L += [
        "",
        "## 5. Ścieżki",
        "",
        f"- Przeliczenie (lokalnie, poza Git): `{R.OUT / 'rescore.json'}` z rozbiciem każdego seeda i kontrolami "
        f"odtworzenia; log `{R.OUT / 'logs'}`.",
        f"- Źródło (tylko odczyt): run v4 `{r['v4_run']}`, ledger sha256 `{r['v4_ledger_sha256'][:16]}…`. "
        "Predykcje, transakcje i checkpointy zostają lokalnie.",
        "- Ponowienie: `python -m trilevel_v1.rl.mlp_oracle4_rescore run`, potem `report` (venv `.venv-rl`, "
        "`PYTHONPATH=src`).",
        "",
    ]
    REPORT.write_text("\n".join(L), encoding="utf-8")
    print(f"wrote {REPORT} and {CSV}")
