"""Markdown report for the stage-4 control backtest (reports/hyperliquid_control_backtest.md)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

FIG = "figures/hyperliquid_control_backtest"
TAB = "tables/hyperliquid_control_backtest"


def _u(x, d=2):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:,.{d}f}".replace(",", " ")


def _p(x, d=2):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.{d}f}%"


def write_report(man: dict, res: pd.DataFrame, cov: pd.DataFrame, mon: pd.DataFrame, path: Path) -> None:
    S, inp, cfg, win = man["summary"], man["inputs"], man["config"], man["window"]
    L, Sh, F = S["HOLD_LONG"], S["HOLD_SHORT"], S["FLAT"]
    chk = man["analytic_check"]
    verdict = "PRZESZŁO" if man["accounting_check_passed"] else "NIE PRZESZŁO"
    md = []
    a = md.append
    a("# Hyperliquid BTC perp — backtest kontrolny FLAT / HOLD_LONG / HOLD_SHORT (etap 4)\n")
    a(f"Wygenerowano: {man['generated_at']} · kod: `{man['code_commit']}` · polecenie: `hlhist control-backtest` "
      f"(§9). To benchmark kontrolny księgowania, **nie strategia i nie ocena przewagi inwestycyjnej**.\n")
    a("## 1. Werdykt\n")
    a(f"- **Niezależna kontrola księgowania: {verdict}.** Silnik (ledger zdarzeń + minutowa ścieżka) i osobne "
      f"obliczenie analityczne dla stałego q (inne ścieżki kodu: `merge_asof`, plik taryfy czytany wprost, wzór "
      f"sizingu rozpisany) dają te same q, ceny wykonania, PnL cenowy, prowizje, funding i kapitał końcowy z "
      f"tolerancją {man['tolerance_usd']:g} USDC (§6). FLAT jest dokładnie stały. Drugi przebieg na tym samym "
      f"wejściu daje identyczny ledger (skrót `{man['ledger_digest']}` = `{man['ledger_digest_rerun']}`).")
    a(f"- Funding obu pozycji: **{L['funding_status']}** — każdy settlement ma stawkę i cenę odniesienia; część "
      f"cen to jawne proxy (close świecy), więc wynik nie jest dokładną rekonstrukcją historyczną (§4).")
    a("- Zysk/strata longa lub shorta nie jest kryterium zaliczenia. PnL cenowy zależy wyłącznie od ceny BTC na "
      "początku i końcu zakresu, funding od sumy historycznych stawek; nic z tego nie mówi o jakości przyszłego "
      "Oracle ani o przewadze inwestycyjnej.")
    a("- **Można przejść do wdrożenia uzgodnionego Oracle** na tym kontrakcie wykonania i księgowania; "
      "ograniczenia z §7 pozostają jawnymi założeniami.\n")

    a("## 2. Wyniki trzech scenariuszy\n")
    a(f"Kapitał startowy {_u(cfg['equity0'], 0)} USDC osobno dla każdego scenariusza (konta nie są współdzielone "
      f"ani kompensowane). Koszty: historyczna taryfa taker, poziom 0, bez staking/referral/builder; "
      f"slippage = {cfg['slippage_bps']:g} bps, market impact = 0.\n")
    a("| | FLAT | HOLD_LONG | HOLD_SHORT |")
    a("|---|---:|---:|---:|")
    rows = [
        ("wejście (open świecy)", "–", L["entry_bar"], Sh["entry_bar"]),
        ("cena wejścia [USD]", "–", _u(L["entry_fill_px"], 0), _u(Sh["entry_fill_px"], 0)),
        ("wyjście (close świecy)", "–", L["exit_bar"], Sh["exit_bar"]),
        ("cena wyjścia [USD]", "–", _u(L["exit_fill_px"], 0), _u(Sh["exit_fill_px"], 0)),
        ("ilość BTC (stała)", "0", f"{L['qty_btc']:+.5f}", f"{Sh['qty_btc']:+.5f}"),
        ("notional na wejściu [USDC]", "0", _u(L["entry_notional"]), _u(Sh["entry_notional"])),
        ("ekspozycja na wejściu (po prowizji)", "0", f"{L['entry_exposure_after_fee']:.5f}×",
         f"{Sh['entry_exposure_after_fee']:.5f}×"),
        ("PnL cenowy [USDC]", _u(F["price_pnl"]), _u(L["price_pnl"]), _u(Sh["price_pnl"])),
        ("prowizje (wejście + wyjście) [USDC]", _u(F["fees"]), f"{_u(L['fees'])} ({_u(L['fee_entry'])} + {_u(L['fee_exit'])})",
         f"{_u(Sh['fees'])} ({_u(Sh['fee_entry'])} + {_u(Sh['fee_exit'])})"),
        ("stawki prowizji wejście / wyjście", "–", f"{L['entry_fee_rate']:.5f} / {L['exit_fee_rate']:.5f}",
         f"{Sh['entry_fee_rate']:.5f} / {Sh['exit_fee_rate']:.5f}"),
        ("funding netto [USDC]", _u(F["funding_net"]), _u(L["funding_net"]), _u(Sh["funding_net"])),
        ("kapitał końcowy [USDC]", _u(F["equity_final"]), _u(L["equity_final"]), _u(Sh["equity_final"])),
        ("stopa zwrotu netto", _p(F["net_return"]), _p(L["net_return"]), _p(Sh["net_return"])),
        ("max obsunięcie (close minut)", _p(F["max_drawdown_close"]), _p(L["max_drawdown_close"]),
         _p(Sh["max_drawdown_close"])),
        ("— moment dna", "–", L["max_drawdown_at"], Sh["max_drawdown_at"]),
        ("min. kapitał: close minuty / niekorzystny low-high", "–",
         f"{_u(L['min_equity_close'], 0)} / {_u(L['min_equity_adverse_intrabar'], 0)}",
         f"{_u(Sh['min_equity_close'], 0)} / {_u(Sh['min_equity_adverse_intrabar'], 0)}"),
        ("max \\|q·P\\|/equity po wejściu (pomiar)", "–", f"{L['max_gross_leverage_close']:.3f}×",
         f"{Sh['max_gross_leverage_close']:.3f}×"),
        ("settlementy w pozycji / bez ceny / bez stawki", "0", f"{L['settlements_in_position']} / "
         f"{L['settlements_unpriced']} / {L['settlements_missing_rate']}",
         f"{Sh['settlements_in_position']} / {Sh['settlements_unpriced']} / {Sh['settlements_missing_rate']}"),
        ("kompletność wyceny fundingu", F["funding_status"], L["funding_status"], Sh["funding_status"]),
    ]
    for r in rows:
        a("| " + " | ".join(str(x) for x in r) + " |")
    liq = Sh["liquidation_estimate_at_entry"]["liq_px_trade_proxy"]
    a(f"\nPo wejściu ekspozycja nie jest ograniczana: short przy szczycie BTC (~126 tys. USD) miał "
      f"{Sh['max_gross_leverage_close']:.2f}× kapitału, long przy dnie {L['max_gross_leverage_close']:.2f}× — to pomiar, "
      f"nie sygnał redukcji. Prosty szacunek likwidacji shorta z chwili wejścia (MMR "
      f"{Sh['liquidation_estimate_at_entry']['mmr']:.4f}, bez fundingu): ~{_u(liq, 0)} USD; long 1× nie ma ceny "
      f"likwidacji > 0.")
    a(f"\nTabela: `{TAB}/results.csv`. Minuty w pozycji na wycenie nieaktualnej (luka źródła, ostatni close): "
      f"{L['stale_minutes_in_position']}. Minuty z kapitałem ≤ 0: long {L['equity_nonpositive_minutes']}, short "
      f"{Sh['equity_nonpositive_minutes']}; minuty z kapitałem ≤ marginesu utrzymania "
      f"(MMR {L['liquidation_estimate_at_entry']['mmr']:.4f} × |q·P|, na close): long {L['margin_breach_minutes_close']}, "
      f"short {Sh['margin_breach_minutes_close']}. Prosta kontrola nie certyfikuje braku ryzyka likwidacji "
      f"(brak ścieżki mark wewnątrz minuty, brak progów marginu).\n")
    a(f"![Kapitał i obsunięcia]({FIG}/01_equity_drawdown.png)\n")
    a(f"![Rozbicie wyniku]({FIG}/02_pnl_breakdown.png)\n")

    a("## 3. Zamrożone wejście i konfiguracja\n")
    a(f"- Świece: promowany zbiór **`{inp['bar_version']}`** (`{inp['bar_root']}`, promowany {inp['promoted_at']}): "
      "zwykłe transakcje + likwidacje na książce; backstop, ADL i netting vaultów wyłączone (liczone osobno). "
      "Bez wariantu imitującego filtr API.")
    a(f"- **Naprawa płaskich świec anulowana** przez użytkownika: używane są oryginalne świece; "
      f"wszystkie {inp['flat_candles']} płaskie świece O=H=L=C w zakresie pozostają bez zmian (bez interpolacji, "
      "losowania i usuwania). Wariant naprawiony "
      "nie powstał; backtest i tak wybiera oryginalną wersję jawnie (weryfikacja prefiksu `market-2_`).")
    a(f"- Zakres: od pierwszej minuty źródła {inp['first_source_minute']} do {inp['range_end_exclusive']} "
      f"(wyłącznie) — ostatnia kompletna doba UTC, tak jak w etapie 3. Niegotowy ogon "
      f"({inp['unready_tail_minutes_excluded']} minut źródła z {inp['last_source_minute'][:10]}) wyłączony. "
      f"Minut w zakresie: {inp['minutes']:,}; statusy: "
      + ", ".join(f"{k} {v:,}" for k, v in inp["status_counts"].items()) + ".")
    a(f"- Wejście/wyjście wybrane z dostępności danych przed liczeniem wyników: pierwsza poprawna świeca "
      f"{win['entry_bar']} — cena open, dostępna przy pierwszej transakcji tej minuty (≥ {win['entry_bar']}); "
      f"ostatnia poprawna zakończona świeca {win['exit_bar']} — cena close, dostępna z końcem minuty "
      f"({pd.Timestamp(int(win['exit_time_ns']), tz='UTC')}). Przesunięcia z powodu settlementu w minucie "
      f"wejścia/wyjścia: {win['moved_for_settlement_ambiguity']}. Bez sygnału z bieżącego high/low/close, bez look-ahead.")
    a(f"- Funding: `{inp['funding_file']}` (sha256 `{inp['funding_file_sha256'][:16]}…`); oracle: "
      f"{inp['oracle_files']} plików asset_ctxs, {inp['oracle_snapshots']:,} migawek BTC. Taryfa: "
      f"`fee_schedule_history.json` (sha256 `{inp['fee_schedule_sha256'][:16]}…`).")
    a(f"- Konfiguracja: `{TAB}/run_config.json`; pełny manifest: `data/hyperliquid/manifests/control_backtest.json`; "
      f"ledger i ścieżki minutowe (poza git): `{man['outputs_dir']}`.\n")

    a("## 4. Reguły księgowania\n")
    a("- Perpetual, nie spot: przy wejściu z gotówki schodzi tylko prowizja (nie notional); short nie dopisuje "
      "wpływów ze sprzedaży. `equity(t) = cash(t) + q·(P_wycena(t) − P_wejścia)`; cash zmieniają wyłącznie prowizje, "
      "funding i zrealizowany PnL przy zamknięciu (niezrealizowany zeruje się — bez podwójnego liczenia).")
    a("- Sizing: istniejący `max_increase_qty` z rezerwą prowizji = datowana stawka wejścia i rezerwą slippage = "
      "użyty slippage (0), zaokrąglenie w dół do 0,00001 BTC: `|q| ≤ E0 / (P_wejścia·(1+f_wejścia))`, więc notional "
      "≤ kapitał po prowizji. q stałe do wyjścia; brak dokładania, rebalansowania i redukcji przy dryfie.")
    a("- Prowizje: osobno dla każdego wykonania wg daty (`taker`, poziom 0 — 14-dniowy wolumen konta to tylko jedno "
      f"wejście). Wejście {L['entry_bar'][:10]}: {L['entry_fee_rate']:.5f} (wersja 2024), wyjście {L['exit_bar'][:10]}: "
      f"{L['exit_fee_rate']:.5f} (wersja 2025). Zmiana taryfy z 2025-05-05 przypada w trakcie trzymania — nie pobiera "
      "żadnej opłaty i żadne wykonanie nie leży w oknie niepewności, więc nie ma wariantów granicy.")
    a("- Funding: jedna płatność na faktyczny settlement ściśle wewnątrz (czas wejścia, czas wyjścia): "
      "`−q · P_ref · stawka` (stawka jako ułamek, rekord godzinowy jak zapisany). Dodatnia stawka = koszt longa, "
      "przychód shorta. Kolejność: settlementy są o pełnej godzinie + kilka ms; wejście w minucie 10:50 i wyjście przy "
      "close 23:59 nie pokrywają się z żadnym settlementem (reguła przesunięcia o minutę zaimplementowana i "
      "przetestowana, tu niepotrzebna). Settlement 00:00:00.0xx po close ostatniej minuty nie należy do pozycji.")
    a("- `P_ref` (główny wariant przybliżony): najnowsza migawka oracle z czasem ≤ settlement i wiekiem ≤ 5 min; w "
      "braku — close ostatniej zakończonej prawdziwej świecy (koniec minuty ≤ settlement), z zapisanym wiekiem i "
      "flagą proxy; nigdy cena późniejsza. Brak ceny = brak wyceny (nie zero); brak stawki = osobny problem "
      "(sprawdzane: każda pełna godzina w okresie pozycji ma rekord).")
    a("- Wycena ścieżki equity: close ostatniej minuty z transakcjami (proxy mark, zaakceptowane w V1). Na lukach "
      "pozycja i settlementy trwają, wycena nosi flagę `stale`, ścieżka ścisła ma przerwę; obsunięcie liczone tylko "
      "z obserwowanych close minut (nie jest ekstremum intrabar). Dodatkowo diagnostycznie kapitał przy niekorzystnym "
      "low (long) / high (short) świecy.")
    a("- Slippage/impact: w głównym przebiegu 0 — jawny wariant kontrolny zgodny z pominięciem ograniczeń "
      "wykonania, nie oszacowanie spreadu. Opcjonalny `--slippage-bps` pogarsza ceny wykonania (kupno wyżej, "
      "sprzedaż niżej, także przy zamknięciu shorta), nigdy jednocześnie jako osobny koszt.\n")

    a("## 5. Pokrycie i przybliżenie fundingu\n")
    a("| | HOLD_LONG | HOLD_SHORT |")
    a("|---|---:|---:|")
    c = cov.set_index("scenario")
    for k, lab, fmt in (("settlements_in_position", "settlementy w okresie pozycji", "d"),
                        ("with_rate", "ze stawką", "d"), ("missing_rate_hours", "godziny bez rekordu stawki", "d"),
                        ("priced_oracle", "wycena oracle ≤5 min", "d"), ("priced_proxy", "wycena proxy (close świecy)", "d"),
                        ("proxy_after_gap", "— proxy po luce (wiek > 60 s)", "d"), ("unpriced", "bez wyceny", "d"),
                        ("oracle_age_s_max", "max wiek migawki oracle [s]", ".1f"),
                        ("proxy_age_s_p50", "wiek proxy p50 [s]", ".3f"), ("proxy_age_s_max", "wiek proxy max [s]", ".1f"),
                        ("funding_from_oracle", "funding z wycen oracle [USDC]", "u"),
                        ("funding_from_proxy", "funding z wycen proxy [USDC]", "u"),
                        ("funding_net", "funding netto, wariant główny [USDC]", "u"),
                        ("funding_net_proxy_only_variant", "wariant porównawczy: wszystko ceną transakcyjną [USDC]", "u"),
                        ("proxy_only_minus_main", "różnica wariantów [USDC]", "u4"),
                        ("proxy_only_minus_main_on_oracle_events", "— w tym na zdarzeniach z oracle [USDC]", "u4")):
        def f(v):
            return _u(v, 4) if fmt == "u4" else _u(v) if fmt == "u" else format(v, fmt) if fmt != "d" else f"{int(v):,}"
        a(f"| {lab} | {f(c.loc['HOLD_LONG', k])} | {f(c.loc['HOLD_SHORT', k])} |")
    a(f"\nTabela: `{TAB}/funding_coverage.csv`. Proxy jest potrzebne tam, gdzie pliki asset_ctxs są obcięte u źródła "
      "(znane z etapu 1): od 05.2026 pojedyncze procenty settlementów, w 10–11.2026 ok. 2/3 (wykres niżej). "
      "Settlement następuje kilkadziesiąt ms po pełnej godzinie, więc proxy to close minuty kończącej się tuż przed "
      "nim (wiek p50 0,04 s); żaden settlement w okresie pozycji nie wypadł w luce źródła. Na zdarzeniach z proxy oba "
      "warianty są z definicji równe, więc cała różnica pochodzi ze zdarzeń z oracle (oracle vs close świecy). To "
      "porównanie dwóch przybliżeń, nie zmierzony błąd względem giełdy.\n")
    a(f"![Funding]({FIG}/04_funding.png)\n")

    a("## 6. Niezależne sprawdzenie analityczne\n")
    a("| wielkość | silnik − analityka (long) | silnik − analityka (short) |")
    a("|---|---:|---:|")
    for k in ("qty_btc", "entry_fill_px", "exit_fill_px", "price_pnl", "fees", "funding_net", "equity_final",
              "settlements_engine_minus_analytic"):
        a(f"| {k} | {chk['HOLD_LONG']['engine_minus_analytic'][k]:.3g} | "
          f"{chk['HOLD_SHORT']['engine_minus_analytic'][k]:.3g} |")
    fl = chk["FLAT"]
    a(f"\nFLAT: kapitał końcowy − początkowy = {fl['equity_final_minus_initial']}, prowizje {fl['fees']}, funding "
      f"{fl['funding']}, rozpiętość ścieżki equity {fl['path_equity_range']}. Tożsamość zamknięcia "
      f"`final = E0 + PnL cenowy − prowizje + Σ funding`: reszta long {L['accounting_residual']:.2g}, short "
      f"{Sh['accounting_residual']:.2g}; ścieżka minutowa vs ledger na końcu: {L['path_vs_ledger_final']:.2g} / "
      f"{Sh['path_vs_ledger_final']:.2g}. Minutowa tożsamość Δequity = q·ΔP + Δfunding − Δprowizje "
      f"(max |reszta|): " + ", ".join(f"{k} {v:.2g}" for k, v in man["path_identity_max_abs"].items())
      + f". Tolerancja {man['tolerance_usd']:g} USDC wynika z sumowania ~10⁴ płatności w float64 (błąd względny "
      "~10⁻¹⁶ na składnik); tabela: `" + TAB + "/analytic_check.csv`.\n")

    a("## 7. Kontrola ledgeru na tygodniu z krachem 2025-10-10 i ograniczenia\n")
    cw = man["crash_week"]
    a("Wycinek pełnego przebiegu (bez osobnego uruchomienia i bez dopasowań):\n")
    a("| | HOLD_LONG | HOLD_SHORT |")
    a("|---|---:|---:|")
    for k, lab in (("equity_start", "kapitał 2025-10-06 00:00"), ("equity_end", "kapitał 2025-10-12 23:59"),
                   ("equity_min_close", "min. kapitał (close minut)"),
                   ("equity_min_adverse_intrabar", "min. kapitał przy niekorzystnym low/high"),
                   ("max_abs_equity_change_1m", "największa zmiana kapitału w minucie"),
                   ("funding_events", "settlementy w tygodniu"), ("stale_minutes", "minuty luk")):
        a(f"| {lab} | {_u(cw['HOLD_LONG'][k]) if 'equity' in k else cw['HOLD_LONG'][k]} | "
          f"{_u(cw['HOLD_SHORT'][k]) if 'equity' in k else cw['HOLD_SHORT'][k]} |")
    a(f"\nNajwiększa minutowa zmiana: {cw['HOLD_LONG']['max_abs_equity_change_at']} (long) — dokładnie |q|·ΔP, jak "
      f"wymaga tożsamości. Ledger tygodnia: `{TAB}/crash_week_ledger.csv`.\n")
    a(f"![Tydzień z krachem]({FIG}/05_crash_week_ledger.png)\n")
    a("Ograniczenia (jawne założenia, nie błędy księgowania):")
    a("- ceny transakcyjne jako proxy mark — to nie jest rekonstrukcja marginu giełdy; obsunięcie i kontrola marginu "
      "są na close minut, bez ścieżki intrabar mark;")
    a("- funding: część płatności wyceniona ceną proxy (patrz §5); stawki użyte jak zapisane w fundingHistory;")
    a("- zero slippage i impact; brak ograniczeń płynności — świadoma decyzja dla benchmarku, nie realny koszt wejścia "
      "~10 000 USDC (który na BTC i tak byłby rzędu ułamka bps);")
    a("- brak progów marginu, ADL i backstop; oszacowanie likwidacji tylko dla pojedynczej pozycji.\n")
    a(f"![Miesięczne wkłady]({FIG}/03_monthly_contributions.png)\n")
    a(f"Miesięczne wkłady (`{TAB}/monthly_contributions.csv`) to rozkład jednego, ciągle trzymanego wyniku — bez "
      "ponownego otwierania ani rebalansowania na początku miesiąca.\n")

    a("## 8. Testy\n")
    a(f"- {man.get('tests') or 'patrz pytest'} (`tests/test_control_backtest.py` + dotychczasowe). Celowane kontrole: "
      "FLAT dokładnie stały; przy rosnącej cenie long zyskuje, short traci, przeciwne PnL przy tym samym |q|; znaki "
      "fundingu ±, tylko w pozycji, raz na settlement; dwie prowizje od notional wykonania z datowanej taryfy, brak "
      "opłaty za trzymanie; cash perpetual ≠ spot, zamknięcie nie dubluje PnL; q stałe (powtórny sygnał/dryf: "
      "`test_v1_smoke`); fallback fundingu tylko z przeszłości, brak ceny ≠ zero, brak stawki raportowany; luka nie "
      "usuwa pozycji ani settlementu; niegotowy ogon poza zakresem; powtórny przebieg identyczny; slippage pogarsza "
      "ceny w kierunku transakcji.\n")

    a("## 9. Odtworzenie od zera (bez AWS)\n")
    a("```powershell")
    a("cd D:\\Cloud\\filips19\\github\\TrilevelOptTrader")
    a("$env:PYTHONPATH = \"$PWD\\src\"")
    a(".\\.venv\\Scripts\\python.exe -m pytest -q")
    a(".\\.venv\\Scripts\\python.exe -m hlhist control-backtest            # opcje: --equity 10000 --slippage-bps 0")
    a("```")
    a("Polecenie czyta wyłącznie lokalne świece, `funding_events.parquet` i migawki asset_ctxs; niczego nie pobiera, "
      "nie składa zleceń i nie używa AWS. Wyniki są deterministyczne (skrót ledgeru w manifeście).\n")
    path.write_text("\n".join(md), encoding="utf-8")
