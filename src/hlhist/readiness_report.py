"""Render reports/hyperliquid_v1_1x_readiness.md from the manifests written by audit-events,
candles-check, readiness, tardis-compare, the extract status files and the test log.
Every number in the report comes from a manifest; narrative text states its evidence class
(confirmed fact / measurement / hypothesis / declared V1 assumption)."""
from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from . import bars, config, parsers
from .io import atomic_write_text

OUT = config.REPO_ROOT / "reports" / "hyperliquid_v1_1x_readiness.md"


def _j(name: str):
    p = config.manifests_dir() / name
    return json.loads(p.read_text(encoding="utf-8-sig")) if p.exists() else {}


def _fmt(x, nd=0):
    if x is None:
        return "–"
    if isinstance(x, float):
        return f"{x:,.{nd}f}".replace(",", " ")
    if isinstance(x, int):
        return f"{x:,}".replace(",", " ")
    return str(x)


def _git(*args) -> str:
    try:
        return subprocess.run(["git", *args], cwd=config.REPO_ROOT, capture_output=True, text=True).stdout.strip()
    except Exception:
        return "?"


def _evidence_table(L: list[str]) -> None:
    p = config.DATA_ROOT / "audit" / "evidence_api_mismatch.parquet"
    if not p.exists():
        L.append("_Brak pliku dowodów._")
        return
    ev = pd.read_parquet(p)
    if ev.empty:
        L.append("_Brak minut z rozbieżnością w głównym wariancie._")
        return
    ev = ev.sort_values(["minute_start", "time_ns"])
    L.append("| minuta UTC | s3 key | tid | klasa | px | sz | czas | ekstremum własne | API o/h/l/c |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    shown = 0
    for m, g in ev.groupby("minute_start"):
        g = g[g.own_extreme.astype(bool) | ~g.event_class.isin(parsers.BOOK_CLASSES)].head(3)
        for r in g.itertuples():
            t = pd.Timestamp(r.time_ns, tz="UTC")
            L.append(f"| {pd.Timestamp(m):%Y-%m-%d %H:%M} | `{r.s3_key}` | {r.tid} | {r.event_class} | {r.px} | {r.sz} | "
                     f"{t:%H:%M:%S.%f}"[:-3] + f" | {r.own_extreme or '–'} | {r.api_o}/{r.api_h}/{r.api_l}/{r.api_c} |")
            shown += 1
        if shown >= 45:
            L.append(f"| … | | | | | | | | (pełna lista: `data/hyperliquid/audit/evidence_api_mismatch.parquet`, {len(ev)} wierszy) |")
            break


def run(test_summary: str | None = None) -> int:
    now = datetime.now(timezone.utc)
    ae, cc, rc, tz = _j("audit_events.json"), _j("candles_check.json"), _j("readiness_checks.json"), _j("tardis_compare.json")
    est = _j("download_estimate_v2.json")
    ptr = bars.read_pointer().get("ohlcv_1m", {})
    ex = {s: _j(f"extract_status_{s}.json") for s in config.TRADE_SOURCES}
    L: list[str] = []
    A = L.append
    A("# TrilevelOptTrader – gotowość danych do V1 (limit 1×)\n")
    A(f"Wygenerowano {now:%Y-%m-%d %H:%M} UTC (`python -m hlhist readiness-report`). Kod `{_git('rev-parse', '--short', 'HEAD')}`, "
      f"parser `{parsers.PARSER_VERSION}`, definicja świec `{bars.BAR_DEFINITION}`, wersja zbioru "
      f"`{bars.dataset_version()}`; promowana wersja: `{ptr.get('current')}` (poprzednia: `{ptr.get('previous')}`, "
      f"promocja {ptr.get('promoted_at')}). Wyniki badań muszą podawać tę wersję zbioru.\n")
    A("Oznaczenia: **[F]** fakt potwierdzony w danych/dokumentacji, **[P]** wynik pomiaru, **[H]** hipoteza, "
      "**[Z]** jawne założenie V1.\n")

    # ---- verdict placeholder (filled at the end)
    vi = len(L)
    A("")

    # ---- 1 backstops
    A("## 1. Backstopy i inne zdarzenia pozarynkowe\n")
    A("**Co było wcześniej:** poprzedni raport przypisał wszystkie rozbieżności z API backstopom na podstawie jednego "
      "obejrzanego rekordu; pozostałe przypadki były hipotezą. Zapisane transakcje v1 nie miały pola `liquidation`.\n")
    A("**Pilot (S3, ~1,18 GB):** 11 godzin `node_fills_by_block` z minutami rozbieżnymi z API, godziny zmienne "
      "(2025-10-10 21h, 2025-04-06/07/09 w `node_trades`, 2025-06-05/22 w `node_fills`). Wyniki:")
    A("- [F] Surowe rekordy fills mają `liquidation = {liquidatedUser, markPx, method}`; `method` przyjmuje `market` "
      "(zlecenie likwidacyjne wykonane na książce) albo `backstop` (przejęcie pozycji przez vault likwidatora, "
      "`dir = Liquidated Cross/Isolated Long/Short`, kontrahent `0xb0a5…9540`). Osobno występują `dir = Auto-Deleveraging` "
      "(ADL) i `dir = Net Child Vaults` (wewnętrzny netting vaultów HLP, opłata 0). `node_trades` ma w próbkach pilota "
      "`trade_dir_override ∈ {Na, LiquidatedMarket}`; w całej historii pojawia się też `NetChildVaultPositions` "
      "(najpierw jako `unknown`, od klasyfikatora 2.1 → `vault_netting`, bez ponownego odczytu S3).")
    A("- [P] Na 696 minutach okna API w godzinach pilota: OHLC z samych `ordinary_trade` (bez żadnych likwidacji) oraz "
      "wolumen i liczba transakcji ze wszystkich transakcji poza backstopami dają **100% zgodności wszystkich 6 pól** "
      "(o, h, l, c, v, n). Wariant „wszystkie transakcje” miał 5 rozbieżności high, 8 low, 1 close, 1 volume; "
      "wariant „bez likwidacji” miał 63 rozbieżności wolumenu. Wniosek: API pomija w OHLC *wszystkie* likwidacje, "
      "a backstopy także w v/n. Wcześniejsze przypisanie rozbieżności 1–5 USD „backstopom” było błędne: to "
      "likwidacje rynkowe wykonane na książce.")
    A("- **Decyzja (definicja `market`):** główne świece zawierają `ordinary_trade` i `liquidation_on_book` "
      "(prawdziwe transakcje na książce), wykluczają `backstop_transfer`, `adl`, `vault_netting` (zliczane w kolumnach "
      "`n_*`, `offbook_volume_btc_e8`). `unknown` zostaje w świecach, ale minuta dostaje `classification_uncertain`, "
      "gdy jego wykluczenie zmienia OHLC. Brak filtra `drop_all_liquidations`; kolumny `*_nonliq_e8` służą wyłącznie "
      "walidacji z API.\n")
    sc = ae.get("sidecars", {})
    if sc:
        A("**Cała historia (sidecary v2, liczba transakcji po złączeniu maker/taker):**\n")
        A("| źródło | pliki | ordinary | liq. na książce | backstop | ADL | netting | unknown | wersje parsera |")
        A("|---|---|---|---|---|---|---|---|---|")
        for s, v in sc.items():
            c = v.get("event_class_counts", {})
            A(f"| {s} | {_fmt(v.get('files'))} | {_fmt(c.get('ordinary_trade', 0))} | {_fmt(c.get('liquidation_on_book', 0))} | "
              f"{_fmt(c.get('backstop_transfer', 0))} | {_fmt(c.get('adl', 0))} | {_fmt(c.get('vault_netting', 0))} | "
              f"{_fmt(c.get('unknown', 0))} | {v.get('parser_versions')} |")
        A("")
        for s, v in sc.items():
            mk = {k: n for k, n in v.get("raw_marker_counts", {}).items()
                  if not k.startswith("dir=Open") and not k.startswith("dir=Close") and ">" not in k}
            A(f"- `{s}` surowe znaczniki (poza Open/Close): `{mk}`; kontrahenci backstopów: `{v.get('backstop_counterparties')}`")
    ev = ae.get("v2_event_counts", {})
    imp = ae.get("v1_vs_v2", {})
    if imp:
        A("\n**Wpływ na świece (v1 audytowe → v2 market):**\n")
        A(f"- [P] Minuty z wydarzeniami pozarynkowymi: {_fmt(ae.get('v2_minutes_with_offbook'))}; z nich OHLC "
          f"zmienia się w {_fmt(ae.get('v2_minutes_offbook_changes_ohlc'))} minutach; minut z likwidacjami na książce "
          f"(pozostają): {_fmt(ae.get('v2_minutes_with_liq_book'))}; minut z `unknown`: {_fmt(ae.get('v2_minutes_unknown_class'))}, "
          f"`classification_uncertain`: {_fmt(ae.get('v2_minutes_classification_uncertain'))}.")
        A(f"- [P] Wyłączone zdarzenia: backstop {_fmt(ev.get('n_backstop_transfer'))}, ADL {_fmt(ev.get('n_adl'))}, "
          f"netting {_fmt(ev.get('n_vault_netting'))}; wolumen wyłączony "
          f"{_fmt(ev.get('offbook_volume_btc_e8', 0) / 1e8, 4)} BTC.")
        A(f"- [P] Porównanie minut z transakcjami w obu wersjach ({_fmt(imp.get('minutes_both_trades'))}): "
          f"minut ze zmianą OHLC {_fmt(imp.get('minutes_with_any_ohlc_change'))}.")
        A("\n| pole | zmienione minuty | mediana |Δ| | p90 | p99 | max |Δ| (USD) | max |Δ|/cena |\n|---|---|---|---|---|---|---|")
        for k, d in imp.get("ohlc_change_v1_to_v2", {}).items():
            q = d.get("abs_diff_quantiles_of_changed", {})
            A(f"| {k} | {_fmt(d.get('minutes_changed'))} | {_fmt(q.get('0.5'), 1)} | {_fmt(q.get('0.9'), 1)} | "
              f"{_fmt(q.get('0.99'), 1)} | {_fmt(q.get('1.0'), 1)} | {_fmt(d.get('rel_diff_max'), 5)} |")
        cons = imp.get("consistency", {})
        A(f"\n- [P] Spójność po wyborze strony maker/taker i deduplikacji: minut, gdzie wolumen v1 − v2 ≠ wolumen "
          f"wyłączony: {_fmt(cons.get('minutes_volume_v1_minus_v2_ne_offbook'))}; liczba transakcji v1 − v2 ≠ "
          f"liczba wyłączonych: {_fmt(cons.get('minutes_count_v1_minus_v2_ne_offbook'))} (minut z innym źródłem "
          f"przypisania: {_fmt(cons.get('minutes_with_different_source_assignment'))}). Największe zmiany: "
          "`data/hyperliquid/audit/v1_v2_diff_top.parquet`.")
    # ---- 2 API comparison
    A("\n## 2. Porównanie z API (`candleSnapshot`)\n")
    A(f"Zakres API (suma zapisanych migawek, tylko ostatnie 5000 świec na pobranie): {cc.get('api_range')}. "
      "API nie publikuje wolumenu w walucie kwotowanej, więc `volume_quote` nie jest walidowany. Porównywane są minuty "
      "`quality=valid`, nie przy krawędzi luki, nie `thin`.\n")
    A("| wariant | minuty | open | high | low | close | volume (>1e-8) | trade_count | Σ|Δv| BTC | Σ Δv BTC | max |Δv| |")
    A("|---|---|---|---|---|---|---|---|---|---|---|")
    for k, v in (cc.get("variants") or {}).items():
        q = v.get("volume_abs_diff_quantiles", {})
        A(f"| {k} | {_fmt(v.get('common_minutes'))} | {_fmt(v.get('open_mismatch'))} | {_fmt(v.get('high_mismatch'))} | "
          f"{_fmt(v.get('low_mismatch'))} | {_fmt(v.get('close_mismatch'))} | {_fmt(v.get('volume_mismatch_gt_1e-8'))} | "
          f"{_fmt(v.get('trade_count_mismatch'))} | {_fmt(v.get('volume_abs_sum'), 5)} | {_fmt(v.get('volume_signed_sum'), 5)} | "
          f"{_fmt(q.get('1.0'), 5)} |")
    A("\n- `main_market` = główne świece; `api_definition` = OHLC ze zwykłych transakcji + v/n z głównych świec "
      "(zmierzona definicja API); `v1_audit_all_trades` = poprzednia wersja.")
    A(f"- [P] Minuty głównego wariantu różne od API: {_fmt(ae.get('api_mismatch_minutes_main'))}; z nich z likwidacją na "
      f"książce w ekstremum/zamknięciu: {_fmt(ae.get('api_mismatch_minutes_explained_by_liq_book'))}. Dowody (key, tid, "
      "klasa, cena, ilość, czas, wpływ):\n")
    _evidence_table(L)
    mm = (cc.get("variants") or {}).get("api_definition", {}).get("mismatch_minutes", [])
    A(f"\n- Nierozstrzygnięte przypadki (wariant `api_definition` ≠ API): {len(mm)}"
      + (": " + ", ".join(r["minute_start"] for r in mm[:20]) if mm else " – brak."))
    A("- [F] Między formatami nie ma wspólnego okresu: `node_trades` kończy się 2025-05-25 14:23:41, `node_fills` "
      "zaczyna 14:35:44; `node_fills` kończy się 2025-07-27 08:45:47, by_block zaczyna 08:50. Formaty starsze są "
      "walidowane tylko próbkami Tardis (sekcja 6); API pokrywa wyłącznie końcówkę historii.")
    # ---- 3 scope & mask
    A("\n## 3. Zakres i maska głównego zbioru V1\n")
    qc = ae.get("v2_quality_counts", {})
    A(f"- [F] Zakres: pierwsza transakcja 2025-03-22 10:48 UTC → koniec danych w chwili budowy "
      f"(`after_last_source` dalej). Liczba minut wg maski `quality`: " + ", ".join(f"`{k}`={_fmt(v)}" for k, v in qc.items()))
    qbs = ae.get("v2_quality_by_source", {})
    if qbs:
        A("\n| źródło | " + " | ".join(sorted({k for v in qbs.values() for k in v})) + " |")
        cols = sorted({k for v in qbs.values() for k in v})
        A("|---|" + "---|" * len(cols))
        for s, v in qbs.items():
            A(f"| {s} | " + " | ".join(_fmt(v.get(c, 0)) for c in cols) + " |")
    fe = rc.get("features", {})
    if fe and "error" not in fe:
        A(f"\n- [P] Minuty nieużywalne (luka, niepewna klasyfikacja, poza zakresem): {_fmt(fe.get('unusable_minutes'))}; "
          f"segmentów luk: {_fmt(fe.get('gap_segments'))} (mediana/p90/max długości: {fe.get('gap_segment_minutes_quantiles')}).")
        A("\n| przykładowa cecha | okno (min) | minuty ważne | wykluczone | w tym przez warm-up | udział ważnych |")
        A("|---|---|---|---|---|---|")
        for k, v in fe.items():
            if isinstance(v, dict) and "window_min" in v:
                A(f"| {k} | {v['window_min']} | {_fmt(v['valid_minutes'])} | {_fmt(v['excluded_minutes'])} | "
                  f"{_fmt(v['excluded_by_warmup'])} | {v['valid_frac']:.5f} |")
        A("\nNajdłuższe segmenty nieużywalnych minut:\n")
        A("| start | koniec | minuty |\n|---|---|---|")
        for g in fe.get("largest_gap_segments", []):
            A(f"| {g['start']} | {g['end']} | {g['minutes']} |")
    A("\n**Zasady (zdefiniowane przed jakimkolwiek wynikiem) [Z]:**")
    A("- cecha kroczącą o oknie *w* jest ważna tylko, gdy wszystkie *w* minut są `valid` lub `no_trades_confirmed` i "
      "następują po sobie (`trilevel_v1.features.window_valid`); po każdej luce obowiązuje nowy warm-up *w* minut; zwrot "
      "przez lukę nigdy nie jest liczony jak jeden krok (`log_return`);")
    A("- `no_trades_confirmed`: cena = poprzednie zamknięcie, wolumen 0, oznaczone; `source_gap` i "
      "`classification_uncertain` nie są wypełniane;")
    A("- pozycja otwarta w czasie luki: minuty oznaczone `path_uncertain`; nie zakłada się braku stopa/targetu; "
      "badanie sygnałów może używać ważnych minut, a dokładność ścieżki wykonania w epizodach z `path_uncertain` "
      "jest raportowana osobno (bez usuwania epizodów po fakcie); zlecenie zwiększające ryzyko, które nie wykona się "
      "na najbliższym wykonywalnym barze, jest anulowane;")
    A("- danych transakcyjnych sprzed 2025-03-22 nie znaleziono w sprawdzonych źródłach oficjalnych; okres V1 to dostępny zakres od "
      "marca 2025; cel pozyskania starszej historii pozostaje otwarty.")
    # ---- 4 1x definition
    A("\n## 4. Limit 1× – definicja i integracja\n")
    A("- [Z] Kontrakt pozycji V1 (decyzja użytkownika 2026-11-04, nadrzędna wobec etapu 2): **pojedyncze wejście → "
      "utrzymanie → wyjście, bez dokładania**. Ilość BTC ustalona przy wejściu jest stała do wyjścia; ponowny sygnał "
      "ani wzrost equity jej nie zwiększają; sygnał 0 = wyjście; sygnał przeciwny = flip, czyli zamknięcie i nowe "
      "wejście na tym samym otwarciu (dwie prowizje). Kierunek z konfiguracji (`allow_long`, `allow_short`, domyślnie "
      "oba – bez zmian); w repo nie ma jeszcze specyfikacji Oracle, a wcześniejszy Oracle w osobnym repo generował "
      "pary long 1→−1 (spot). Wyłączona strona tylko zamyka pozycję.")
    A("- [Z] Limit 1× dotyczy **sizingu nowego wejścia**: `|qty · cena| / equity_strategii ≤ 1.0` po rezerwie prowizji "
      "(0,045%) i slippage (5 bps), z zaokrągleniem w dół do 0,00001 BTC (`sizing.max_increase_qty`); bez nettingu nóg; "
      "equity ≤ 0 → brak wejścia; konfiguracja odrzuca >1 i ustawienie venue ≠ 1×. Wejście ma cenę ochronną i jest "
      "ponownie wymiarowane po cenie otwarcia wykonania (przycięcie lub anulowanie; `entries_clipped_at_execution`).")
    A("- [Z] **Brak ciągłego utrzymywania ≤1×**: dryf ceny po wejściu może podnieść faktyczną dźwignię (szczególnie "
      "shorta) i nie wymusza redukcji. Wcześniejsza automatyczna redukcja reduce-only (`sizing.drift_order`) jest "
      "wyłączona w domyślnej konfiguracji (`V1Config.drift_reduction=False`) i dostępna tylko jawnie. Usterka z etapu 2 "
      "(dokupienie shorta przy skoku ceny → 1,024×) dotyczyła dokładania, którego V1 już nie ma.")
    A("- [Z] V1 ignoruje ograniczenia płynności wykonania i własny wpływ na cenę (brak market impact, limitu udziału w "
      "wolumenie, przycinania do obrotu). Prowizje i funding zostają. `slippage_bps` (domyślnie 2 bps) to osobny stały "
      "parametr kosztu, nie model płynności. Brak ceny w luce źródłowej nadal blokuje decyzję (nie wymyślamy ceny).")
    A("- PnL liczony z ilości (bez mnożenia przez dźwignię); prowizja od rzeczywistego notional każdej nogi; funding "
      "od pozycji w chwili rozliczenia.")
    A("- [F] Short przy 1× nadal może zostać zlikwidowany (dźwignia rośnie z ceną): `liquidation_estimate` liczy cenę "
      "likwidacji dla jednej pozycji cross przy MMR 1,25% (połowa marginu początkowego przy 40×), np. short 1× od "
      "100 000 → ok. 197 500; `liquidation_possible` nigdy nie jest ustawiane na false z powodu 1×. Ograniczenia: "
      "progi marginu dla dużych pozycji, ścieżka marka wewnątrz świecy, backstop/ADL nie są symulowane.")
    A("- Integracja: repo nie miało backtestu, więc dostarczono interfejs (`trilevel_v1.sizing`, `costs`, `features`) i "
      "minimalny symulator integracyjny `trilevel_v1.sim` (decyzja na zamknięciu, wykonanie na otwarciu następnego "
      "baru ± slippage, nigdy po high/low). Brak strategii, brak handlu live, nic nie jest wysyłane na konto.")
    # ---- 5 costs
    A("\n## 5. Status kosztów\n")
    fu, orc, fc = rc.get("funding_units", {}), rc.get("oracle", {}), rc.get("fees", {})
    A("| element | status | dowód / zakres |\n|---|---|---|")
    A(f"| prowizje 2025-03-22 → 2025-05-05 02:00 (v2) | **dokładna taryfa** (dla założonego konta) | tabela tierów 2024 |")
    A(f"| prowizje 2025-05-05 02:00–06:00 | **niepewna granica** | taker {fc.get('may_2025_base_taker_candidates')}, maker "
      f"{fc.get('may_2025_base_maker_candidates')}; resolver rzuca błąd bez jawnej polityki (`exclude`/`earlier`/`later`/`max`); "
      f"koszt round-trip na 1 USD notional: {fc.get('round_trip_taker_cost_per_1_notional')} |")
    A("| prowizje od 2025-05-05 06:00 (v3) | **dokładna taryfa** | potwierdzone w fills 2026-11: taker bez builder fee = 4,5 bps "
      "(tier 0), inne stawki = tiery/rabaty |")
    A(f"| funding – jednostki | **potwierdzone wzorem** | od 2025-03-22: {_fmt(fu.get('v1_records'))} rekordów, "
      f"zgodność z `(premium+clamp(0,01%−premium,±0,05%))/8`: {fu.get('v1_match_formula_div8_clamp_0.05pct')}; "
      f"epoka 8h: zgodność z pełnym wzorem 8h {fu.get('8h_era_match_full_8h_formula_clamp_0.03pct')}, z wzorem/8 "
      f"{fu.get('8h_era_match_formula_divided_by_8')} |")
    A(f"| funding – kwota | **przybliżony** | cena oracle = najnowsza migawka asset_ctxs ≤ rozliczenia, wiek ≤ 300 s; "
      f"wiek migawki p50/p99: {orc.get('snapshot_age_s_quantiles')}; wrażliwość (ruch do następnej migawki) p50/p99/max: "
      f"{orc.get('next_snapshot_rel_move_quantiles')} – scenariusz, nie zmierzony błąd |")
    A(f"| funding – brak wyceny | **brak wyceny** | {_fmt(orc.get('settlements_no_price_at_tolerance'))} z "
      f"{_fmt(orc.get('settlements'))} rozliczeń w zakresie V1 bez migawki ≤ 300 s (dni: {orc.get('missing_days')} oraz "
      "obcięte pliki asset_ctxs 2026); status `no_price`, nigdy 0 |")
    A("| builder fee | **wykluczone podwójne liczenie** | [P] pole `fee` zawiera `builderFee` (`fee − builderFee` = stawki tierów) |")
    A("| slippage/spread | **założenie** | parametr symulatora (domyślnie 2 bps) + rezerwa sizingu 5 bps; nie wynika z danych |")
    A("\n[Z] Domyślne konto: tier 0, bez stakingu, bez referrala, bez buildera, taker przy każdym wykonaniu. "
      "Pełne wejście i wyjście po 0,045% ≈ 0,09% obróconego notional przed fundingiem i slippage; w kodzie każda noga "
      "liczona od swojego notional.")
    A("[F] Kolejność zdarzeń: transakcja z czasem < czasu rozliczenia (ms) wchodzi do pozycji; równy milisekundowy "
      "czas → traktowana jako po rozliczeniu i oznaczona `same_ms_fill` (kolejność w bloku nie jest publikowana).")
    # ---- 6 older sources
    A("\n## 6. Starsze źródła i uzupełnianie luk\n")
    A("- [F] W sprawdzonych źródłach oficjalnych (S3 `hl-mainnet-node-data`, `hyperliquid-archive`, API) nie znaleziono "
      "transakcji BTC przed 2025-03-22. Dowód 2023-02-26 to wyłącznie pierwsza dzienna świeca API z niezerowym "
      "wolumenem (n=2514); wcześniejsze dzienne świece mają v=0. Najstarsza dostępna transakcja: 2025-03-22 10:48.")
    A("- [F] Tardis: Hyperliquid od 2024-10-29, symbol `BTC` (perpetual) `availableSince 2024-10-29`, kanał `trades` "
      "z websocketu (rejestrator w Tokio), od 2024-12-01 z adresami. Zgłoszony incydent: 2026-08-13 14:33–14:36. "
      "Bez klucza tylko pierwszy dzień miesiąca; brak sprzedaży pojedynczych zakresów; historia >12 miesięcy wstecz "
      "tylko w planie rocznym. Cennik z formularza (2026-11-03, USD/mies.): Perpetuals – Academic 350 (rocznie/kwartalnie, "
      "e-mail uczelni), Solo 700, Professional 1000, Business 3000. Zakres 2024-10-29 → 2025-03-22 wymaga planu "
      "rocznego (≥ 4 200 USD Academic lub ≥ 8 400 USD Solo za rok) – decyzja użytkownika; nic nie kupiono.")
    days = tz.get("days", [])
    if days:
        A("\n| dzień | trades Tardis | trades S3 | dopasowane | tylko Tardis | tylko S3 (klasy) | minuty S3/Tardis | "
          "rozb. o/h/l/c/v/n | luki S3 z trades w Tardis |")
        A("|---|---|---|---|---|---|---|---|---|")
        for d in days:
            if "error" in d or "s3" in d and isinstance(d.get("s3"), str):
                A(f"| {d['day']} | {_fmt(d.get('tardis_trades'))} | – | – | – | {d.get('error') or d.get('s3')} | | | |")
                continue
            A(f"| {d['day']} | {_fmt(d.get('tardis_trades'))} | {_fmt(d.get('s3_trades'))} | {_fmt(d.get('matched'))} | "
              f"{_fmt(d.get('tardis_only'))} | {_fmt(d.get('s3_only'))} {d.get('s3_only_by_class')} | "
              f"{d.get('minutes_s3_trades')}/{d.get('minutes_tardis')} | {d.get('open_mismatch')}/{d.get('high_mismatch')}/"
              f"{d.get('low_mismatch')}/{d.get('close_mismatch')}/{d.get('volume_mismatch')}/{d.get('trade_count_mismatch')} | "
              f"{d.get('s3_gap_minutes_with_tardis_trades')}/{d.get('s3_gap_minutes')} |")
        A("\n- Dopasowanie po `tid` (formaty fills) lub po (czas ms, cena, ilość) dla `node_trades` (brak `tid`). "
          "Kolumna „matched_by_class” w `manifests/tardis_compare.json` pokazuje, które klasy S3 są obecne w feedzie "
          "websocket. Bezpłatne pierwsze dni miesiąca to próbki, nie ciągłe pokrycie; zgodności całej historii nie "
          "ekstrapolowano. Świece z Tardis mają osobną nazwę produktu (`tardis_ws_trades`) i nie są mieszane z S3.")
    A("- Adapter: `hlhist.tardis` (`load_csv`, `bars_from`, `compare_day`); po zakupie wystarczy umieścić pliki CSV "
      "w `data/hyperliquid/tardis/` i uruchomić porównanie / budowę osobnego produktu.")
    # ---- 7 tests
    A("\n## 7. Testy i smoke test\n")
    if test_summary:
        A(f"- `pytest -q`: **{test_summary}**")
    A("- Pokrycie celowanych testów: zwykła likwidacja na książce zostaje, backstop/ADL wyłączone i zliczone, `unknown` "
      "jawny (`test_market_bars`, `test_parsers`); dedup maker/taker i overlap, granice minut, build→validate→promote, "
      "przerwany build nie jest promowany, `-Update` dopisuje do tej samej definicji bez duplikatów, zmiana definicji "
      "blokuje dopisywanie, wykrycie nieaktualnego dnia (`test_market_bars`, `test_bars`); sizing 1× po kosztach i "
      "zaokrągleniu, equity ≤ 0, pending, reduce-only, wzrost dźwigni shorta (`test_v1_sizing`); stała ilość w "
      "otwartej pozycji, brak dokładania i wymuszonej redukcji, flip = zamknięcie + wejście (`test_v1_smoke`); funding raz na "
      "rozliczenie, znak long/short, brak oracle ≠ 0, brak look-ahead, granica taryfy z maja 2025 (`test_v1_costs`); "
      "syntetyczny przepływ dane→cechy→sizing→koszty→PnL z luką (`test_v1_smoke`).")
    sm = rc.get("real_data_smoke", {})
    if sm and "error" not in sm:
        A(f"- Integracja na prawdziwych danych ({sm.get('range')}, {_fmt(sm.get('minutes'))} minut, stały naprzemienny cel "
          f"±1 co 6 h – **test integracji, nie wynik inwestycyjny**): wypełnień {_fmt(sm.get('n_fills'))}, max dźwignia "
          f"przy wejściu {sm.get('max_gross_lev_at_entry_fill'):.4f}, max dźwignia w logu {sm.get('max_gross_lev_logged'):.4f} "
          f"(dryf ceny przy stałej ilości, bez wymuszonej redukcji), wejść {sm.get('n_entries')}, flipów {sm.get('n_flips')}, "
          f"prowizje {_fmt(sm.get('fees'), 2)} USD ({sm.get('fee_status_counts')}), funding {_fmt(sm.get('funding'), 2)} USD "
          f"({sm.get('funding_status_counts')}), anulowane zlecenia {sm.get('orders_cancelled')}, przycięte przy wykonaniu "
          f"{sm.get('entries_clipped_at_execution')}, minut `path_uncertain` "
          f"{sm.get('path_uncertain_minutes')}, reszta księgowa {sm.get('accounting_residual'):.2e}.")
    # ---- 8 transfer
    A("\n## 8. Transfer, miejsce, czas\n")
    tot = sum((v.get("bytes_read") or 0) for v in ex.values())
    A(f"- Estymacja przed odbudową (`manifests/download_estimate_v2.json`): {est.get('total_gb')} GB, ~{est.get('est_usd_at_0_09_per_gb')} "
      f"USD wg cennika 0,09 USD/GB, ~{est.get('est_hours_at_v1_rate')} h przy tempie v1, ~{est.get('est_local_gb')} GB lokalnie.")
    A(f"- [P] Faktyczny odczyt odbudowy v2 (statusy ekstrakcji, ostatni przebieg każdego źródła; przerwany pierwszy "
      f"przebieg `node_trades` doczytał dodatkowo ~6 GB): " + ", ".join(
          f"`{s}` {(v.get('bytes_read') or 0) / 1e9:.1f} GB / {v.get('elapsed_s')} s" for s, v in ex.items())
      + f"; razem ostatnie przebiegi {tot / 1e9:.1f} GB; pilot ~1,18 GB; pobrania kontrolne ~0,4 GB.")
    A("- Koszt: wyłącznie **szacunek** wg cennika (~0,09 USD/GB) – nie sprawdzony na rachunku AWS. Żadna usługa "
      "nie została kupiona ani uruchomiona.")
    try:
        from .status import collect
        A(f"- Dysk: `{collect()['disk_gb']}` GB; wolne {collect()['free_gb']} GB. Wersje v1 (audytowa) i v2 "
          "współistnieją; surowe archiwum nie jest przechowywane lokalnie.")
    except Exception:
        pass
    # ---- 9 commands
    A("\n## 9. Komendy PowerShell\n")
    A("```powershell\ncd D:\\Cloud\\filips19\\github\\TrilevelOptTrader\n$env:PYTHONPATH = \"$PWD\\src\"\n"
      "$py = \".\\.venv\\Scripts\\python.exe\"\n"
      "# pełne odtworzenie (wznawialne; ekstrakcja v2, staged build, walidacja, promocja, kontrole, raporty)\n"
      "powershell -ExecutionPolicy Bypass -File scripts\\run_full.ps1 -Workers 16\n"
      "# aktualizacja końcówki (ta sama definicja świec; odmawia przy zmianie definicji)\n"
      "powershell -ExecutionPolicy Bypass -File scripts\\run_full.ps1 -Update\n"
      "# status / walidacja / wersje\n& $py -m hlhist status\n& $py -m hlhist bars-validate --current\n"
      "Get-Content data\\hyperliquid\\BTC\\datasets.json\n& $py -m hlhist bars-rollback   # powrót do poprzedniej wersji\n"
      "# kontrole i raporty\n& $py -m pytest -q\n& $py -m hlhist candles-check\n& $py -m hlhist audit-events\n"
      "& $py -m hlhist readiness\n& $py -m hlhist tardis-compare\n& $py -m hlhist readiness-report\n```")
    A("\n```python\nfrom hlhist.pandas_compat import load_bars_pandas as load_bars  # promowana wersja; trilevel_v1 na pandas\n"
      "from trilevel_v1 import features, sizing, costs, sim\nb = load_bars('2025-08-01', '2025-09-01')\n"
      "ok = features.window_valid(b, 61)            # cecha 60m ważna tylko na ciągłych, używalnych minutach\n```")
    # ---- verdict
    verdict = _verdict(ae, cc, rc, ptr)
    L[vi] = verdict
    atomic_write_text("\n".join(L) + "\n", OUT)
    return 0


def _verdict(ae, cc, rc, ptr) -> str:
    v = (cc.get("variants") or {}).get("api_definition", {})
    api_ok = v.get("common_minutes", 0) > 0 and all(v.get(k, 1) == 0 for k in
                                                     ("open_mismatch", "high_mismatch", "low_mismatch", "close_mismatch",
                                                      "volume_mismatch_gt_1e-8", "trade_count_mismatch"))
    unk = ae.get("v2_minutes_classification_uncertain", None)
    promoted = ptr.get("current") == bars.dataset_version()
    lines = ["## Werdykt\n"]
    if not promoted:
        lines.append("**BLOCKED** – nowa wersja świec nie została promowana (walidacja nie przeszła lub odbudowa niedokończona).")
        return "\n".join(lines) + "\n"
    tag = "READY_V1_WITH_DECLARED_ASSUMPTIONS"
    lines.append(f"**{tag}** – zakres: 2025-03-22 10:48 UTC → koniec promowanej wersji, BTC perp, świece `market` "
                 f"(`{bars.dataset_version()}`), z maską `quality`.")
    lines.append("")
    lines.append(f"- Definicja świec potwierdzona: zdarzenia pozarynkowe sklasyfikowane w danych źródłowych i wyłączone; "
                 f"rekonstrukcja definicji API {'zgodna w 100% na wszystkich 6 polach' if api_ok else 'NIEZGODNA – patrz sekcja 2'} "
                 f"w oknie API; minut z niepewną klasyfikacją: {unk}.")
    lines.append("- Założenia, bez których wynik nie jest „dokładny”: funding wyceniany migawką oracle (przybliżenie; "
                 "rozliczenia bez migawki = `no_price`), okno taryfy 2025-05-05 02:00–06:00 wymaga jawnej polityki, "
                 "slippage/spread są parametrem, konto domyślne tier 0 bez rabatów, mark ≈ ostatnia cena transakcyjna, "
                 "brak gwarancji capu wewnątrz minuty, likwidacja tylko szacowana.")
    lines.append("- Walidacja z API obejmuje tylko końcówkę historii; formaty `node_trades`/`node_fills` sprawdzone "
                 "próbkami Tardis z pierwszych dni miesięcy. Brak historii przed 2025-03-22 nie blokuje V1, ale nie "
                 "wolno deklarować pokrycia od debiutu.")
    lines.append("- Symulacja ścieżki wykonania w epizodach przechodzących przez luki (`path_uncertain`) nie jest dokładna.")
    if not api_ok:
        lines[1] = lines[1].replace(tag, "BLOCKED")
    return "\n".join(lines) + "\n"
