"""Markdown report for `python -m hlhist ohlcv-profile` (reports/hyperliquid_ohlcv_time_profile.md).
Numbers come from the result dict of ohlcv_profile.run; the interpretation text is written for the
analysed range stated in the header and should be re-read after a re-run on a different range."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

FIG = "figures/hyperliquid_ohlcv_time_profile"
TAB = "tables/hyperliquid_ohlcv_time_profile"


def _f(x, nd=2):
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return "–"
    if isinstance(x, (int,)) or (isinstance(x, float) and x.is_integer() and abs(x) >= 100):
        return f"{x:,.0f}".replace(",", " ")
    return f"{x:,.{nd}f}".replace(",", " ")


def _pct(x, nd=2):
    return "–" if x is None or pd.isna(x) else f"{100 * x:.{nd}f}%"


def write(res: dict, path: Path):
    m, w = res["meta"], res["windows"]
    chk = m["checks"]
    L = []
    A = L.append
    A("# Hyperliquid BTC perp – profil świec OHLCV 1m w czasie (etap 3)\n")
    A(f"Wygenerowano: {m['generated_at']} · commit analizy: `{m['analysis_commit']}` · polecenie: "
      "`python -m hlhist ohlcv-profile` (sekcja 9).\n")
    A("## 1. Dane wejściowe, zakres, wyłączenia\n")
    A(f"- Zbiór: promowana wersja **`{m['dataset_version']}`** (`BTC/datasets.json`), {_f(m['rows'])} wierszy siatki 1m.")
    A(f"- Filtr zdarzeń: {m['event_filter']}. Wariant zgodny z definicją API (OHLC bez likwidacji) **nie** jest tu "
      "używany; porównania dzienne z API stosują liczniki w definicji API (sekcja 7).")
    A(f"- Początek źródła: {m['first_source_minute']}; pierwsza minuta z transakcją: **{m['first_trade_minute']}** "
      "(minuty 10:48–10:49 to luka źródła, nie zerowy handel).")
    A(f"- Koniec analizy zamrożony na **{m['analysis_end_exclusive']}** (koniec ostatniej pełnej doby UTC). Niegotowy ogon: "
      f"{m['unready_tail']['source_minutes']} minut z danymi źródła od {m['unready_tail']['from']} do "
      f"{m['last_source_minute']} oraz {m['unready_tail']['after_last_source_minutes']} minut `after_last_source` "
      "(opóźniona publikacja archiwum) – poza wszystkimi statystykami, nie traktowane jako brak handlu.")
    fr = w["full_range"]
    A(f"- W analizowanym zakresie: {_f(fr['expected_minutes'])} minut kalendarza, {_f(fr['trade_minutes'])} minut z "
      f"transakcjami, **{_f(fr['confirmed_no_trade_minutes'])} potwierdzonych minut bez transakcji**, "
      f"{_f(fr['source_gap_minutes'])} minut luki źródła ({res['gap_minutes_by_kind']}). Luki grupują się w weekendy "
      f"({res['gap_weekday_counts']}), zwykle 1–3 minuty; największe skupiska: 2025-06-08 (48), 2025-07-27 (41, zmiana "
      "źródła), 2025-07-19 (23).")
    A("- Klasy minut: *minuta z transakcjami* (`status=trades`, `quality=valid`), *potwierdzona bez transakcji* "
      "(prawdziwe zero), *luka źródła* (nieznane – nigdy zero), wiersze niepewnej klasyfikacji (tu 0). Rozkłady "
      "aktywności liczone na minutach obserwowanych (z transakcjami + potwierdzone zera); kształt świec tylko na "
      "minutach z transakcjami; zwroty i różnica open–poprzedni close tylko dla dwóch minut z transakcjami oddalonych "
      "dokładnie o 60 s (luka przerywa serię).")
    A(f"- Kontrole: UTC `{chk['tz']}`, minuty unikalne {chk['unique_minutes']}, posortowane {chk['sorted']}, regularna "
      f"siatka 60 s {chk['regular_60s_grid']}; naruszenia OHLC {chk['ohlc_violations']}; ujemny wolumen/licznik "
      f"{chk['negative_volume_or_count']}; minuty z transakcjami o zerowym wolumenie/liczniku "
      f"{chk['trade_minutes_with_zero_count_or_volume']}; VWAP (`volume_quote/volume_btc`) poza [low, high] "
      f"{chk['vwap_outside_low_high']}; ceny w pełnych USD: {_pct(chk['price_integer_usd_share'])} "
      f"(ostatnia cyfra close równomiernie ~10% każda) → **tick = 1 USD** w całym zakresie (≈0,08–0,17 bps zależnie "
      "od ceny). Nic nie było winsoryzowane ani poprawiane.")
    A(f"- Jednostki: {chk['units']}. `volume_quote` to prawdziwa suma `px·sz` z transakcji (nie `close·volume`).")
    A(f"- Zmiany źródła (bez nakładania): {', '.join(f'{t} → `{n}`' for t, n in res['source_boundaries'])}; "
      "pierwsze 30 dni pochodzi w całości z `node_trades`, ostatnie 30 z `node_fills_by_block`.")

    # ---- 2 windows table
    A("\n## 2. Pierwsze vs późniejsze okresy – tabela główna\n")
    A("Okna pełnych dób UTC: pierwsze 7/30 dni od 2025-03-23, ostatnie 7/30 dni przed końcem analizy; niepełny "
      "pierwszy dzień (sobota 22.03 od 10:48) osobno. Wszystkie statystyki minutowe. Pełna tabela: "
      f"[`{TAB}/windows.csv`]({TAB}/windows.csv).\n")
    cols = ["first_day_partial", "first7", "first30", "last30", "last7", "full_range"]
    hdr = ["pierwszy dzień (niepełny, sob)", "pierwsze 7", "pierwsze 30", "ostatnie 30", "ostatnie 7", "cały zakres"]
    rows = [
        ("okno (UTC)", lambda k: f"{res['windows_range'].get(k, ['', ''])[0][:10]}…" if k in res["windows_range"] else
         ("2025-03-22 10:48…" if k == "first_day_partial" else "do " + m["analysis_end_exclusive"][:10])),
        ("pokrycie (obserwowane / kalendarz)", lambda k: f"{_pct(w[k]['coverage'], 3)} ({_f(w[k]['source_gap_minutes'])} min luki)"),
        ("potwierdzone minuty bez transakcji", lambda k: _f(w[k]["confirmed_no_trade_minutes"])),
        ("wolumen BTC/min: średnia · p50", lambda k: f"{_f(w[k]['vol_btc_min_mean'])} · {_f(w[k]['vol_btc_min_p50'])}"),
        ("wolumen BTC/min: p01 · p05 · p95 · p99", lambda k: f"{_f(w[k]['vol_btc_min_p01'], 3)} · {_f(w[k]['vol_btc_min_p05'], 3)} · "
                                                         f"{_f(w[k]['vol_btc_min_p95'], 1)} · {_f(w[k]['vol_btc_min_p99'], 1)}"),
        ("obrót USDC/min: p50 · p99 (mln)", lambda k: f"{_f(w[k]['vol_quote_min_p50'] / 1e6, 3)} · {_f(w[k]['vol_quote_min_p99'] / 1e6, 2)}"),
        ("transakcje/min: średnia · p50", lambda k: f"{_f(w[k]['trades_min_mean'], 1)} · {_f(w[k]['trades_min_p50'], 0)}"),
        ("transakcje/min: p01 · p05 · p95 · p99", lambda k: f"{_f(w[k]['trades_min_p01'], 0)} · {_f(w[k]['trades_min_p05'], 0)} · "
                                                         f"{_f(w[k]['trades_min_p95'], 0)} · {_f(w[k]['trades_min_p99'], 0)}"),
        ("minut z 1 transakcją · z ≤5", lambda k: f"{_pct(w[k]['share_1_trade'], 3)} · {_pct(w[k]['share_le5_trades'], 3)}"),
        ("śr. wielkość transakcji BTC (Σvol/Σn) · mediana minut", lambda k: f"{_f(w[k]['avg_trade_btc_aggregate'], 4)} · {_f(w[k]['avg_trade_btc_minute_p50'], 4)}"),
        ("dzienny obrót BTC (mediana dni)", lambda k: _f(w[k]["daily_volume_btc_p50"], 0)),
        ("dzienna liczba transakcji (mediana dni)", lambda k: _f(w[k]["daily_trades_p50"], 0)),
        ("zakres ln(H/L) bps: p50 · p95 · p99 · max", lambda k: f"{_f(w[k]['range_bps_p50'])} · {_f(w[k]['range_bps_p95'], 1)} · "
                                                          f"{_f(w[k]['range_bps_p99'], 1)} · {_f(w[k]['range_bps_max'], 0)}"),
        ("zakres w tickach: p50 · udział ≤1 tick · ≤2 ticki", lambda k: f"{_f(w[k]['range_ticks_p50'], 0)} · {_pct(w[k]['range_le1tick_share'])} · "
                                                                    f"{_pct(w[k]['range_le2tick_share'])}"),
        ("korpus bps: p50 · p99", lambda k: f"{_f(w[k]['body_bps_p50'])} · {_f(w[k]['body_bps_p99'], 1)}"),
        ("górny knot bps: p50 · p95 · p99", lambda k: f"{_f(w[k]['uwick_bps_p50'])} · {_f(w[k]['uwick_bps_p95'])} · {_f(w[k]['uwick_bps_p99'])}"),
        ("dolny knot bps: p50 · p95 · p99", lambda k: f"{_f(w[k]['lwick_bps_p50'])} · {_f(w[k]['lwick_bps_p95'])} · {_f(w[k]['lwick_bps_p99'])}"),
        ("\\|zwrot 1m\\| bps: p50 · p95 · p99 · max", lambda k: f"{_f(w[k]['absret_bps_p50'])} · {_f(w[k]['absret_bps_p95'], 1)} · "
                                                       f"{_f(w[k]['absret_bps_p99'], 1)} · {_f(w[k]['absret_bps_max'], 0)}"),
        ("\\|open − poprz. close\\| bps: p99 · max", lambda k: f"{_f(w[k]['abs_open_gap_bps_p99'])} · {_f(w[k]['abs_open_gap_bps_max'], 1)}"),
        ("par zwrotów 60 s (udział minut)", lambda k: f"{_f(w[k]['return_pairs'])} ({_pct(w[k]['return_pair_share_of_trade_minutes'], 3)})"),
        ("dzienna zmienność √Σr² bps (mediana dni)", lambda k: _f(w[k]["daily_rv_bps_p50"], 0)),
        ("płaskie świece O=H=L=C", lambda k: _pct(w[k]["flat_share"], 3)),
        ("niezmieniony close (pary 60 s)", lambda k: _pct(w[k]["close_unchanged_share"])),
        ("\\|Δclose\\| = 1 tick", lambda k: _pct(w[k]["dclose_1tick_share"])),
        ("najdłuższa seria niezm. close (pary) · serii ≥3", lambda k: f"{w[k]['unchanged_close_run_max_pairs']} · {w[k]['unchanged_close_runs_ge3']}"),
        ("najdłuższa seria płaskich świec", lambda k: str(w[k]["flat_run_max"])),
        ("minut z likwidacją na książce", lambda k: _pct(w[k]["liq_minute_share"])),
        ("1 tick w bps (mediana)", lambda k: _f(w[k]["tick_bps_p50"], 3)),
        ("źródło", lambda k: w[k]["sources"].replace(",", ", ")),
    ]
    A("| metryka | " + " | ".join(hdr) + " |")
    A("|---|" + "---:|" * len(hdr))
    for name, fn in rows:
        A(f"| {name} | " + " | ".join(fn(k) for k in cols) + " |")

    e, l_ = w["first30"], w["last30"]
    A("\n**Odczyt (pierwsze 30 vs ostatnie 30 dni):** początek zbioru 1m był **bardziej**, nie mniej aktywny: "
      f"mediana transakcji/min {_f(e['trades_min_p50'], 0)} vs {_f(l_['trades_min_p50'], 0)} "
      f"(+{_f(100 * (e['trades_min_p50'] / l_['trades_min_p50'] - 1), 0)}%), mediana wolumenu/min "
      f"{_f(e['vol_btc_min_p50'])} vs {_f(l_['vol_btc_min_p50'])} BTC, a zakres świecy p50 {_f(e['range_bps_p50'])} vs "
      f"{_f(l_['range_bps_p50'])} bps. Mniej było też zastoju w ticku: niezmieniony close "
      f"{_pct(e['close_unchanged_share'])} vs {_pct(l_['close_unchanged_share'])}, zakres ≤1 tick "
      f"{_pct(e['range_le1tick_share'])} vs {_pct(l_['range_le1tick_share'])}, serie niezmienionego close ≥3 par "
      f"{e['unchanged_close_runs_ge3']} vs {l_['unchanged_close_runs_ge3']}. Płaskich świec praktycznie nie ma w żadnym "
      f"okresie ({_pct(e['flat_share'], 3)} vs {_pct(l_['flat_share'], 3)}; w całym zakresie 88 minut, najdłuższa seria 2), "
      "a minut z ≤5 transakcjami jest <0,01%. Kształt knotów względnie do zakresu jest podobny; średnia wielkość "
      f"transakcji w minucie prawie identyczna (rozkład na rys. 4). Liczba minut z luką: {e['source_gap_minutes']} vs "
      f"{l_['source_gap_minutes']} na 43 200.")
    fd = w["first_day_partial"]
    A(f"\n**Pierwszy (niepełny) dzień** jest wyraźnie spokojniejszy (p50 {_f(fd['trades_min_p50'], 0)} transakcji/min, "
      f"zakres p50 {_f(fd['range_bps_p50'])} bps, niezmieniony close {_pct(fd['close_unchanged_share'])}), ale to sobota "
      "od 10:50 UTC. W tych samych godzinach innych sobót wartości są podobne lub niższe (tabela niżej) – to profil "
      "weekendowy, nie cecha startu zbioru.\n")
    sat = pd.DataFrame(res["first_day_vs_same_weekday_hours"])
    A("| sobota (od 10:50 UTC) | okno | wolumen BTC/min p50 | transakcje/min p50 | zakres bps p50 | zakres ≤1 tick | niezm. close |")
    A("|---|---|---:|---:|---:|---:|---:|")
    for r in sat.itertuples():
        A(f"| {r.day} | {r.window} | {_f(r.vol_btc_min_p50)} | {_f(r.trades_min_p50, 0)} | {_f(r.range_bps_p50)} | "
          f"{_pct(r.range_le1tick_share, 1)} | {_pct(r.close_unchanged_share, 1)} |")

    # ---- 3 figures
    A("\n## 3. Cała historia 1m – podsumowania dzienne\n")
    A(f"![przegląd dzienny]({FIG}/01_overview_daily.png)\n")
    A("- Dzienny obrót i liczba transakcji nie mają trendu spadkowego ani wzrostowego od marca 2025; poziom zmienia się "
      "z epizodami rynku (np. październik–listopad 2025, luty–marzec 2026, czerwiec 2026). Kreski = mediana dzienna "
      "w miesiącu; czerwone słupki = dni z ≥1 minutą luki (prawie wyłącznie soboty/niedziele, kilka minut).")
    A("- Zastój w ticku (panel 4) zmienia się w czasie znacznie mocniej niż aktywność: rośnie w spokojnych tygodniach i "
      "w okresach niższej ceny BTC, bo 1 USD to wtedy większa część ruchu (szara linia w panelu 6: 1 tick ≈ 0,085 bps "
      "przy 118 tys. USD w 07.2025 vs ≈ 0,16 bps przy ~63 tys. USD w 07–08.2026). Najwyższe udziały (do ~60% minut z "
      "zakresem ≤1 tick) przypadają na sierpień 2026, nie na początek zbioru.")
    A("- Linie przerywane: zmiany źródła danych; na wykresach nie widać przy nich skoku poziomu (sprawdzenie liczbowe w "
      "sekcji 7).")
    mon = pd.DataFrame(res["monthly"]).set_index("month")
    A(f"\nMiesięcznie (pełne dane: [`{TAB}/monthly.csv`]({TAB}/monthly.csv); `*` = miesiąc niepełny – pierwszy od 22.03, "
      "bieżący do 02.11; dni dzienne w [`daily.csv`]({TAB}/daily.csv)):\n".replace("{TAB}", TAB))
    A("| miesiąc | pokrycie | luka min | obrót BTC/dzień p50 | transakcje/min p50 | p01 | wolumen BTC/min p50 | zakres bps p50 · p99 | "
      "zakres ticki p50 | ≤1 tick | niezm. close | płaskie | max seria niezm. | √Σr² bps/dzień p50 | tick bps |")
    A("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for k, r in mon.iterrows():
        A(f"| {k}{'*' if r['partial_month'] else ''} | {_pct(r['coverage'], 2)} | {_f(r['source_gap_minutes'])} | "
          f"{_f(r['daily_volume_btc_p50'], 0)} | {_f(r['trades_min_p50'], 0)} | {_f(r['trades_min_p01'], 0)} | "
          f"{_f(r['vol_btc_min_p50'])} | {_f(r['range_bps_p50'])} · {_f(r['range_bps_p99'], 1)} | {_f(r['range_ticks_p50'], 0)} | "
          f"{_pct(r['range_le1tick_share'], 1)} | {_pct(r['close_unchanged_share'], 1)} | {_pct(r['flat_share'], 3)} | "
          f"{r['unchanged_close_run_max_pairs']} | {_f(r['daily_rv_bps_p50_full_days'], 0)} | {_f(r['tick_bps_p50'], 3)} |")

    A("\n## 4. Start zbioru: pierwsze godziny, tydzień i miesiąc\n")
    A(f"![pierwsze godziny]({FIG}/02_first_hours_day.png)\n")
    A("- Zbiór zaczyna się w sobotę 2025-03-22: źródło od 10:48, dwie minuty luki, pierwsza transakcja 10:50 przy "
      "~84 350 USD. Świece od pierwszej minuty mają po kilkadziesiąt transakcji; nie ma okresu „rozruchu” rynku – "
      "to start archiwum, nie rynku (rynek handlował od 2023, sekcja 6).")
    A(f"\n![pierwszy tydzień i miesiąc]({FIG}/03_first_week_month.png)\n")
    A("- Agregacje 1 h / 4 h wyłącznie do wizualizacji. Pierwszy miesiąc obejmuje spadek do ~75 tys. USD na początku "
      "kwietnia 2025 z najwyższą aktywnością okna (do ~1 000 transakcji/min średnio w 4 h). Zastój w ticku pojawia się "
      "tylko w nocy/weekendy (np. 19–20.04.2025), tak jak później.")

    A("\n## 5. Pierwsze vs ostatnie 30 dni – rozkłady\n")
    A(f"![porównanie rozkładów]({FIG}/04_first30_vs_last30.png)\n")
    A("- Osie log1p (`log(1+x)`) pokazują zera w pierwszym przedziale; liczba zer jest w legendzie. Wolumen i liczba "
      "transakcji nie mają zer (brak potwierdzonych minut bez handlu). Zera zakresu to płaskie świece (15 vs 1), zera "
      "zwrotu to niezmieniony close (1 725 vs 3 193 par).")
    A("- Rozkład liczby transakcji ostatnich 30 dni jest przesunięty w lewo o ~⅓, średnia wielkość transakcji "
      "się nie zmieniła – różnica wolumenu wynika z liczby transakcji, nie z ich wielkości.")
    A("- Panele w tickach: w ostatnich 30 dniach 9% minut ma H−L = 1 USD (pierwsze 30: 3,6%); |Δclose| = 0 lub 1 tick "
      "w 14% vs 7,6% par. To jest dyskretyzacja ceny, a nie brak transakcji – minuty te mają dziesiątki transakcji "
      "odbijających się między bid i ask.")

    A("\n## 6. Okresy najmniejszej aktywności i anomalie\n")
    A(f"![najspokojniejsze godziny]({FIG}/08_quiet_hours.png)\n")
    qh = pd.DataFrame(res["quiet_hours"])
    A("| okno | start (UTC) | BTC w 60 min | transakcji | zakres ≤1 tick | niezm. close | H−L godziny USD |")
    A("|---|---|---:|---:|---:|---:|---:|")
    for r in qh.itertuples():
        A(f"| {r.label} | {r.start[:16]} | {_f(float(r.volume_btc), 1)} | {r.trades} | {_pct(float(r.range_le1tick_share), 0)} | "
          f"{_pct(float(r.close_unchanged_share), 0)} | {_f(float(r.hi_lo_usd), 0)} |")
    A("\n- Najspokojniejsze godziny mają podobny obrót (22–27 BTC/h, ~1 600–2 300 transakcji), ale **różny wygląd**: "
      "w marcu 2025 cena nadal przesuwała się schodkami o 90 USD w godzinę, w 2026 stała w paśmie 4–24 USD z >90% "
      "minut o zakresie 1 tick. Przy tym samym wolumenie świece późniejszego okresu są bardziej „zamrożone”.")
    A(f"\n![anomalie]({FIG}/05_anomalies.png)\n")
    an = pd.DataFrame(res["anomalies"])
    A("| minuta (UTC) | O | H | L | C | BTC | transakcji | zakres bps | zwrot bps | likw. na książce | ADL | backstop | dlaczego |")
    A("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for r in an.itertuples():
        A(f"| {r.minute_start[:16]} | {_f(float(r.open), 0)} | {_f(float(r.high), 0)} | {_f(float(r.low), 0)} | {_f(float(r.close), 0)} | "
          f"{_f(float(r.volume_btc), 0)} | {_f(float(r.trade_count), 0)} | {_f(float(r.range_bps), 0)} | {_f(float(r.ret_bps), 0)} | "
          f"{r.n_liq_book} | {r.n_adl} | {r.n_backstop_transfer} | {r.why} |")
    cd = res["crash_day"]
    A(f"\n- 2025-10-10 (krach): największy zakres minuty {_f(cd['max_range_bps'], 0)} bps, największy |zwrot| "
      f"{_f(cd['max_abs_ret_bps'], 0)} bps, w ciągu doby {_f(cd['liq_book_trades'])} likwidacji na książce, "
      f"{_f(cd['adl'])} ADL, {_f(cd['backstop'])} backstopów (ADL/backstop wykluczone ze świec), {cd['gap_minutes']} "
      "minut luki. Ruch ma ciągłe otoczenie z gigantycznym wolumenem – zachowanie spójne z prawdziwym krachem; brak "
      "dowodu błędu danych. Pozostałe ekstremalne minuty (11.2025, 01.2026, 08.2026, 04.2025) mają ten sam wzór: "
      "kaskada likwidacji na książce, długi knot, szybki powrót – szczególnie istotne dla cech opartych na high/low.")
    A("- Największa różnica open–poprzedni close w całym zbiorze (+126 bps, 2025-10-10 21:17: close 107 409 → open "
      "108 769) jest w tej samej sekwencji krachu; kolejne (−49 bps 2026-08-19 15:28, −27/−24 bps 2025-10-10) też leżą "
      "w sesjach masowych likwidacji. Poza nimi p99 tej różnicy ≈ 1 bps (~1 tick): open to zwykle pierwsza transakcja "
      "tuż po poprzednim close. Duże różnice to ruch między ostatnią transakcją jednej minuty a pierwszą następnej, "
      "nie luka danych (sąsiednie minuty są obecne).")
    A(f"- 10 największych |zwrotów 1m|: [`{TAB}/top_abs_returns.csv`]({TAB}/top_abs_returns.csv); wszystkie z sesji "
      "o masowych likwidacjach na książce.")

    A(f"\n![sezonowość]({FIG}/06_hour_weekday.png)\n")
    A("- Aktywność ma silny profil dobowo-tygodniowy: maksimum w godzinach 13–16 UTC w dni robocze (otwarcie USA), "
      "minimum w nocy UTC i w weekendy. Ten sam kształt w pierwszych i ostatnich 30 dniach, przesunięty w dół w 2026. "
      "Porównania miesięcy różnią się więc głównie poziomem, nie strukturą doby; okna 7/30 dni obejmują pełne tygodnie, "
      "więc nie są obciążone wyborem dni tygodnia (poza niepełnym pierwszym dniem – patrz sekcja 2).")

    # ---- 7 API daily
    api, cp, cmp = res["api"], res["api_checkpoints"], res["api_vs_local"]
    A("\n## 7. Dzienna historia API od 2023 i zgodność z lokalnym 1m\n")
    A(f"- Źródło: publiczne `candleSnapshot` BTC `1d`, pobrane {api['fetched_at']} (surowa odpowiedź: "
      f"`data/hyperliquid/BTC/api_candles_1d/{api['file']}`). {api['candles']} świec od {api['first_candle']}; "
      f"{api['leading_synthetic_zero_days']} początkowych dni ma v=0 i n=0 (świece przed handlem, odrzucone); "
      f"pierwsza niezerowa: **{api['first_nonzero_day']}**; później dni z zerem: {len(api['later_zero_volume_days'])}; "
      f"brakujące dni: {api['missing_days_after_start']}; ostatni pełny dzień: {api['last_completed_day']}. To obserwacja "
      "z API, nie niezależny dowód daty debiutu.")
    A("- Definicja API (zmierzona w etapie 2): OHLC tylko ze zwykłych transakcji, `v`/`n` ze wszystkich poza backstopami. "
      "Wartości `n` są licznikami API; ich znaczenie przed marcem 2025 nie jest walidowane żadnym lokalnym archiwum.\n")
    A("Weryfikacja punktów kontrolnych z instrukcji (przeliczone z bieżącej odpowiedzi API):\n")
    A("| miesiąc | dni | mediana BTC/dzień (podana → przeliczona) | śr. transakcji/min (podana → przeliczona) |")
    A("|---|---:|---:|---:|")
    for c in cp:
        A(f"| {c['month']} | {c['days']} | {c['given_median_btc_day']} → {_f(c['recomputed_median_btc_day'], 4)} | "
          f"{c['given_trades_per_min']} → {_f(c['recomputed_trades_per_min'], 4)} |")
    A("\nWszystkie punkty kontrolne zgadzają się z przeliczeniem (`Σn/(dni·1440)` to średnia całego miesiąca, nie mediana "
      "minut ani udział minut aktywnych).\n")
    A(f"![API dzienne]({FIG}/07_api_daily_since_2023.png)\n")
    am = pd.DataFrame(res["api_monthly"]).set_index("month")
    A(f"Miesięcznie z API (pełna tabela [`{TAB}/api_daily_monthly.csv`]({TAB}/api_daily_monthly.csv)):\n")
    A("| miesiąc | dni | mediana BTC/dzień | min BTC/dzień | śr. transakcji/min | mediana zakresu dnia bps | close |")
    A("|---|---:|---:|---:|---:|---:|---:|")
    for k, r in am.iterrows():
        A(f"| {k}{'*' if r['partial'] else ''} | {r['days']} | {_f(r['volume_btc_median_day'], 1)} | {_f(r['volume_btc_min_day'], 1)} | "
          f"{_f(r['trades_per_min_mean'], 2)} | {_f(r['range_bps_median_day'], 0)} | {_f(r['close_last'], 0)} |")
    lo = res["api_lowest_volume_days"]
    A(f"\n- Najmniej aktywne dni całej historii API to 2023: {', '.join(f'{d['day'][:10]} ({float(d['v']):.1f} BTC, n={d['n']})' for d in lo[:5])}. "
      "W połowie 2023 średnio ~1,8 transakcji/min przy 10–30 BTC/dzień – ok. 2–3 rzędy wielkości mniej (×130 w transakcjach, ×2 000 w wolumenie) niż w "
      "marcu 2025 (~29 tys. BTC/dzień, ~244 transakcji/min). Od lipca do września 2023 liczba transakcji/min jest "
      "niemal stała (~1,6–1,9) przy zmiennym wolumenie – wygląda to na regularny, automatyczny przepływ; z danych "
      "dziennych nie da się tego potwierdzić.")
    A("- Skok aktywności nastąpił w 2024 (styczeń–kwiecień), a od lutego 2025 dzienny obrót i liczba "
      "transakcji są na poziomie zbliżonym do całego lokalnego okresu 1m. Lokalny zbiór zaczyna się więc już w "
      "dojrzałym reżimie aktywności; rynek z 2023 to inny reżim (dzienny zakres cen jest podobnego rzędu, ale aktywność "
      "nieporównywalna).")
    A("- Z danych dziennych **nie** da się wyprowadzić: udziału płaskich minut, rozkładu minutowego, serii zastoju, "
      "knotów 1m ani jakości wykonania. Dla 2023–03.2025 wiemy tylko, ile handlowano w dobie i jaki był zakres doby.")
    qn = cmp["n_rel_diff_quantiles"]
    A(f"- **Zgodność lokalnego 1m z API 1d:** {cmp['days_compared']} wspólnych dni, {cmp['full_coverage_days']} z pełnym "
      f"pokryciem. Liczba transakcji w definicji API (książka + ADL + netting) jest identyczna z `n` API w "
      f"{cmp['n_exact_match_days']}/{cmp['full_coverage_days']} pełnych dni (max różnica {_pct(max(qn.values()), 3)}); wolumen "
      "BTC zgadza się co do zaokrąglenia na wszystkich pełnych dniach. Dotyczy to wszystkich trzech źródeł, także "
      "`node_trades` w pierwszych miesiącach – **brak śladu niespójności źródeł między początkiem a końcem zbioru**. "
      f"Mediana różnicy w dniach z luką też wynosi {cmp['gap_days_n_rel_diff_median']}: API najpewniej powstaje z tych "
      "samych danych węzła, więc ta zgodność nie dowodzi kompletności minut luki. Wariant OHLC API (bez likwidacji) nie "
      "jest porównywany z głównymi świecami – to znana różnica definicji, nie uszkodzenie.")
    sb = pd.DataFrame(res["source_boundary_metrics"])
    A("\nPrzy zmianach źródła (7 dni przed / po):\n")
    A("| granica | okno | pokrycie | transakcje/min p50 | wolumen BTC/min p50 | śr. wielkość transakcji | niezm. close | zakres bps p50 |")
    A("|---|---|---:|---:|---:|---:|---:|---:|")
    for r in sb.itertuples():
        A(f"| {r.boundary[:16]} → {r.to_source} | {r.window} | {_pct(r.coverage, 2)} | {_f(r.trades_min_p50, 0)} | "
          f"{_f(r.vol_btc_min_p50)} | {_f(r.avg_trade_btc_aggregate, 4)} | {_pct(r.close_unchanged_share, 1)} | {_f(r.range_bps_p50)} |")
    A("\n- Zmiany przy granicach (np. spadek aktywności po 25.05.2025) mieszczą się w zmienności tydzień do tygodnia "
      "i pokrywają się ze zmianą zakresu cen; liczniki dzienne zgadzają się z API po obu stronach granic.")

    # ---- 8 conclusions
    A("\n## 8. Wnioski dla projektu\n")
    A("1. **Czy początek zbioru (03.2025) ma mniej aktywnych minut, więcej płaskich świec, dłuższe serie lub inne knoty?** "
      f"Nie. Minut bez transakcji nie ma w żadnym okresie (0 w całym zakresie). Pierwsze 30 dni ma więcej transakcji/min "
      f"(p50 {_f(e['trades_min_p50'], 0)} vs {_f(l_['trades_min_p50'], 0)}), większe zakresy (p50 {_f(e['range_bps_p50'])} vs "
      f"{_f(l_['range_bps_p50'])} bps), mniej niezmienionych zamknięć ({_pct(e['close_unchanged_share'])} vs "
      f"{_pct(l_['close_unchanged_share'])}), krótsze serie (max {e['unchanged_close_run_max_pairs']} vs "
      f"{l_['unchanged_close_run_max_pairs']} par) i proporcjonalnie te same knoty (p50 ~0,12 bps = 1 tick w obu). "
      "Jedynym spokojnym fragmentem startu jest niepełna pierwsza sobota – typowa dla sobót z całego zbioru.")
    A("2. **Aktywność, zmienność BTC, źródła czy kombinacja?** Różnice między okresami idą razem ze zmiennością całego "
      "BTC (dzienna √Σr² p50 "
      f"{_f(e['daily_rv_bps_p50'], 0)} vs {_f(l_['daily_rv_bps_p50'], 0)} bps; ten sam kierunek w dziennych zakresach API) "
      "oraz z poziomem ceny, który zmienia względną wielkość ticka (0,119 vs 0,122 bps w tych oknach, ale 0,085–0,16 bps "
      "w całym zakresie). Źródła/filtry nie tłumaczą różnic: liczniki dzienne zgadzają się z API w każdym źródle, a "
      "granice źródeł nie dają skoku. Korelacja aktywności z zakresem świec nie jest tu traktowana jako przyczynowość.")
    A("3. **Rynek z 2023 vs początek zbioru 1m:** z API 1d – w 2023 obrót 10–1 000 BTC/dzień i 1,6–16 transakcji/min, "
      "czyli ok. 2–3 rzędy wielkości poniżej marca 2025; aktywność dojrzała w 2024 i od początku 2025 jest stabilna. "
      "Dane dzienne pozwalają porównać poziom obrotu, liczby transakcji i zakresu doby; nie pozwalają ocenić struktury "
      "minut, zastoju w ticku ani knotów. Wniosków o minutach z 2023 nie wyciągamy.")
    A("4. **Osobne reżimy / okres początkowy?** Liczby nie uzasadniają usuwania ani osobnego traktowania początku "
      "lokalnego zbioru. Uzasadniają natomiast **raportowanie wyników per reżim zmienności/aktywności** (np. miesiące "
      "o wysokiej vs niskiej √Σr², weekend vs dni robocze, okresy niskiej ceny z większym tickiem względnym), bo zastój w "
      "ticku zmienia się w czasie kilkukrotnie (miesięcznie 0,9–15% minut z zakresem ≤1 tick, 1,5–10,6% niezmienionych close). Granic nie wybieramy po rentowności. Historii sprzed 03.2025 (inny reżim "
      "aktywności) nie należy doklejać do uczenia na danych 1m bez osobnej analizy, nawet jeśli zostanie kupiona.")
    A("5. **Cechy wrażliwe na zastój/ticki/skalę wolumenu** (dla Oracle → własne cechy → Student; bez fitowania teraz):")
    A("   - zwroty 1m, kierunek świecy, `close==open`, znak zwrotu: 4–14% par ma |Δclose| ≤ 1 tick, więc cechy znaku/"
      "kierunku są zdominowane przez odbicie bid/ask w spokojnych godzinach; lepiej horyzonty wielominutowe lub progi "
      "wyrażone w tickach i bps jednocześnie;")
    A("   - zakres/knoty/ATR w bps: dolna granica = 1 tick, czyli 0,085–0,17 bps zależnie od ceny – ta sama cisza rynkowa "
      "daje różne bps w 2025 i 2026; normalizacja przez zmienność kroczącą zamiast stałych progów;")
    A("   - wolumen i liczba transakcji: poziom zmienia się z reżimem (×1,5–2 między miesiącami) i z porą doby/dniem "
      "tygodnia; używać względnych miar (z-score wobec okna kroczącego, profil godzinowy), nie absolutnych BTC;")
    A("   - średnia wielkość transakcji: stabilna między okresami – mało informacji o reżimie;")
    A("   - ekstremalne minuty z likwidacjami: knot do 650 bps w minucie; cechy oparte na high/low i stopy w etykietach "
      "Oracle trzeba liczyć z tym ogonem (bez winsoryzacji danych; ewentualne obcięcie tylko w cechach, jawnie);")
    A("   - luki: 362 minuty, głównie weekendowe; okna cech przerywane luką (`features.window_valid`), zwroty przez lukę "
      "nie są liczone.")
    A("   Niezależne pipeline'y Oracle pozostają bez zmian; ten raport opisuje dane, nie zmienia konstrukcji.")
    A("6. Obrót i liczba transakcji **nie** są miarą płynności książki, spreadu ani market impact; tego tu nie mierzymy i "
      "V1 nie dokłada ograniczeń wykonania (sekcja 9).")

    # ---- 9 V1 + reproduce
    A("\n## 9. Aktualne założenia V1 i powtórzenie analizy\n")
    A("Decyzje użytkownika z 2026-11-04 (nadrzędne wobec etapu 2), zapisane w `trilevel_v1` (`config.py`, `sim.py`, "
      "`sizing.py`) i w `reports/hyperliquid_v1_1x_readiness.md` §4:")
    A("- **pojedyncze wejście → utrzymanie → wyjście, bez dokładania**; ilość BTC ustalona przy wejściu stała do wyjścia; "
      "ponowny sygnał ani wzrost equity nie zwiększają pozycji; flip = zamknięcie + nowe wejście (dwie prowizje);")
    A("- limit 1× dotyczy sizingu nowego wejścia (z rezerwą prowizji, slippage i zaokrągleniem do 0,00001 BTC); "
      "**brak ciągłego utrzymywania ≤1×** – automatyczna redukcja przy dryfie wyłączona domyślnie "
      "(`V1Config.drift_reduction=False`);")
    A("- kierunek z konfiguracji (`allow_long`, `allow_short`; bez zmian względem etapu 2). W repo nie ma jeszcze "
      "specyfikacji Oracle; wcześniejszy Oracle (osobne repo) generował pary long 1→−1 – zakresu nie rozszerzano;")
    A("- **ignorujemy płynność wykonania i własny wpływ na cenę** (brak market impact, limitu udziału w wolumenie, "
      "przycinania do obrotu); prowizje i funding zostają; `slippage_bps` (domyślnie 2 bps) to istniejący stały parametr "
      "kosztu, nie model płynności;")
    A("- luka źródłowa nadal blokuje decyzję – brak ceny nie jest wymyślany; analiza aktywności służy cechom i "
      "targetom, nie blokowaniu zleceń.")
    A("\nPowtórzenie (PowerShell, z katalogu repo):\n")
    A("```powershell\n$env:PYTHONPATH = \"$PWD\\src\"\n.\\.venv\\Scripts\\python.exe -m pip install -r requirements.txt   "
      "# matplotlib do wykresów\n.\\.venv\\Scripts\\python.exe -m hlhist ohlcv-profile              # pobiera świeże API 1d (mały odczyt, bez AWS)\n"
      ".\\.venv\\Scripts\\python.exe -m hlhist ohlcv-profile --no-fetch   # używa ostatniej zapisanej odpowiedzi API\n```\n")
    A(f"Wyniki: ten raport, wykresy `reports/{FIG}/`, tabele CSV `reports/{TAB}/` (windows, monthly, daily, "
      "api_daily_monthly, api_vs_local_daily, source_boundaries, anomalies, top_abs_returns, quiet_hours, "
      "first_day_vs_same_weekday_hours), pełny wynik JSON `data/hyperliquid/manifests/ohlcv_time_profile.json` "
      "(poza git). Analiza czyta tylko świece 1m i ich metadane (bez transakcji, bez S3).")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")
