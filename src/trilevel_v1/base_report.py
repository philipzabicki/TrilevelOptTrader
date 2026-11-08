"""reports/base_features_history_live.md from the stored BASE artifacts (no recomputation)."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import orjson

from hlhist.io import atomic_write_text

from . import base_features as bf
from . import base_live as bl

UTC = timezone.utc
REPORT = bf.REPO / "reports" / "base_features_history_live.md"


def _j(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _bench(name: str) -> list[dict]:
    p = bf.REPO / "benchmarks" / "results" / f"{name}.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines() if x] if p.exists() else []


def _fmt(x, nd=4):
    if x is None:
        return "–"
    if isinstance(x, float):
        return f"{x:.{nd}g}"
    return str(x)


def _du(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def run(tests: str | None = None) -> int:
    cfg = bf.load_config()
    root = bf.output_root(cfg)
    inp, man, chk, aud, rd = (_j(root / n) for n in ("input_check.json", "manifest.json", "checks.json", "audit.json",
                                                    "resume_demo.json"))
    try:
        sess = bl.newest_session(cfg)
    except FileNotFoundError:
        sess = None
    cmp_ = _j(sess / "compare.json") if sess else None
    summ = _j(sess / "summary.json") if sess else None
    online = [orjson.loads(x) for x in (sess / "online.jsonl").read_bytes().splitlines() if x] if sess else []
    L = []
    w = L.append
    w("# BASE — historia i live (`base-1.0`)\n")
    w(f"Wygenerowano {datetime.now(UTC):%Y-%m-%d %H:%M} UTC z artefaktów w `{cfg['output']['root']}` "
      f"(`python -m hlhist base-report`). Kontrakt: [docs/base_features_contract.md](../docs/base_features_contract.md), "
      f"konfiguracja: `configs/base_features.json`. Kod: `code_id` `{man['code_id']}`, git `{man['git_head']}`.\n")
    w("Zakres etapu: dane, BASE, adaptery źródeł, zapis, testy, raport. Bez generatorów parametrycznych, feature-fit, "
      "Studentów, ML, zmian Oracle'ów i handlu.\n")

    w("## 1. Wynik\n")
    core_ok = inp["ok"] and chk["ok"] and (rd or {}).get("ok", False)
    w(f"- **Rdzeń: {'GOTOWY' if core_ok else 'NIEGOTOWY'}** — 11 cech dla całego zamrożonego zakresu "
      f"({man['range']['rows']:,} minut, {man['partitions']} partycji dziennych), weryfikacja `{chk['ok']}`, "
      f"resume/aktualizacja `{(rd or {}).get('ok')}`.".replace("850,392", "850 392"))
    live_ok = bool(cmp_ and cmp_.get("replay_equals_online") and cmp_.get("batch_equals_online_all")
                   and cmp_.get("restart", {}).get("restart_equals_full"))
    if cmp_:
        w(f"- **Test live (publiczny feed, bez zleceń): {'ZALICZONY' if live_ok else 'NIEZALICZONY'}** — sesja "
          f"`{sess.name}`, {summ['budget_s']} s połączenia, {cmp_['online_commits']} zatwierdzonych minut "
          f"({sum(1 for r in online if r['has_candle'])} świec).")
    else:
        w("- **Test live: NIEWYKONANY** (brak nagrania).")
    w(f"- Predyktory rdzenia ({len(man['core_feature_columns'])}): " + ", ".join(f"`{c}`" for c in man["core_feature_columns"]))
    w(f"- Włączone rozszerzenia ({len(man['enabled_extension_columns'])}): "
      + ", ".join(f"`{c}`" for c in man["enabled_extension_columns"]))
    w("- Niewłączone: `perp_oracle_log_basis` (audyt/probe, powód w §4). Pięć odrzuconych pól jakości danych nie "
      "występuje w żadnej liście.\n")

    w("## 2. Wejście i pokrycie\n")
    w("| Pozycja | Wartość |\n| --- | --- |")
    for k, v in (("wersja świec", f"`{inp['bar_version']}` (promowana {inp['promoted_at']})"),
                 ("zakres UTC", f"[{inp['start']}, {inp['end_exclusive']})"),
                 ("minuty / oczekiwane", f"{inp['minutes']} / {inp['expected_minutes']} (ciągła siatka: {inp['contiguous']})"),
                 ("statusy", str(inp["status_counts"])), ("jakość", str(inp["quality_counts"])),
                 ("płaskie świece (bez zmian)", f"{inp['flat_candles']} / oczekiwane {inp['expected_flat_candles']}"),
                 ("input_state BASE", str(man["input_state_counts"])),
                 ("null w rdzeniu", str(man["null_counts"])),
                 ("null w rozszerzeniach", str(chk.get("extensions", {}).get("null_counts")))):
        w(f"| {k} | {v} |")
    fl = chk["flat_candles"]
    w(f"\n88 płaskich świec (`H = L`, O = H = L = C): zakres 0 ({fl['range_all_zero']}), ilorazy neutralne 0 "
      f"({fl['pressure_all_zero']}, {fl['location_all_zero']}), streak 0 (doji, {fl['streak_all_zero']}); świece nie "
      f"są modyfikowane. Luki: {chk['gaps']['missing_minutes']} minut `source_gap` → wszystkie cechy świecowe null "
      f"({chk['gaps']['candle_features_null_on_missing']}); {chk['gaps']['minutes_after_gap']} minut po luce: zmiany "
      f"jednominutowe null ({chk['gaps']['changes_null_after_gap']}), streak od ±1/0 ({chk['gaps']['streak_restarts_after_gap']}). "
      f"Pierwsze dwie minuty zakresu są luką źródła; pierwsza świeca zakresu rozpoczyna nową obserwowaną serię.\n")

    w("## 3. Weryfikacja\n")
    w(f"Tolerancja ustalona w konfiguracji przed porównaniami: atol {chk['tolerance']['atol']}, rtol "
      f"{chk['tolerance']['rtol']}; ścieżki tego samego kernela wymagają dokładnej równości.\n")
    w("| Kontrola (rzeczywiste dane, cały zakres) | Wynik | Maks. różnica |\n| --- | --- | --- |")

    def mx(r):
        vals = [c.get("max_abs_diff", 0.0) for c in r["columns"].values()]
        return _fmt(max(vals) if vals else 0.0)
    w(f"| zapisany Parquet (partycje dzienne) = batch jednym wywołaniem | {chk['stored_vs_batch_one_call']['ok']} | {mx(chk['stored_vs_batch_one_call'])} |")
    w(f"| zapis/odczyt Parquet, schema (Float64/Int32/Int8) | {chk['write_read_roundtrip']['ok'] and chk['write_read_roundtrip']['schema_equal']} | {mx(chk['write_read_roundtrip'])} |")
    for c in chk["chunkings"]:
        w(f"| losowy podział na {c['chunks']} chunków + checkpoint JSON na każdej granicy | {c['ok'] and c['end_state_equal']} | 0 |")
    ir = chk["incremental_per_row"]
    w(f"| incremental `update_closed_candle` wiersz po wierszu, {ir['restarts_from_json']} restartów z checkpointu | {ir['ok'] and ir['end_state_equal']} | {mx(ir)} |")
    w(f"| idempotentne ponowienie zatwierdzonej minuty | {chk['idempotent_resend_equal']} | – |")
    for p in chk["prefix_invariance"]:
        w(f"| prefix invariance ({p['prefix_rows']} wierszy) | {p['ok']} | 0 |")
    w(f"| niezależna referencja Polars (wyrażenia, streak przez run id) | {chk['independent_reference']['ok']} | {mx(chk['independent_reference'])} |")
    w(f"| widok decyzji w czasie referencyjnym = wiersze kanoniczne | {chk['decision_view_reference']['ok']} | {mx(chk['decision_view_reference'])} |")
    w(f"| decyzja 1 ms przed `bar_end` używa minuty t−1 (świeca niedostępna wcześniej) | {chk['decision_view_1ms_early_uses_previous_minute']} | – |")
    if chk.get("extensions"):
        e = chk["extensions"]
        w(f"| rozszerzenia: zapis = przeliczenie, klucz = rdzeń, join 1:1 | {e['ok']} | {mx(e['stored_vs_recomputed'])} |")
        w(f"| funding: rekord nigdy przed dostępnością (czas + opóźnienie ≤ decyzja) | {e.get('funding_never_future')} | – |")
    if rd:
        w(f"| aktualizacja przyrostowa (prefiks do 2026-10-01 → koniec): dni liczone | {rd['update_to_frozen_end']['computed']} z {rd['update_to_frozen_end']['days']} | – |")
        w(f"| resume po symulowanej awarii (5 meta + 1 plik ext usunięte): dni liczone | {rd['resume_after_simulated_crash']['computed']} | – |")
        w(f"| ponowne uruchomienie bez zmian: dni liczone | {rd['rerun_no_change']['computed']} | – |")
        w(f"| wynik aktualizacji/resume = główny zbiór (sha256 {rd['partitions']} plików, treść, checkpoint) | {rd['sha256_equal_main'] and rd['content_equal_main'] and rd['checkpoint_equal_main']} | 0 |")
    cal = chk["calendar_midnight_rows"]
    w(f"\nKalendarz: świeca 23:59 → decyzja 00:00 następnej doby: sin = {cal[0][2]}, cos = {cal[0][3]}, dzień "
      f"tygodnia następnej doby (np. `{cal[0][0]}` → {cal[0][4]}). Testy jednostkowe: `tests/test_base_features.py` "
      f"(świece ręczne, luki, streak, chunking/restart, prefix, UTC/DST, dostępność, idempotencja, rozszerzenia, silnik live)."
      + (f" Wynik pytest: {tests}." if tests else "") + "\n")

    w("## 4. Audyt rozszerzeń\n")
    a = aud
    tc, ts, fu, ob = a["trade_count"], a["taker_side"], a["funding"], a["oracle_basis"]
    sem = (cmp_ or {}).get("semantics", {})
    sv = sem.get("side_vs_book", {})
    snap = (cmp_ or {}).get("snapshot_vs_own", {})
    nf = sem.get("funding_new_records", {})
    nrule = sem.get("next_funding_rule_vs_predicted", {})
    ap = fu.get("api_recheck", {})
    w("| Kandydat | Źródło i pola | Jednostki | Semantyka | Zakres historyczny / luki | Czas dostępności | Odpowiednik live | Wynik porównania | Decyzja |")
    w("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    w(f"| `log_trade_count_1m` | świece: `trade_count` (deduplikacja `tid` / klucz node_trades); live: WS `trades` `tid`,`time` | log1p(liczba) | transakcje na księdze (zwykłe + likwidacje na księdze), bez backstop/ADL/netting | {tc['valid_minutes']} minut, null na poprawnych {tc['null_on_valid']}; luki = 362 minuty `source_gap` | koniec minuty (jak świeca) | agregacja `trades` po `(coin, tid, time)`, bez stron z vaultem likwidatora | historia: `trade_count` = API `n` na {tc['api_candle_n_check']['common_minutes']} minutach (niezgodności {tc['api_candle_n_check']['trade_count_mismatch']}); live: własne N = późniejszy `candleSnapshot.n` (niezgodności {snap.get('n')}) | **włączona** |")
    w(f"| `taker_imbalance_1m` | świece: `taker_buy_volume_btc_e8`, `volume_btc_e8` (strona agresora: `side` node_trades, fill z `crossed=true`); live: WS `side` | [−1, 1] | strona agresora, wolumen bazowy BTC, ten sam zbiór transakcji | {ts['valid_minutes']} minut, null {ts['null_on_valid']}, `taker_buy > V`: {ts['taker_buy_gt_volume']}, tid bez takera: {ts['sidecar_tid_no_taker']} | koniec minuty | `side` WsTrade | live: `side` zgodny z agresorem względem poprzedniego bbo w {sv.get('aggressor_consistent')}/{sum(sv.get(k, 0) for k in ('aggressor_consistent', 'opposite', 'inside_spread'))} transakcji (przeciwnie {sv.get('opposite')}) | **włączona** |")
    nf_txt = "; ".join(f"{v['record_time'][11:23]}: pierwszy odbiór +{v['first_seen_after_record_s']:.1f} s, ostatni polling bez rekordu +{_fmt(v['last_poll_without_it_sent_after_record_s'], 3)} s" for v in nf.values()) or "brak nowego settlementu w nagraniu"
    w(f"| `last_known_funding_rate` | `fundingHistory`: `time`, `fundingRate` (lokalny plik + polling live) | ułamek / 1 h, bez ×8 ani /8 | rozliczona stawka (nie `funding` z asset ctx, nie `predictedFundings`) | {fu['records_in_range']} rekordów, kroki godzin {fu['hour_steps']}, spóźnione rekordy {fu['late_records']}; plik do {fu['file_last']} | historia: czas rekordu + {cfg['funding']['history_publication_lag_s']:.0f} s (**założenie**); live: pierwszy odbiór | polling publiczny co {cfg['live']['funding_poll_s']} s (gęsto przy pełnej godzinie) | ponowny odczyt API ostatnich 3 dni: {ap.get('common')} wspólnych, różnice {ap.get('string_mismatch')}; publikacja live: {nf_txt} | **włączona** (opóźnienie historyczne jako założenie) |")
    w(f"| `time_to_next_funding_seconds` | harmonogram godzinowy (pełne godziny UTC) | s, (0, 3600] | następny settlement ściśle po decyzji | harmonogram potwierdzony: {fu['records_in_range']} rekordów w kolejnych godzinach | reguła z czasu decyzji | ta sama reguła; kontrola `predictedFundings` HlPerp | `nextFundingTime` ≠ reguła w {nrule.get('mismatch')}/{nrule.get('checks')} odczytach (API zwracało pełną godzinę ostatniego, nie następnego settlementu) | **włączona** (reguła; pole API nieużywane) |")
    w(f"| `perp_oracle_log_basis` | `asset_ctxs.oracle_px` (archiwum S3, lokalne pliki dzienne); live: WS `activeAssetCtx.oraclePx` | log | close świecy vs oracle as-of decyzji, wiek ≤ {ob['max_age_s']:.0f} s | {ob['snapshots']} migawek co {ob['spacing_s_quantiles'][0.5] if 0.5 in ob['spacing_s_quantiles'] else ob['spacing_s_quantiles'].get('0.5')} s na pełnej minucie ({ob['second_of_minute_zero_share']:.4f}); brak dnia {ob['missing_day_files']}, {ob['gaps_over_120s']} luk > 120 s ({ob['gap_hours_over_120s']:.0f} h), ostatnia migawka {ob['last_snapshot']}; pokrycie {ob['coverage']:.3f} | czas migawki archiwum (rzeczywisty czas publikacji nieznany) | `activeAssetCtx` (odbiór co ~1–3 s) | brak porównania tej samej chwili archiwum ↔ live (wymaga S3 dla dnia nagrania; profil `hyperliquid-agent` niedostępny na tej maszynie) | **niewłączona** (probe w audycie i w nagraniu live) |")
    w("\nPozostała rozbieżność live ↔ historia dla liczby transakcji, wolumenu i imbalance: w minutach z ADL / vault "
      f"netting (historycznie {tc['minutes_with_adl_or_vault_netting']} minut, {tc['minutes_with_adl_or_vault_netting'] / tc['valid_minutes']:.3%}) "
      "nie wiadomo, czy publiczny `trades` zawiera te zdarzenia (WS nie ma klasy zdarzenia); backstop jest wyłączany po "
      f"vaulcie likwidatora (historycznie {tc['minutes_with_backstop']} minut). W nagraniu nie wystąpiło żadne takie zdarzenie, "
      "więc tej części nie zweryfikowano.\n")

    if cmp_:
        w("## 5. Test live\n")
        w(f"Sesja `{sess.name}` (`{summ['started_at']}` → `{summ['ended_at']}`), budżet {summ['budget_s']} s, publiczne kanały "
          "WS `trades`, `candle`, `activeAssetCtx`, `bbo` + REST `fundingHistory`, `predictedFundings`, później "
          "`candleSnapshot` (tylko porównanie). Nagranie bez adresów użytkowników. Liczniki: "
          f"{summ['counters']}.\n")
        w("| Minuta (UTC) | Stan | Zatwierdzona po `bar_end` [s] | N | O / H / L / C (własne) | V własne | snapshot o/h/l/c/v/n zgodne | log_return_1m | streak | imbalance | funding | do fundingu [s] |")
        w("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        cc = {r["minute"]: r for r in cmp_["candle_comparison"]}
        for r in online:
            mm = datetime.fromtimestamp(r["minute_start_ns"] / 1e9, UTC).strftime("%H:%M")
            c = cc.get(mm, {})
            eq = all(c.get(f"snap_{k}") == c.get(f"own_{k}") for k in ("o", "h", "l", "c", "v", "n")) if "snap_o" in c else None
            f, x = r["features"], r["ext"]
            w(f"| {mm} | {f['input_state']} | {(r['committed_at_ns'] - r['minute_start_ns'] - bf.NS_MIN) / 1e9:.2f} | "
              f"{_fmt(r['trade_count'])} | {_fmt(r['open'], 7)} / {_fmt(r['high'], 7)} / {_fmt(r['low'], 7)} / {_fmt(r['close'], 7)} | "
              f"{_fmt(r['volume_btc'], 7)} | {_fmt(eq)} | {_fmt(f['log_return_1m'])} | {_fmt(f['signed_candle_streak'])} | "
              f"{_fmt(x['taker_imbalance_1m'])} | {_fmt(x['last_known_funding_rate'])} | {_fmt(x['time_to_next_funding_seconds'])} |")
        rs = cmp_.get("restart", {})
        w(f"\n- Replay nagranych odbiorów = wynik online (wszystkie pola, bajtowo): **{cmp_['replay_equals_online']}** "
          f"({cmp_['messages']} komunikatów, {cmp_['replay_s']} s).")
        w(f"- Batch (kernel batch + kalendarz + funkcje rozszerzeń) na zatwierdzonych wejściach = online: "
          f"**{cmp_.get('batch_equals_online_all')}** ({cmp_.get('batch_equals_online')}).")
        w(f"- Restart z checkpointu po komunikacie {rs.get('checkpoint_after_message')} ({rs.get('commits_before')} "
          f"zatwierdzeń przed): wynik = pełny replay **{rs.get('restart_equals_full')}**; z ponownym podaniem 300 "
          f"komunikatów sprzed checkpointu: **{rs.get('overlap_refeed_300_equals_full')}** "
          f"({rs.get('overlap_duplicates_ignored')} duplikatów zignorowanych), stan końcowy równy: {rs.get('end_state_equal')}.")
        w(f"- Świece własne vs późniejszy `candleSnapshot`: różnice {cmp_['snapshot_vs_own']}; ostatnia aktualizacja WS "
          f"`candle` vs snapshot: {cmp_['snapshot_vs_ws_last']}. Snapshot nie zasila replayu. Uwaga: OHLC API pomija "
          "likwidacje — zgodność w tych minutach nie dowodzi zgodności w minutach z likwidacjami.")
        lag = sem.get("arrival_lag_ms_quantiles", {})
        w(f"- Opóźnienie odbioru transakcji (czas lokalny − `time` giełdy, zawiera przesunięcie zegarów): kwantyle "
          f"0/50/90/99/100%: {', '.join(_fmt(lag.get(k), 4) for k in ('0.0', '0.5', '0.9', '0.99', '1.0'))} ms; "
          f"opóźnienie zatwierdzenia {cfg['live']['commit_delay_s']} s; korekty po zatwierdzeniu: "
          f"{summ['counters'].get('late_corrections')}.")
        tm = [x["engine_ns"] / 1e6 for x in summ.get("commit_timing", [])] if cmp_ else []
        if summ.get("jit_warmup_s") is not None:
            w(f"- Zimny start procesu live: rozgrzanie kernela (ładowanie cache Numba / kompilacja) {summ['jit_warmup_s']:.3f} s "
              "przed połączeniem; poniższe czasy są po rozgrzaniu.")
        if tm:
            tm.sort()
            w(f"- Czas obliczeń live na krok zatwierdzenia (agregacja minuty + kernel + widoki + rozszerzenia): mediana "
              f"{tm[len(tm) // 2]:.3f} ms, maks. {tm[-1]:.3f} ms ({len(tm)} kroków).")
        ws_t = [c.get("ws_T") for c in cmp_["candle_comparison"] if c.get("ws_T")]
        if ws_t:
            w(f"- Mapowanie `t/T` kanału `candle`: `T mod 60 000` = {sorted({t % 60_000 for t in ws_t})} ms (`t` = otwarcie, "
              "`T` = ostatnia milisekunda przedziału). Ostatnia aktualizacja WS po `bar_end`: "
              f"{[round(c.get('ws_last_update_after_bar_end_ms', 0)) for c in cmp_['candle_comparison']]} ms "
              "(ujemna = ostatnia aktualizacja przed końcem przedziału); odbiór aktualizacji kanału `candle` nie jest "
              "dowodem finalności, finalność daje reguła zatwierdzenia na własnej agregacji `trades`.")
        w("")

    w("## 6. Pomiary\n")
    b = _bench("base_build_full")
    w("Sprzęt/wersje jak w docs/PERFORMANCE.md §1 (i7-13650HX 14C/20T, 63,7 GB, Windows 11, Python 3.14, polars 2.1.0, "
      "numba 0.68.1). Pomiar: `benchmarks/harness.py` (czas ścienny, szczyt RSS drzewa procesów).\n")
    w("| Przebieg | Czas [s] mediana [min–max] | Szczyt RSS [MB] |\n| --- | --- | --- |")
    for r in b:
        w(f"| {r['label']} | {r['wall_median_s']} [{r['wall_min_s']}–{r['wall_max_s']}] ×{len(r['runs'])} | {r['peak_rss_mb_max']} |")
    lb = man["last_build"]
    bt = chk.get("backend_timing_s", {})
    w(f"\n- Ostatni pełny przebieg: odczyt {lb.get('read_s')} s, obliczenia {lb.get('compute_s')} s, zapis równoległy "
      f"({lb.get('write_threads')} wątki I/O). Kompilacja kernela po zmianie kodu ~0,59 s; ładowanie z cache Numba "
      f"~0,23 s/proces.")
    if bt:
        w(f"- Backend (cały zakres, 3 powtórzenia): kernel Numba z ramką rdzenia {min(bt['numba_kernel_full_core_frame']):.3f} s "
          f"vs wyrażenia Polars (same cechy świecowe) {min(bt['polars_expressions_candle_only']):.3f} s → wybrany kernel "
          "(też jedyna ścieżka incremental). GPU nie jest użyte: obliczenia to < 3 s z ~6 s, reszta to I/O; transfer "
          "i inicjalizacja CUDA nie skróciłyby całego zadania (nieuruchamiane, nieweryfikowane).")
    w(f"- Incremental po rozgrzaniu: {ir['seconds']} s dla {man['range']['rows']} wywołań `update_closed_candle` "
      f"(~{ir['seconds'] / man['range']['rows'] * 1e6:.1f} µs/minuta, z restartami).")
    w(f"- Rozmiar wyniku: core {_du(root / 'core') / 2**20:.1f} MB, ext {_du(root / 'ext') / 2**20:.1f} MB (ZSTD, "
      f"{man['partitions']} partycji dziennych każdy).\n")

    w("## 7. Założenia niepotwierdzalne empirycznie\n")
    w(f"1. Historyczna dostępność świecy: `decision_time = bar_end` (opóźnienie 0 s) — historia nie przechowuje czasu "
      "odbioru; w live zmierzone opóźnienie odbioru + reguła zatwierdzenia dają `committed_at ≈ bar_end + 2 s`. Eksport "
      "referencyjny nie dowodzi zgodności opóźnień historycznych; widok z innym opóźnieniem: `decision_view(..., availability_lag_s)`.")
    w(f"2. Publikacja stawki fundingu w historii: czas rekordu + {cfg['funding']['history_publication_lag_s']:.0f} s. "
      "Dzisiejszy odczyt API nie dowodzi milisekundy historycznej publikacji; pomiar live (§4) dotyczy jednego settlementu.")
    w("3. Kolejność transakcji z tym samym `time` w live: kolejność odbioru (historia: blok + indeks zdarzenia).")
    w("4. Brak zdarzeń ADL / vault netting w publicznym `trades` — niezweryfikowane (§4).\n")

    w("## 8. Ograniczenia i blokery\n")
    w("- Brak profilu AWS `hyperliquid-agent` na tej maszynie (`~/.aws` nie istnieje): nie wykonano porównania nagranych "
      "`tid` live z archiwum S3 (`node_fills_by_block`) ani archiwum `asset_ctxs` z odbiorem live. To ograniczenie "
      "wykonania, nie wynik zaliczony; dotyczy głównie `perp_oracle_log_basis`.")
    w("- `harness.py` zapisuje `commit: unknown`, gdy `git` nie jest w PATH PowerShella; commit podaje raport/manifest.")
    w("- Test live trwał ≤ 5 min; nie testowano długich rozłączeń (reguła: minuta niekompletna → null) poza testem "
      "jednostkowym silnika z reconnectem.")
    w("- Etap kończy się na BASE: generatory parametryczne, feature-fit i Studenci wymagają osobnego uzgodnienia.\n")

    w("## 9. Komendy (PowerShell)\n")
    w("```powershell\n$env:PYTHONPATH = \"src\"\n"
      ".\\scripts\\run_base_features.ps1                     # inputs, build (resume), check, resume, audit, report\n"
      ".\\scripts\\run_base_features.ps1 -Live              # + ograniczony test live (300 s, bez zleceń) i porównania\n"
      ".\\.venv\\Scripts\\python.exe -m hlhist base-features --stage build --force   # pełne przeliczenie\n"
      ".\\.venv\\Scripts\\python.exe -m hlhist base-features --stage build --end 2026-11-03T00:00:00Z  # aktualizacja/resume\n"
      ".\\.venv\\Scripts\\python.exe -m hlhist base-live --stage record --seconds 300\n"
      ".\\.venv\\Scripts\\python.exe -m hlhist base-live --stage compare [--session <id>]\n"
      ".\\.venv\\Scripts\\python.exe -m pytest -q tests\\test_base_features.py\n```\n")
    atomic_write_text("\n".join(L) + "\n", REPORT)
    print(f"wrote {REPORT}")
    return 0
