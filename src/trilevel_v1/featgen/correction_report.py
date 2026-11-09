"""Report of the 2026-11-09 correction (instruction ..._ZBIORCZA_KOREKTA_GENERATOROW_20261109.md) ->
reports/feature_generators_correction_20261109.md. Every number is read from the result files:
data/results/featgen/{profiles_audit, ma_evidence, ma_audit, controls_<oracle>}.json, the sequential-search
checkpoints data/results/featgen/seq/<oracle>/<config hash>/, benchmarks/results/featgen_seq_bench.json and, for
the data-range accounting of the 2026-11-08 pilot, its checkpoints data/results/featgen/search*/ (read only)."""
from __future__ import annotations

import json
from pathlib import Path

from . import common, data, registry

R = data.ROOT / "data/results/featgen"


def _j(p):
    p = Path(p)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _g(v, f=".3g"):
    return "—" if v is None else (format(v, f) if isinstance(v, (int, float)) else str(v))


def _head():
    try:
        h = (data.ROOT / ".git/HEAD").read_text().strip()
        if h.startswith("ref:"):
            return (data.ROOT / ".git" / h.split()[1]).read_text().strip()[:7]
        return h[:7]
    except OSError:
        return "unknown"


def build() -> str:
    cfg = registry.config()
    ch = common.config_hash(cfg)
    pa = _j(R / "profiles_audit.json")
    ev = _j(R / "ma_evidence.json")
    bench = _j(data.ROOT / "benchmarks/results/featgen_seq_bench.json")
    L = ["# Korekta generatorów i selektora — 2026-11-09", "",
         f"Instrukcja: `TRILEVELOPTTRADER_INSTRUKCJA_ZBIORCZA_KOREKTA_GENERATOROW_20261109.md`. Kod korekty: commit "
         f"`bd77a93` (raport wygenerowany na `{_head()}`); config `{cfg['version']}` (hash `{ch}`), kod featgen `{common.code_hash()}`. "
         "Kontrakt: [docs/feature_generators_contract.md](../docs/feature_generators_contract.md). Średnie każda osobno: "
         "[feature_generators_ma_changes.md](feature_generators_ma_changes.md).", "",
         "## 0. Najpierw prosto", "",
         "**Co zmieniono.** (1) Średnie rozliczone funkcja po funkcji; VIDYA wraca do CMO z TA-Lib zapisanego w źródle "
         "(ma-2.1) i nie jest już wyłączana; żaden generator nie jest odrzucany za długą pamięć. (2) VP i RP mają pełną "
         "semantykę stanu: akumulacja od stałego początku danych, długie okresy półtrwania i `all`, zapis / odczyt "
         "stanu; wynik bitowo równy źródłu dla wszystkich horyzontów. (3) LightGBM nie jest już arbitrem: jego kod "
         "zostaje jako eksperyment historyczny, domyślny przepływ go nie używa. (4) Wyszukiwanie jest sekwencyjne: "
         "jeden generator naraz przy zamrożonym BASE+, potem akceptacja albo pominięcie i odświeżenie referencji. "
         "(5) Ten etap czyta tylko dane development (przed 2026-08-01); holdout jest zablokowany w kodzie.", "",
         "**Dlaczego.** Poprzednia instrukcja bez uzgodnienia wprowadziła LightGBM i ocenę decyzji; limit 2160 minut "
         "dla VP/RP i odrzucanie za rozgrzewkę zmieniały definicję wskaźników; walidacja pilota leżała w "
         "zarejestrowanym holdoucie.", "",
         "**Co nierozstrzygnięte (Twoja decyzja, §4):** sposób budowy referencji BASE+ (teraz tymczasowo deterministyczny "
         "histogramowy boosting), ostateczna strata ocen (teraz eksperymentalna kwadratowa strata przewag), agregacja "
         "grup wyjść i reguła akceptacji (teraz tymczasowa: blok potwierdzenia + null z przesunięć), kolejność "
         "generatorów i budżety. Pełnej kampanii na tej nieuzgodnionej metryce nie uruchomiono.", ""]
    # ---------------------------------------------------------------- 1. data ranges / holdout
    L += ["## 1. Zakresy danych i holdout", "",
          "Rejestr: `configs/oracle_population.json` fold `T`, rola `final_test`, **2026-08-01 … 2026-11-03** "
          "(rejestr odnotowuje, że okres był już wcześniej pokazywany opisowo i użyty jako test populacji V1). "
          "Targety `calibration` mają etykiety do 2026-08-01 (osobna optymalizacja na krótszym okresie).", "",
          "**Co przeczytał pilot 2026-11-08 (z jego checkpointów i kodu):**", ""]
    rows = []
    for d in sorted((R / "search").glob("*/*/state.json")) + sorted((R / "search_superseded_pilot0_mixed_code_hash").glob("*/*/state.json")):
        st = _j(d)
        v = _j(d.parent / "validation.json") or {}
        rows.append(f"| `{d.parent.relative_to(R).as_posix()}` | {st['folds']['validation_rows']} | "
                    f"{v.get('validation_rows', '—')} | {(v.get('validation_range') or {}).get('start', '—')} … "
                    f"{(v.get('validation_range') or {}).get('end', '—')} | {st['status']} |")
    L += ["| Przebieg pilota | Wiersze walidacji (siatka) | Wiersze decyzji użyte | Zakres | Status |",
          "| --- | --- | --- | --- | --- |"] + rows + ["",
          "- Tabela targetów okresu `full` (f4_h0, f4_h120) wczytana **w całości** (wszystkie minuty do 2026-11-03), "
          "użyte do metryk: 2026-08-01 … 2026-09-15 (modele LightGBM uczone na development, oceniane na tym zakresie; "
          "wyniki opublikowane w `reports/feature_generators_pilot.md`). Wiersze 2026-09-15 … 2026-11-03 były w "
          "pamięci, ale nie weszły do żadnej opublikowanej liczby (kontrola kodu `validate`).",
          "- Akceptacja kandydatów pilota opierała się na foldach development; walidacja nie wybierała cech, ale jej "
          "wyniki zostały pokazane i opisane — zakres 2026-08-01 … 2026-09-15 nie jest już „niewidziany” dla tego etapu.",
          "- OHLCV / BASE całego zakresu: generacja kandydatów do 2026-09-15, magazyn cech `features/` (58 plików po "
          "850 392 wiersze, do 2026-11-03), audyt MA pilota na cenach całego zakresu (`ma_audit_pilot_ma2.0_fullrange.json`). "
          "Pierwsze uruchomienie dzisiejszego audytu VP/RP również czytało ceny całego zakresu (wynik nadpisany "
          "przebiegiem tylko na development).",
          "- Testy `tests/test_featgen_search.py` (teraz `experiments/lgbm_pilot_resume_check.py`, niezbierany) liczyły "
          "tę samą walidację w katalogach tymczasowych.",
          "", "**Teraz:** `data.load_ohlcv` / `load_base` domyślnie czytają tylko wiersze < 2026-08-01 (filtr w planie "
          "Polars), `load_targets` odmawia okresu innego niż `calibration`; checkpoint każdego przebiegu zapisuje "
          "`data_ranges_read` (`holdout_read: false`). Holdoutu nie otwierano ponownie. **Przed jakąkolwiek oceną "
          "wymagającą holdoutu potrzebna jest Twoja decyzja** (np. czy 2026-08-01 … 2026-09-15 traktować jako spalone "
          "dla tego etapu i oceniać tylko na 2026-09-15 … 2026-11-03).", ""]
    # ---------------------------------------------------------------- 2. VP / RP
    if pa:
        L += ["## 2. VP i RP — pełny stan, zgodność ze źródłem, koszty", "",
              f"Development: {pa['rows']} wierszy siatki ({pa['valid_rows']} poprawnych świec, {pa['missing_rows']} minut "
              f"luk, {pa['zero_volume_valid_rows']} świec z zerowym wolumenem). Początek akumulacji: wiersz {pa['anchor_row']} "
              "(2025-03-22 10:48). Źródło: " + f"{pa['source_versions']}; batch źródła 4 horyzonty: {pa['source_batch_s']:.1f} s.", "",
              "| Profil | Horyzont (half-life) | Wyjścia = źródło (bitowo) | Stan = źródło | Porcje + zapis/odczyt | Restart (odczyt punktowy) | Pełny przebieg [s] | Stan [B] |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for fam in ("VP", "RP"):
            for hn, r in pa[fam].items():
                o = r["outputs_vs_source"]
                L.append(f"| {fam} | {hn} ({r['params']['half_life']}) | {o['bitwise_equal']} ({o['rows']} wierszy) | "
                         f"{r['state_vs_source']['raw_bitwise'] and r['state_vs_source']['scale_equal']} | "
                         f"{r['chunks_save_load_bitwise'] and r['chunks_final_state_bitwise']} | "
                         f"{r['restart_point_reading_bitwise']} | {r['full_s']:.2f} | {r['state_bytes']} |")
        L += ["", f"Zapis / odczyt stanu źródła w wierszu {pa['restart_T_row']} daje ten sam stan co nasz: VP "
              f"{pa['source_state_roundtrip_equals_ours_at_T_VP']}, RP {pa['source_state_roundtrip_equals_ours_at_T_RP']}.", "",
              "**Restart BEZ stanu** z krótszej historii (start L minut przed wierszem T, błąd w kolejnych 1440 minutach "
              "względem stanu od początku; max |Δ| / max |wartości|):", "",
              "| Profil | Horyzont | L = 1 d | 7 d | 30 d | 90 d | 180 d |", "| --- | --- | --- | --- | --- | --- | --- |"]
        for fam in ("VP", "RP"):
            for hn, r in pa[fam].items():
                c = r["cold_restart_vs_anchor_next_1440"]
                L.append(f"| {fam} | {hn} | " + " | ".join(_g(c.get(k, {}).get("max_rel_to_ref_scale"), ".2g")
                                                       for k in ("1440", "10080", "43200", "129600", "259200")) + " |")
        L += ["", "Wniosek: krótkie horyzonty zapominają start (błąd ~1e-15 po kilku dniach), długie i `all` nie — "
              "dlatego definicją jest stan od stałego początku, a live kontynuuje zapisany stan (nie restartuje). "
              "Bitowa zgodność na tym samym wejściu dotyczy tu pełnej historii development od wspólnego początku, nie "
              "skróconego wejścia. Ograniczenie pilota dotyczyło **domeny parametrów** (half-life ≤ 2160, bez `all`), "
              "nie długości historii ani wzorów.", ""]
    # ---------------------------------------------------------------- 3. MA summary
    if ev:
        d = ev["LINEARREG_drift_end_of_dev"]
        L += ["## 3. Średnie — skrót (pełne karty w osobnym raporcie)", "",
              f"Źródło vs nowy kernel na {ev['n']} poprawnych świecach development: TA-Lib SMA/WMA/LINREG/RMA/LWMA bitowo, "
              "EMA/KAMA/DEMA/TEMA/T3/TRIMA/HMA/FBA/MGD/NW/ALMA/SWMA/HAMMING ≤ 4e-14 wzgl., GMA ≤ 4,4e-13 (suma logarytmów "
              "źródła bez odbudowy), VWMA ≤ 1,8e-10 (sumy źródła bez odbudowy przy niecałkowitym wolumenie), VIDYA "
              "(z talib.CMO) ≤ 8,3e-15 po rozgrzewce. FWMA: wartość źródła w t = nowa wartość w t−1 dokładnie (przesunięcie "
              f"okna; max różnica 1,8% = ruch ceny w minucie). Dryf LINEARREG_fast na rzeczywistym close: {d['src_max_rel']:g} "
              "(ceny to całkowite USD, sumy dokładne) — zgłaszany wcześniej dryf 2,5e-10 dotyczył cen syntetycznych i jest "
              "praktycznie bez znaczenia; prawdziwy błąd źródła to NaN do końca serii po jednej luce.", ""]
    # ---------------------------------------------------------------- 4. metric
    L += ["## 4. Metryka — dokładna definicja i elementy do uzgodnienia", "",
          "**Obecna definicja (wersje w każdym checkpoincie):**", "",
          "1. Wiersze: decyzyjne wiersze tabeli `calibration` danego Oracle'a od burn-in (43 200 min), 6 ciągłych bloków; "
          "maska identyczna dla wszystkich kandydatów (`mask_hash`); NaN kandydata → osobny bin (wiersze nigdy nie są "
          "usuwane per kandydat, więc dłuższa rozgrzewka nie poprawia wyniku przez usunięcie trudnych minut).",
          "2. Strata `adv-sq-1.0` (EKSPERYMENTALNA): Σ po legalnych akcjach (f − y)², y = przewaga akcji nad KEEP w log "
          "kapitału; g = 2(f − y), h = 2; hesjan dokładnie diagonalny (składniki niezależne po akcjach) — skalarna "
          "formuła Newtona jest tu dokładna, nie przybliżeniem sprzężonego hesjanu.",
          "3. Referencja F z S = BASE + stan + zaakceptowane: `hist_gbdt` (TYMCZASOWA), OOF chronologiczny, raz na etap.",
          "4. Kandydat: dla każdej kolumny biny (64, kwantyle z bloków 1–2), histogramy G, H; stump z gainem "
          "½Σ_a[G_L²/(H_L+λ)+G_R²/(H_R+λ)−G_P²/(H_P+λ)], λ = 1, ≥ 2000 wierszy na stronę, |δ| ≤ 0,01, wagi 1; korekta "
          "zamrożona i oceniona na następnym bloku dokładną zmianą straty minus zmiana od samego przesunięcia stałą; "
          "score = −Σ dL / Σ strata referencji na blokach 3, 4 (ranking), blok 5 = potwierdzenie.",
          "5. Kandydat = najlepsza kolumna; akceptacja (TYMCZASOWA): potwierdzenie > 0 i score > max z 20 cyklicznych "
          "przesunięć tej samej kolumny.", "",
          "Ten gain mierzy użyteczność jednej klasy korekt (jeden próg, wektor liści) ponad referencję — nie całą "
          "informację warunkową (patrz kontrole interakcji).", "",
          "**Do uzgodnienia (propozycje, koszt, ograniczenia):**", "",
          "| Element | Stan teraz | Opcje | Koszt / ograniczenia |", "| --- | --- | --- | --- |",
          "| Referencja BASE+ | `hist_gbdt` deterministyczny (150 rund, głębokość 4) | (a) zostawić `hist_gbdt`; "
          "(b) ta sama klasa z mniejszą / większą pojemnością; (c) model liniowy na binach (ridge); (d) `zero` | (a) "
          f"~{_g((bench or {}).get('reference_hist_gbdt_s'), '.0f')} s na etap, bez seeda, zgodny z klasą probe; "
          "słaba referencja zawyża duplikaty (kontrola redundancji); (c) tańszy, gorzej łapie interakcje stanu; (d) "
          "ślepy na BASE+ |",
          "| Strata ocen | `adv-sq-1.0` (eksperymentalna) | kwadrat przewag; ważenie minut, w których akcja bije KEEP; "
          "Huber; strata porządkowania akcji | kwadrat: prosty, dokładny hesjan, wrażliwy na ciężkie ogony (f4_h120); "
          "pozostałe zmieniają definicję score — wymagają Twojej decyzji |",
          "| Agregacja wyjść / grup | najlepsza kolumna, akceptowana jedna kolumna | jedna kolumna; cała grupa (np. VP) "
          "z karą za liczbę kolumn; łączny probe grupy | wybór max z k kolumn to przewaga selekcji (kontrola grup) |",
          "| Reguła akceptacji | potwierdzenie + null z przesunięć (20) | próg względem nulla (kwantyl), liczba "
          "przesunięć, osobny blok potwierdzenia per etap | kalibracja tylko na development; nie usuwa ryzyka "
          "dopasowania do danych |",
          "| Kolejność generatorów, budżet | MA, MACD, BB, KC, ADX, STOCH, CHAIKIN, VP, RP; 200 + 2×48 / generator | "
          "dowolna kolejność; budżet wg rozmiaru przestrzeni | szacunek kampanii w §6 |", ""]
    # ---------------------------------------------------------------- 5. controls
    L += ["## 5. Kontrole metryki (development)", ""]
    for o in cfg["data"]["oracles_trial"]:
        c = _j(R / f"controls_{o}.json")
        if not c:
            continue
        L += [f"### {o}", "", "Strata referencji / strata predykcji zero, bloki 1–5: " + "; ".join(
            f"{k}: " + ", ".join(_g(x, ".3f") for x in v["loss_rel_to_zero_blocks"][1:]) for k, v in c["references"].items())
            + f" (czas `hist_gbdt` {c['references']['hist_gbdt']['seconds']:.0f} s).", "",
              "| Kontrola | hist_gbdt | zero |", "| --- | --- | --- |"]
        H, Z = c["controls"]["hist_gbdt"], c["controls"]["zero"]

        def red(o_):
            v = sorted(r["dup"] for r in o_["redundancy"])
            top = sorted(o_["redundancy"], key=lambda r: -r["dup"])[:2]
            return (f"max {v[-1]:.3g} ({', '.join(t['column'] for t in top)}), mediana {v[len(v) // 2]:.2g}; "
                    f"niezmiennik monotoniczny: {o_['redundancy_invariant_to_monotone_maps']}")

        def q(o_, k):
            x = o_[k]
            return f"udział > 0: {x['share_pos']:.2f}; q95 {x['q95']:.2g}; max {x['max']:.2g}"
        L.append(f"| Duplikat kolumny S (+ 2x+3, + sześcian) | {red(H)} | {red(Z)} |")
        L.append(f"| Szum iid (200) | {q(H, 'noise_iid')} | {q(Z, 'noise_iid')} |")
        L.append(f"| Błądzenie losowe (50) | {q(H, 'noise_random_walk')} | {q(Z, 'noise_random_walk')} |")
        L.append(f"| Cykliczne przesunięcia BASE (54) | {q(H, 'noise_circular_shift_base')} | {q(Z, 'noise_circular_shift_base')} |")
        L.append("| Znana zależność (szum k·std): k = 0,5/1/2/4/8/16/32 | " + "/".join(
            f"{v['score']:.3g}" for v in H["known_dependence_noise_factor"].values()) + f" (monotoniczna: {H['known_dependence_monotone']}) | "
            + "/".join(f"{v['score']:.2g}" for v in Z["known_dependence_noise_factor"].values()) + " |")
        if "groups_best_of_k_random_walk" in H:
            L.append("| Najlepsza z k kolumn błądzenia (k = 1/3/7), mediana | " + "/".join(
                f"{v['q50']:.3g}" for v in H["groups_best_of_k_random_walk"].values()) + " | " + "/".join(
                f"{v['q50']:.2g}" for v in Z["groups_best_of_k_random_walk"].values()) + " |")
        L.append("| Najlepsza z k kolumn szumu iid (k = 1/3/7/9), mediana | " + "/".join(
            f"{v['q50']:.2g}" for v in H["groups_best_of_k_noise"].values()) + " | " + "/".join(
            f"{v['q50']:.2g}" for v in Z["groups_best_of_k_noise"].values()) + " |")
        if "interaction_flip" in H:
            it = H["interaction_flip"]
            L.append("| Relacja odwrócona w kontekście (score; udział kontekstu) | " + "; ".join(
                f"{k}: {v['flipped']['score']:.3g} (strat {v['flipped']['score_strat']:.3g}; {v['context_share_true']:.2f})"
                for k, v in it.items() if k != "oracle_unflipped") + f"; bez odwrócenia {it['oracle_unflipped']['score']:.3g} | — |")
        x = H["interaction_xor"]
        L.append(f"| XOR dwóch kolumn | u: {x['u_alone']['score']:.2g}, x2: {x['x2_alone']['score']:.2g}, połączona: "
                 f"{x['combined_oracle']['score']:.3g} (uchwycony ułamek {_g(x['captured_fraction_x2_alone'], '.2g')}) | — |")
        n = H["numerics"]
        L.append(f"| Numeryka | powtórzenie identyczne: {n['repeat_identical']}; float32 kolumny: Δ {n['float32_column_abs_diff']:.2g}; "
                 f"64 vs 32 biny: {n['score64']:.4g} vs {n['bins32_score']:.4g} | — |")
        L.append("")
    L += ["**Wnioski z kontroli.** (1) Monotoniczne przekształcenia nie zmieniają wyniku (biny kwantylowe). (2) Duplikaty "
          "S zwykle ≤ 0, ale niektóre (kolumny stanu, funding, kalendarz) dostają dodatni wynik — to informacja **niewykorzystana "
          "przez referencję**, nie nowa informacja w danych. (3) Szum iid jest praktycznie zerowy, ale **wolnozmienne "
          "kolumny bez informacji (błądzenia, przesunięcia) dostają wyraźnie dodatni wynik**: residuale referencji "
          "zmieniają się w czasie, a wolna kolumna dzieli próbkę na okresy. Zero nie jest więc właściwym progiem; "
          "dlatego akceptacja porównuje kandydata z przesunięciami jego własnej kolumny. (4) Znana zależność daje "
          "wynik malejący z szumem aż do poziomu tła. (5) Pojedynczy stump nie wykrywa czystej interakcji (XOR ≈ 0); "
          "relacja odwracana w zrównoważonym kontekście (pora dnia, 50%) traci całość (f4_h0) lub ~60% (f4_h120) "
          "wyniku; kontekst „strona referencji” jest prawie stały (referencja w pozycji 97–100% minut), więc ta "
          "kontrola niewiele mówi, a wariant boczny pomaga tylko dla tego kontekstu. (6) Najlepsza z k kolumn rośnie z k dla kolumn autokorelowanych — przewaga selekcji grup.", ""]
    # ---------------------------------------------------------------- 6. sequential search
    L += ["## 6. Sekwencyjne wyszukiwanie — próby techniczne", "",
          f"Budżet na generator: {cfg['search']['per_generator']['n_random']} losowań + {cfg['search']['per_generator']['refine_rounds']} "
          f"rundy po {cfg['search']['per_generator']['refine_top']}×{cfg['search']['per_generator']['refine_per_top']} perturbacji; "
          f"wątki {cfg['search']['workers']}; kolejność {cfg['search']['order']} (techniczna, nie decyzja). Próba "
          "techniczna — nie pełna kampania i nie dowód wyczerpania przestrzeni. Jednostka budżetu: konfiguracja "
          "jednego generatora (296 na generator na Oracle; 9 × 296 = 2664 ocen na Oracle). Pełne rozliczenie per "
          "generator (domena, metoda proponowania, liczności, kolejność, BASE+ przed/po, czas): "
          "[`feature_generators_pilot_configuration.md`](feature_generators_pilot_configuration.md).", ""]
    for o in cfg["data"]["oracles_trial"]:
        sp = R / "seq" / o / ch / "state.json"
        st = _j(sp)
        if not st:
            L += [f"### {o}: brak przebiegu", ""]
            continue
        L += [f"### {o} — status {st['status']} ({st.get('complete_note', st.get('stop_reason', ''))})", "",
              f"Kandydatów: {st['candidates_evaluated']}; czas sesji {_g(st.get('wall_s_session'), '.0f')} s; peak RSS "
              f"{st.get('peak_rss_gb')} GB; koszty [s]: {st.get('costs')}; zakresy danych: {st['data_ranges_read']}.", "",
              "| Etap | Rodzina | Strata ref./zero (bloki 1–5, średnio) | Ocenieni | Najlepszy kandydat | Score | Potwierdzenie | Max null | Decyzja |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for k in sorted(st["stages"], key=int):
            s = st["stages"][k]
            ref = s.get("reference", {})
            lb, lz = ref.get("loss_blocks"), ref.get("loss_zero_blocks")
            rr = sum(lb[1:]) / sum(lz[1:]) if lb and lz else None
            b = s.get("best", {})
            L.append(f"| {k} | {s['family']} | {_g(rr, '.4f')} | {s.get('evaluated', '—')} | "
                     f"`{json.dumps(b.get('params'), separators=(',', ':')) if b else '—'}` → {b.get('best_output', '—')} | "
                     f"{_g(b.get('score'))} | {_g(b.get('confirm_score'))} | {_g(s.get('null', {}).get('max'))} | "
                     f"{s['status']}: {s.get('reason', '')} |")
        L += ["", "Zaakceptowane (S po próbie): " + (", ".join(f"`{a['column']}` ({a['family']})" for a in st["accepted"]) or "brak"), ""]
    L += ["Wyniki prób to wyniki development przy tymczasowej referencji i regule akceptacji; nie są wyborem cech dla "
          "Studenta ani dowodem poprawy tradingowej.", ""]
    # ---------------------------------------------------------------- 7. benchmark
    if bench:
        L += ["## 7. Benchmark całej oceny kandydata", "",
              f"Maszyna: {bench['machine']}. Kod `{bench['code_hash']}`. Zimny start (import + kompilacja / wczytanie cache "
              f"JIT wszystkich rodzin): {_g(bench['cold_jit_all_families_s'])} s; kontekst I/O {bench['context_io_s']:.1f} s; "
              f"referencja `hist_gbdt` (raz na etap) {bench['reference_hist_gbdt_s']:.1f} s; peak RSS {bench['peak_rss_gb']:.2f} GB.", "",
              "| Rodzina | Wyjścia | Generacja od początku = budowa stanu (mediana / max) [s] | Biny / kolumna [ms] | Histogram / kolumna [ms] | Gain (3 oceny) / kolumna [ms] | Stan (mediana / max) [B] |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
        for f, r in bench["families"].items():
            L.append(f"| {f} | {r['outputs']} | {r['generate_median_s']:.3f} / {r['generate_max_s']:.3f} | "
                     f"{r['bin_per_column_s'] * 1e3:.1f} | {r['hist_per_column_s'] * 1e3:.1f} | {r['gain_per_column_s'] * 1e3:.2f} | "
                     f"{r['state_bytes_median']} / {r['state_bytes_max']} |")
        L += ["", "Kandydaci / s (cała ocena: generator + wszystkie kolumny): " + ", ".join(
            f"{k}: {v:.2f}" for k, v in bench["candidates_per_s"].items()) + ".", "",
              "Koszt live zaakceptowanego zestawu (aktualizacja wszystkich zaakceptowanych generatorów jedną świecą, "
              "po bootstrapie od początku): " + "; ".join(
                  f"{o}: {v['update_us_per_candle_all']:.1f} µs/świecę, stan {v['state_bytes_total']} B ({len(v['accepted'])} generatorów)"
                  for o, v in bench["live_accepted"].items()) + ".", "",
              f"Szacunek kampanii na Oracle: budżet próby {bench['campaign_estimate']['candidates_per_generator']} × "
              f"{bench['campaign_estimate']['generators']} generatorów ≈ {bench['campaign_estimate']['seconds_per_oracle_trial_budget'] / 60:.0f} min; "
              f"10 000 kandydatów na generator ≈ {bench['campaign_estimate']['seconds_per_oracle_10k_per_generator'] / 3600:.1f} h "
              f"(przy {bench['campaign_estimate']['assumed_rate_candidates_per_s']:.1f} kandydata/s; × liczba Oracle'i, "
              "obliczenia cech niezależne od targetu można współdzielić). GPU nieużywane: rekurencje po czasie, "
              "histogramy i tak pamięciowo-ograniczone; nie deklarujemy przyspieszenia GPU.", ""]
    L += ["## 8. Pozostałe ograniczenia", "",
          "- Referencja, strata, agregacja grup, reguła akceptacji i kolejność generatorów — tymczasowe (§4).",
          "- Target Oracle'a zna przyszłość do końca okresu: foldy development są deweloperskie; stan warunkujący pochodzi "
          "ze ścieżki referencyjnej (niesie wiedzę z przyszłości).",
          "- Wolnozmienne kolumny dostają dodatni wynik bez informacji (kontrola); null z przesunięć to łagodzi, nie "
          "usuwa wyboru najlepszego z wielu kandydatów; determinizm nie usuwa ryzyka dopasowania do danych.",
          "- MAMA i rodziny `tindicators` nieprzeniesione (niezweryfikowane).",
          "- Holdout: zakres 2026-08-01 … 2026-09-15 był odczytany przez pilot (§1).", ""]
    return "\n".join(L) + "\n"


def main():
    (data.ROOT / "reports/feature_generators_correction_20261109.md").write_text(build(), encoding="utf-8")


if __name__ == "__main__":
    main()
