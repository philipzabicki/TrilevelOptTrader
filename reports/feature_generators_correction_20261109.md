# Korekta generatorów i selektora — 2026-11-09

Instrukcja: `TRILEVELOPTTRADER_INSTRUKCJA_ZBIORCZA_KOREKTA_GENERATOROW_20261109.md`. Kod korekty: commit `bd77a93` (raport wygenerowany na `bd77a93`); config `2.0` (hash `204ce9ed5147ea50`), kod featgen `f212783d15a06ac1`. Kontrakt: [docs/feature_generators_contract.md](../docs/feature_generators_contract.md). Średnie każda osobno: [feature_generators_ma_changes.md](feature_generators_ma_changes.md).

## 0. Najpierw prosto

**Co zmieniono.** (1) Średnie rozliczone funkcja po funkcji; VIDYA wraca do CMO z TA-Lib zapisanego w źródle (ma-2.1) i nie jest już wyłączana; żaden generator nie jest odrzucany za długą pamięć. (2) VP i RP mają pełną semantykę stanu: akumulacja od stałego początku danych, długie okresy półtrwania i `all`, zapis / odczyt stanu; wynik bitowo równy źródłu dla wszystkich horyzontów. (3) LightGBM nie jest już arbitrem: jego kod zostaje jako eksperyment historyczny, domyślny przepływ go nie używa. (4) Wyszukiwanie jest sekwencyjne: jeden generator naraz przy zamrożonym BASE+, potem akceptacja albo pominięcie i odświeżenie referencji. (5) Ten etap czyta tylko dane development (przed 2026-08-01); holdout jest zablokowany w kodzie.

**Dlaczego.** Poprzednia instrukcja bez uzgodnienia wprowadziła LightGBM i ocenę decyzji; limit 2160 minut dla VP/RP i odrzucanie za rozgrzewkę zmieniały definicję wskaźników; walidacja pilota leżała w zarejestrowanym holdoucie.

**Co nierozstrzygnięte (Twoja decyzja, §4):** sposób budowy referencji BASE+ (teraz tymczasowo deterministyczny histogramowy boosting), ostateczna strata ocen (teraz eksperymentalna kwadratowa strata przewag), agregacja grup wyjść i reguła akceptacji (teraz tymczasowa: blok potwierdzenia + null z przesunięć), kolejność generatorów i budżety. Pełnej kampanii na tej nieuzgodnionej metryce nie uruchomiono.

## 1. Zakresy danych i holdout

Rejestr: `configs/oracle_population.json` fold `T`, rola `final_test`, **2026-08-01 … 2026-11-03** (rejestr odnotowuje, że okres był już wcześniej pokazywany opisowo i użyty jako test populacji V1). Targety `calibration` mają etykiety do 2026-08-01 (osobna optymalizacja na krótszym okresie).

**Co przeczytał pilot 2026-11-08 (z jego checkpointów i kodu):**

| Przebieg pilota | Wiersze walidacji (siatka) | Wiersze decyzji użyte | Zakres | Status |
| --- | --- | --- | --- | --- |
| `search/f4_h0/52ded72b1d55b0c1` | [715032, 779832] | 63697 | 2026-08-01T00:00:00Z … 2026-09-15T00:00:00Z | COMPLETE |
| `search/f4_h120/52ded72b1d55b0c1` | [715032, 779832] | 63697 | 2026-08-01T00:00:00Z … 2026-09-15T00:00:00Z | COMPLETE |
| `search_superseded_pilot0_mixed_code_hash/f4_h0/ad2ba01c41ff6950` | [715032, 779832] | 63697 | 2026-08-01T00:00:00Z … 2026-09-15T00:00:00Z | COMPLETE |
| `search_superseded_pilot0_mixed_code_hash/f4_h120/ad2ba01c41ff6950` | [715032, 779832] | 63697 | 2026-08-01T00:00:00Z … 2026-09-15T00:00:00Z | COMPLETE |

- Tabela targetów okresu `full` (f4_h0, f4_h120) wczytana **w całości** (wszystkie minuty do 2026-11-03), użyte do metryk: 2026-08-01 … 2026-09-15 (modele LightGBM uczone na development, oceniane na tym zakresie; wyniki opublikowane w `reports/feature_generators_pilot.md`). Wiersze 2026-09-15 … 2026-11-03 były w pamięci, ale nie weszły do żadnej opublikowanej liczby (kontrola kodu `validate`).
- Akceptacja kandydatów pilota opierała się na foldach development; walidacja nie wybierała cech, ale jej wyniki zostały pokazane i opisane — zakres 2026-08-01 … 2026-09-15 nie jest już „niewidziany” dla tego etapu.
- OHLCV / BASE całego zakresu: generacja kandydatów do 2026-09-15, magazyn cech `features/` (58 plików po 850 392 wiersze, do 2026-11-03), audyt MA pilota na cenach całego zakresu (`ma_audit_pilot_ma2.0_fullrange.json`). Pierwsze uruchomienie dzisiejszego audytu VP/RP również czytało ceny całego zakresu (wynik nadpisany przebiegiem tylko na development).
- Testy `tests/test_featgen_search.py` (teraz `experiments/lgbm_pilot_resume_check.py`, niezbierany) liczyły tę samą walidację w katalogach tymczasowych.

**Teraz:** `data.load_ohlcv` / `load_base` domyślnie czytają tylko wiersze < 2026-08-01 (filtr w planie Polars), `load_targets` odmawia okresu innego niż `calibration`; checkpoint każdego przebiegu zapisuje `data_ranges_read` (`holdout_read: false`). Holdoutu nie otwierano ponownie. **Przed jakąkolwiek oceną wymagającą holdoutu potrzebna jest Twoja decyzja** (np. czy 2026-08-01 … 2026-09-15 traktować jako spalone dla tego etapu i oceniać tylko na 2026-09-15 … 2026-11-03).

## 2. VP i RP — pełny stan, zgodność ze źródłem, koszty

Development: 715032 wierszy siatki (714699 poprawnych świec, 333 minut luk, 0 świec z zerowym wolumenem). Początek akumulacji: wiersz 0 (2025-03-22 10:48). Źródło: {'vp': 'vp_fixed_range_v3', 'rp': 'rp_fixed_grid_v1'}; batch źródła 4 horyzonty: 9.1 s.

| Profil | Horyzont (half-life) | Wyjścia = źródło (bitowo) | Stan = źródło | Porcje + zapis/odczyt | Restart (odczyt punktowy) | Pełny przebieg [s] | Stan [B] |
| --- | --- | --- | --- | --- | --- | --- | --- |
| VP | short (1440) | True (714699 wierszy) | True | True | True | 1.72 | 320008 |
| VP | medium (10080) | True (714699 wierszy) | True | True | True | 0.42 | 320008 |
| VP | long (43200) | True (714699 wierszy) | True | True | True | 0.44 | 320008 |
| VP | all (None) | True (714699 wierszy) | True | True | True | 0.43 | 320008 |
| RP | short (60) | True (714699 wierszy) | True | True | True | 2.86 | 1280024 |
| RP | medium (3600) | True (714699 wierszy) | True | True | True | 1.04 | 1280024 |
| RP | long (20000) | True (714699 wierszy) | True | True | True | 1.02 | 1280024 |
| RP | all (None) | True (714699 wierszy) | True | True | True | 1.05 | 1280024 |

Zapis / odczyt stanu źródła w wierszu 500522 daje ten sam stan co nasz: VP True, RP True.

**Restart BEZ stanu** z krótszej historii (start L minut przed wierszem T, błąd w kolejnych 1440 minutach względem stanu od początku; max |Δ| / max |wartości|):

| Profil | Horyzont | L = 1 d | 7 d | 30 d | 90 d | 180 d |
| --- | --- | --- | --- | --- | --- | --- |
| VP | short | 1.2e-06 | 1.2e-06 | 1.8e-15 | 1.6e-15 | 2.1e-15 |
| VP | medium | 0.12 | 0.12 | 2.5e-15 | 2e-15 | 2e-15 |
| VP | long | 0.26 | 0.26 | 3.1e-15 | 3.1e-15 | 2.4e-15 |
| VP | all | 0.36 | 0.36 | 0 | 0 | 0 |
| RP | short | 4.6e-16 | 3.5e-16 | 4.6e-16 | 4.6e-16 | 3.5e-16 |
| RP | medium | 0.015 | 0.015 | 9.3e-16 | 6.5e-16 | 1e-15 |
| RP | long | 0.54 | 0.54 | 3.1e-15 | 1.2e-15 | 3.1e-15 |
| RP | all | 0.64 | 0.64 | 0 | 0 | 0 |

Wniosek: krótkie horyzonty zapominają start (błąd ~1e-15 po kilku dniach), długie i `all` nie — dlatego definicją jest stan od stałego początku, a live kontynuuje zapisany stan (nie restartuje). Bitowa zgodność na tym samym wejściu dotyczy tu pełnej historii development od wspólnego początku, nie skróconego wejścia. Ograniczenie pilota dotyczyło **domeny parametrów** (half-life ≤ 2160, bez `all`), nie długości historii ani wzorów.

## 3. Średnie — skrót (pełne karty w osobnym raporcie)

Źródło vs nowy kernel na 714699 poprawnych świecach development: TA-Lib SMA/WMA/LINREG/RMA/LWMA bitowo, EMA/KAMA/DEMA/TEMA/T3/TRIMA/HMA/FBA/MGD/NW/ALMA/SWMA/HAMMING ≤ 4e-14 wzgl., GMA ≤ 4,4e-13 (suma logarytmów źródła bez odbudowy), VWMA ≤ 1,8e-10 (sumy źródła bez odbudowy przy niecałkowitym wolumenie), VIDYA (z talib.CMO) ≤ 8,3e-15 po rozgrzewce. FWMA: wartość źródła w t = nowa wartość w t−1 dokładnie (przesunięcie okna; max różnica 1,8% = ruch ceny w minucie). Dryf LINEARREG_fast na rzeczywistym close: 0 (ceny to całkowite USD, sumy dokładne) — zgłaszany wcześniej dryf 2,5e-10 dotyczył cen syntetycznych i jest praktycznie bez znaczenia; prawdziwy błąd źródła to NaN do końca serii po jednej luce.

## 4. Metryka — dokładna definicja i elementy do uzgodnienia

**Obecna definicja (wersje w każdym checkpoincie):**

1. Wiersze: decyzyjne wiersze tabeli `calibration` danego Oracle'a od burn-in (43 200 min), 6 ciągłych bloków; maska identyczna dla wszystkich kandydatów (`mask_hash`); NaN kandydata → osobny bin (wiersze nigdy nie są usuwane per kandydat, więc dłuższa rozgrzewka nie poprawia wyniku przez usunięcie trudnych minut).
2. Strata `adv-sq-1.0` (EKSPERYMENTALNA): Σ po legalnych akcjach (f − y)², y = przewaga akcji nad KEEP w log kapitału; g = 2(f − y), h = 2; hesjan dokładnie diagonalny (składniki niezależne po akcjach) — skalarna formuła Newtona jest tu dokładna, nie przybliżeniem sprzężonego hesjanu.
3. Referencja F z S = BASE + stan + zaakceptowane: `hist_gbdt` (TYMCZASOWA), OOF chronologiczny, raz na etap.
4. Kandydat: dla każdej kolumny biny (64, kwantyle z bloków 1–2), histogramy G, H; stump z gainem ½Σ_a[G_L²/(H_L+λ)+G_R²/(H_R+λ)−G_P²/(H_P+λ)], λ = 1, ≥ 2000 wierszy na stronę, |δ| ≤ 0,01, wagi 1; korekta zamrożona i oceniona na następnym bloku dokładną zmianą straty minus zmiana od samego przesunięcia stałą; score = −Σ dL / Σ strata referencji na blokach 3, 4 (ranking), blok 5 = potwierdzenie.
5. Kandydat = najlepsza kolumna; akceptacja (TYMCZASOWA): potwierdzenie > 0 i score > max z 20 cyklicznych przesunięć tej samej kolumny.

Ten gain mierzy użyteczność jednej klasy korekt (jeden próg, wektor liści) ponad referencję — nie całą informację warunkową (patrz kontrole interakcji).

**Do uzgodnienia (propozycje, koszt, ograniczenia):**

| Element | Stan teraz | Opcje | Koszt / ograniczenia |
| --- | --- | --- | --- |
| Referencja BASE+ | `hist_gbdt` deterministyczny (150 rund, głębokość 4) | (a) zostawić `hist_gbdt`; (b) ta sama klasa z mniejszą / większą pojemnością; (c) model liniowy na binach (ridge); (d) `zero` | (a) ~73 s na etap, bez seeda, zgodny z klasą probe; słaba referencja zawyża duplikaty (kontrola redundancji); (c) tańszy, gorzej łapie interakcje stanu; (d) ślepy na BASE+ |
| Strata ocen | `adv-sq-1.0` (eksperymentalna) | kwadrat przewag; ważenie minut, w których akcja bije KEEP; Huber; strata porządkowania akcji | kwadrat: prosty, dokładny hesjan, wrażliwy na ciężkie ogony (f4_h120); pozostałe zmieniają definicję score — wymagają Twojej decyzji |
| Agregacja wyjść / grup | najlepsza kolumna, akceptowana jedna kolumna | jedna kolumna; cała grupa (np. VP) z karą za liczbę kolumn; łączny probe grupy | wybór max z k kolumn to przewaga selekcji (kontrola grup) |
| Reguła akceptacji | potwierdzenie + null z przesunięć (20) | próg względem nulla (kwantyl), liczba przesunięć, osobny blok potwierdzenia per etap | kalibracja tylko na development; nie usuwa ryzyka dopasowania do danych |
| Kolejność generatorów, budżet | MA, MACD, BB, KC, ADX, STOCH, CHAIKIN, VP, RP; 200 + 2×48 / generator | dowolna kolejność; budżet wg rozmiaru przestrzeni | szacunek kampanii w §6 |

## 5. Kontrole metryki (development)

### f4_h0

Strata referencji / strata predykcji zero, bloki 1–5: hist_gbdt: 0.133, 0.114, 0.107, 0.118, 0.126; zero: 1.000, 1.000, 1.000, 1.000, 1.000 (czas `hist_gbdt` 71 s).

| Kontrola | hist_gbdt | zero |
| --- | --- | --- |
| Duplikat kolumny S (+ 2x+3, + sześcian) | max 0.00242 (state_side, log_return_1m), mediana -6e-05; niezmiennik monotoniczny: True | max 0.000293 (state_side, log_trade_count_1m), mediana 4.2e-06; niezmiennik monotoniczny: True |
| Szum iid (200) | udział > 0: 0.14; q95 5e-06; max 3e-05 | udział > 0: 0.00; q95 0; max -0 |
| Błądzenie losowe (50) | udział > 0: 0.60; q95 0.009; max 0.01 | udział > 0: 0.70; q95 4.1e-05; max 7.7e-05 |
| Cykliczne przesunięcia BASE (54) | udział > 0: 0.13; q95 0.0023; max 0.0044 | udział > 0: 0.20; q95 2.1e-05; max 4.8e-05 |
| Znana zależność (szum k·std): k = 0,5/1/2/4/8/16/32 | 0.197/0.096/0.0303/0.00777/0.00466/0.00286/0.00347 (monotoniczna: False) | 0.0052/0.0023/0.00074/0.00028/0.00012/0.00011/0.00013 |
| Najlepsza z k kolumn błądzenia (k = 1/3/7), mediana | 0.00109/0.00512/0.00835 | 2e-05/3.4e-05/3.8e-05 |
| Najlepsza z k kolumn szumu iid (k = 1/3/7/9), mediana | -2.2e-05/-4.7e-06/2.4e-06/4.2e-06 | -0/-0/-0/-0 |
| Relacja odwrócona w kontekście (score; udział kontekstu) | side_flat_vs_position: 0.031 (strat 0.0346; 1.00); base_time_of_day_sin: -9.78e-05 (strat -0.000111; 0.50); bez odwrócenia 0.0319 | — |
| XOR dwóch kolumn | u: -5.4e-06, x2: -1e-05, połączona: 0.233 (uchwycony ułamek -4.4e-05) | — |
| Numeryka | powtórzenie identyczne: True; float32 kolumny: Δ 0; 64 vs 32 biny: 0.008062 vs 0.008062 | — |

### f4_h120

Strata referencji / strata predykcji zero, bloki 1–5: hist_gbdt: 0.396, 0.455, 0.364, 0.356, 0.301; zero: 1.000, 1.000, 1.000, 1.000, 1.000 (czas `hist_gbdt` 74 s).

| Kontrola | hist_gbdt | zero |
| --- | --- | --- |
| Duplikat kolumny S (+ 2x+3, + sześcian) | max 0.0145 (last_known_funding_rate, day_of_week), mediana -0.00044; niezmiennik monotoniczny: True | max 0.000288 (candle_range_relative, time_of_day_sin), mediana 1.6e-05; niezmiennik monotoniczny: True |
| Szum iid (200) | udział > 0: 0.16; q95 1.7e-05; max 4.5e-05 | udział > 0: 0.00; q95 0; max -0 |
| Błądzenie losowe (50) | udział > 0: 0.62; q95 0.04; max 0.043 | udział > 0: 0.46; q95 0.00023; max 0.00026 |
| Cykliczne przesunięcia BASE (54) | udział > 0: 0.28; q95 0.009; max 0.037 | udział > 0: 0.44; q95 0.00019; max 0.00024 |
| Znana zależność (szum k·std): k = 0,5/1/2/4/8/16/32 | 0.236/0.159/0.0746/0.0222/0.00437/0.00062/-0.000261 (monotoniczna: True) | 0.0036/0.0014/0.00061/5e-05/5.2e-06/-7.5e-06/6.3e-06 |
| Najlepsza z k kolumn błądzenia (k = 1/3/7), mediana | 0.00708/0.0325/0.0396 | -3.3e-05/0.00017/0.00023 |
| Najlepsza z k kolumn szumu iid (k = 1/3/7/9), mediana | -2.8e-05/-7.2e-06/9.9e-06/1.4e-05 | -0/-0/-0/-0 |
| Relacja odwrócona w kontekście (score; udział kontekstu) | side_flat_vs_position: 0.0517 (strat 0.0715; 0.97); base_time_of_day_sin: 0.0304 (strat 0.0269; 0.50); bez odwrócenia 0.0732 | — |
| XOR dwóch kolumn | u: 7e-06, x2: -5.6e-05, połączona: 0.252 (uchwycony ułamek -0.00022) | — |
| Numeryka | powtórzenie identyczne: True; float32 kolumny: Δ 0; 64 vs 32 biny: 0.02282 vs 0.02331 | — |

**Wnioski z kontroli.** (1) Monotoniczne przekształcenia nie zmieniają wyniku (biny kwantylowe). (2) Duplikaty S zwykle ≤ 0, ale niektóre (kolumny stanu, funding, kalendarz) dostają dodatni wynik — to informacja **niewykorzystana przez referencję**, nie nowa informacja w danych. (3) Szum iid jest praktycznie zerowy, ale **wolnozmienne kolumny bez informacji (błądzenia, przesunięcia) dostają wyraźnie dodatni wynik**: residuale referencji zmieniają się w czasie, a wolna kolumna dzieli próbkę na okresy. Zero nie jest więc właściwym progiem; dlatego akceptacja porównuje kandydata z przesunięciami jego własnej kolumny. (4) Znana zależność daje wynik malejący z szumem aż do poziomu tła. (5) Pojedynczy stump nie wykrywa czystej interakcji (XOR ≈ 0); relacja odwracana w zrównoważonym kontekście (pora dnia, 50%) traci całość (f4_h0) lub ~60% (f4_h120) wyniku; kontekst „strona referencji” jest prawie stały (referencja w pozycji 97–100% minut), więc ta kontrola niewiele mówi, a wariant boczny pomaga tylko dla tego kontekstu. (6) Najlepsza z k kolumn rośnie z k dla kolumn autokorelowanych — przewaga selekcji grup.

## 6. Sekwencyjne wyszukiwanie — próby techniczne

Budżet na generator: 200 losowań + 2 rundy po 8×6 perturbacji; wątki 8; kolejność ['MA', 'MACD', 'BB', 'KC', 'ADX', 'STOCH', 'CHAIKIN', 'VP', 'RP'] (techniczna, nie decyzja). Próba techniczna — nie pełna kampania i nie dowód wyczerpania przestrzeni. Jednostka budżetu: konfiguracja jednego generatora (296 na generator na Oracle; 9 × 296 = 2664 ocen na Oracle). Pełne rozliczenie per generator (domena, metoda proponowania, liczności, kolejność, BASE+ przed/po, czas): [`feature_generators_pilot_configuration.md`](feature_generators_pilot_configuration.md).

### f4_h0 — status COMPLETE (technical run complete: every planned stage decided; NOT a statement on the correctness of the metric or the readiness of a full campaign)

Kandydatów: 2664; czas sesji 1470 s; peak RSS 1.782 GB; koszty [s]: {'io_context': 0.45, 'reference': 774.544, 'generate': 2508.862, 'probe': 666.118, 'null': 14.516}; zakresy danych: {'ohlcv_base_rows': [0, 715032], 'targets': 'calibration', 'holdout_read': False}.

| Etap | Rodzina | Strata ref./zero (bloki 1–5, średnio) | Ocenieni | Najlepszy kandydat | Score | Potwierdzenie | Max null | Decyzja |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | MA | 0.1195 | 296 | `{"ma_type":"KAMA","ma_period":367,"source":"low"}` → log_close_over_ma | 0.0636 | 0.0689 | 0.000131 | ACCEPTED: confirmation block improves and score > every circular-shift null |
| 1 | MACD | 0.1089 | 296 | `{"fast_source":"low","slow_source":"high","fast_period":557,"slow_period":134,"signal_period":529,"fast_ma_type":"KAMA","slow_ma_type":"ALMA","signal_ma_type":"SMA"}` → line | 0.00962 | 0.00493 | 0.000834 | ACCEPTED: confirmation block improves and score > every circular-shift null |
| 2 | BB | 0.1088 | 296 | `{"ma_type":"LINREG","ma_period":559,"ma_source":"low","std_ma_type":"NW_COS","std_ma_period":16,"std_source":"ohlc4"}` → z | 0.00429 | 0.000979 | 0.000438 | ACCEPTED: confirmation block improves and score > every circular-shift null |
| 3 | KC | 0.1065 | 296 | `{"ma_type":"NW_GAUSS","ma_period":1801,"atr_ma_type":"SWMA_INV","atr_period":55,"source":"high"}` → z | 0.00215 | -0.000788 | 0.000656 | SKIPPED: confirmation block does not improve (confirm_score -0.0007881835195191452) |
| 4 | ADX | 0.1065 | 296 | `{"atr_period":8,"posDM_period":17,"negDM_period":28,"adx_period":447,"ma_type_atr":"NW_EPAN","ma_type_posDM":"FBA","ma_type_negDM":"NW_EPAN","ma_type_adx":"VIDYA"}` → adx | 0.0198 | -0.0016 | 0.0233 | SKIPPED: confirmation block does not improve (confirm_score -0.0016015238668325904); score 0.0198 <= null max 0.0233 |
| 5 | STOCH | 0.1065 | 296 | `{"fastK_period":6,"slowK_period":728,"slowD_period":320,"slowK_ma_type":"ALMA","slowD_ma_type":"T3"}` → kd | 0.00439 | -0.00295 | 0.000792 | SKIPPED: confirmation block does not improve (confirm_score -0.0029521584621312186) |
| 6 | CHAIKIN | 0.1065 | 296 | `{"fast_period":117,"slow_period":1663,"fast_ma_type":"EMA","slow_ma_type":"VIDYA"}` → osc_rel | 0.0165 | -0.00192 | 0.0278 | SKIPPED: confirmation block does not improve (confirm_score -0.0019182523626618065); score 0.0165 <= null max 0.0278 |
| 7 | VP | 0.1065 | 296 | `{"step":400,"half_life":null,"local_window":2,"neighbor_bins":2,"sigma_divisor":2.0,"min_sigma":9.5552}` → share_local | 0.00501 | 0.000219 | 0.00598 | SKIPPED: score 0.00501 <= null max 0.00598 |
| 8 | RP | 0.1065 | 296 | `{"bin_size":193,"half_life":null,"local_window":128,"neighbor_bins":1.3953}` → resistance_center_dist | 0.0246 | -0.00369 | 0.0298 | SKIPPED: confirmation block does not improve (confirm_score -0.0036857075027873203); score 0.0246 <= null max 0.0298 |

Zaakceptowane (S po próbie): `ma_6f9f4806487d6a5a_log_close_over_ma` (MA), `macd_8bdce5aa88e50998_line` (MACD), `bb_7807be617f7dca89_z` (BB)

### f4_h120 — status COMPLETE (technical run complete: every planned stage decided; NOT a statement on the correctness of the metric or the readiness of a full campaign)

Kandydatów: 2664; czas sesji 1441 s; peak RSS 1.762 GB; koszty [s]: {'io_context': 0.823, 'reference': 743.696, 'generate': 2432.945, 'probe': 652.807, 'null': 15.966}; zakresy danych: {'ohlcv_base_rows': [0, 715032], 'targets': 'calibration', 'holdout_read': False}.

| Etap | Rodzina | Strata ref./zero (bloki 1–5, średnio) | Ocenieni | Najlepszy kandydat | Score | Potwierdzenie | Max null | Decyzja |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | MA | 0.3777 | 296 | `{"ma_type":"DEMA","ma_period":97,"source":"high"}` → log_close_over_ma | 0.0193 | 0.00248 | 0.00228 | ACCEPTED: confirmation block improves and score > every circular-shift null |
| 1 | MACD | 0.3615 | 296 | `{"fast_source":"hl2","slow_source":"hlcc4","fast_period":10,"slow_period":332,"signal_period":1213,"fast_ma_type":"MGD","slow_ma_type":"VIDYA","signal_ma_type":"DEMA"}` → line | 0.0217 | 0.00466 | 0.0124 | ACCEPTED: confirmation block improves and score > every circular-shift null |
| 2 | BB | 0.3564 | 296 | `{"ma_type":"SWMA_INV","ma_period":559,"ma_source":"ohlc4","std_ma_type":"VIDYA","std_ma_period":770,"std_source":"ohlc4"}` → z | 0.0083 | -0.0191 | 0.00419 | SKIPPED: confirmation block does not improve (confirm_score -0.01906359023166342) |
| 3 | KC | 0.3564 | 296 | `{"ma_type":"HAMMING","ma_period":2,"atr_ma_type":"VIDYA","atr_period":1135,"source":"high"}` → z | 0.0116 | 0.00758 | 0.0044 | ACCEPTED: confirmation block improves and score > every circular-shift null |
| 4 | ADX | 0.3574 | 296 | `{"atr_period":7,"posDM_period":1291,"negDM_period":421,"adx_period":179,"ma_type_atr":"RMA","ma_type_posDM":"VIDYA","ma_type_negDM":"SMA","ma_type_adx":"SMA"}` → di_spread_prev | 0.0423 | 0.0177 | 0.0271 | ACCEPTED: confirmation block improves and score > every circular-shift null |
| 5 | STOCH | 0.3647 | 296 | `{"fastK_period":6,"slowK_period":424,"slowD_period":411,"slowK_ma_type":"SWMA","slowD_ma_type":"RMA"}` → kd | 0.00706 | -0.00152 | 0.00565 | SKIPPED: confirmation block does not improve (confirm_score -0.0015159078417185652) |
| 6 | CHAIKIN | 0.3647 | 296 | `{"fast_period":803,"slow_period":2000,"fast_ma_type":"VIDYA","slow_ma_type":"NW_EPAN"}` → osc_rel | 0.00736 | 0.00641 | 0.0225 | SKIPPED: score 0.00736 <= null max 0.0225 |
| 7 | VP | 0.3647 | 296 | `{"step":400,"half_life":null,"local_window":3,"neighbor_bins":2,"sigma_divisor":8.0,"min_sigma":6.2723}` → share_local | 0.0105 | -0.00262 | 0.0111 | SKIPPED: confirmation block does not improve (confirm_score -0.0026195987562859175); score 0.0105 <= null max 0.0111 |
| 8 | RP | 0.3647 | 296 | `{"bin_size":142,"half_life":90495,"local_window":128,"neighbor_bins":0.737}` → resistance_below | 0.0554 | 0.0165 | 0.024 | ACCEPTED: confirmation block improves and score > every circular-shift null |

Zaakceptowane (S po próbie): `ma_b67c9912471452ec_log_close_over_ma` (MA), `macd_ffab780e02671c2e_line` (MACD), `kc_6c78fa09fd6889ed_z` (KC), `adx_c24cadd6bf43e23b_di_spread_prev` (ADX), `rp_26ba8648fa253966_resistance_below` (RP)

Wyniki prób to wyniki development przy tymczasowej referencji i regule akceptacji; nie są wyborem cech dla Studenta ani dowodem poprawy tradingowej.

## 7. Benchmark całej oceny kandydata

Maszyna: {'cpu': 'Intel64 Family 6 Model 183 Stepping 1, GenuineIntel', 'logical_cpus': 20, 'python': '3.14.5', 'numpy': '2.5.4', 'numba': '0.68.1'}. Kod `f212783d15a06ac1`. Zimny start (import + kompilacja / wczytanie cache JIT wszystkich rodzin): 0.79 s; kontekst I/O 0.4 s; referencja `hist_gbdt` (raz na etap) 73.0 s; peak RSS 1.40 GB.

| Rodzina | Wyjścia | Generacja od początku = budowa stanu (mediana / max) [s] | Biny / kolumna [ms] | Histogram / kolumna [ms] | Gain (3 oceny) / kolumna [ms] | Stan (mediana / max) [B] |
| --- | --- | --- | --- | --- | --- | --- |
| MA | 1 | 0.106 / 0.396 | 33.2 | 6.5 | 0.30 | 840 / 13304 |
| MACD | 2 | 0.278 / 4.338 | 25.8 | 6.5 | 0.30 | 2752 / 30560 |
| BB | 1 | 0.156 / 2.764 | 38.2 | 6.5 | 0.30 | 1556 / 17376 |
| KC | 1 | 0.356 / 5.715 | 37.8 | 6.5 | 0.31 | 2440 / 36616 |
| ADX | 5 | 0.767 / 4.905 | 24.9 | 6.3 | 0.30 | 7672 / 45568 |
| STOCH | 1 | 0.300 / 2.591 | 29.5 | 6.5 | 0.31 | 4172 / 43704 |
| CHAIKIN | 2 | 0.190 / 2.923 | 23.2 | 6.4 | 0.31 | 5144 / 28040 |
| VP | 7 | 0.295 / 0.981 | 39.9 | 6.9 | 0.30 | 134276 / 800008 |
| RP | 7 | 1.131 / 2.005 | 27.9 | 7.1 | 0.30 | 441936 / 3200024 |

Kandydaci / s (cała ocena: generator + wszystkie kolumny): MA_w1: 2.00, MA_w8: 7.42, BB_w1: 0.93, BB_w8: 5.23, VP_w1: 1.11, VP_w8: 6.51.

Koszt live zaakceptowanego zestawu (aktualizacja wszystkich zaakceptowanych generatorów jedną świecą, po bootstrapie od początku): f4_h0: 155.8 µs/świecę, stan 18904 B (3 generatorów); f4_h120: 322.5 µs/świecę, stan 50592 B (5 generatorów).

Szacunek kampanii na Oracle: budżet próby 296 × 9 generatorów ≈ 18 min; 10 000 kandydatów na generator ≈ 4.1 h (przy 6.4 kandydata/s; × liczba Oracle'i, obliczenia cech niezależne od targetu można współdzielić). GPU nieużywane: rekurencje po czasie, histogramy i tak pamięciowo-ograniczone; nie deklarujemy przyspieszenia GPU.

## 8. Pozostałe ograniczenia

- Referencja, strata, agregacja grup, reguła akceptacji i kolejność generatorów — tymczasowe (§4).
- Target Oracle'a zna przyszłość do końca okresu: foldy development są deweloperskie; stan warunkujący pochodzi ze ścieżki referencyjnej (niesie wiedzę z przyszłości).
- Wolnozmienne kolumny dostają dodatni wynik bez informacji (kontrola); null z przesunięć to łagodzi, nie usuwa wyboru najlepszego z wielu kandydatów; determinizm nie usuwa ryzyka dopasowania do danych.
- MAMA i rodziny `tindicators` nieprzeniesione (niezweryfikowane).
- Holdout: zakres 2026-08-01 … 2026-09-15 był odczytany przez pilot (§1).

