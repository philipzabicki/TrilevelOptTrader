# Usprawnienie study etapu 1: drabinka ziaren, model gaussowski, ograniczenia w TPE

Stan: **meta v8 w toku od 2026-12-15 22:53 Warszawa** (`configs/meta8_v1.json`, tylko Hall of Fame: 9 prób, ziarna
drabinki 42–45, log `data/results/trilevel/meta8_run_20261215.log`); wcześniej projekt (decyzja użytkownika 2026-12-15 20:35 Warszawa: „Bierzemy t00 i idziemy
z nim dalej, ale przed tym chcę dopracować study tego etapu bez puszczania nowego”).
Podstawa: wyniki meta v7 ([meta7_plan.md](meta7_plan.md)), model gaussowski `scripts/meta7_gp_rank.py`
(`reports/meta7_gp_rank.json`) i jego objaśnienie (strona „Jak działa model gaussowski na danych meta v7”).

## Co pokazała v7

- Szum jednego ziarna ±0,69 SQN, średniej z 2 ziaren ±0,49; prawdziwe różnice między próbami ±0,57.
- Lider z 2 ziaren (t20 +0,834) załamał się na ziarnach 39–41; t00 (+0,640 → +0,364 na 5 ziarnach) utrzymał się.
- Model gaussowski zapisany przed sprawdzeniem przewidział oba wyniki (t20 miejsce 11, t00 miejsce 3).

## Decyzje użytkownika (2026-12-15 21:34 Warszawa)

1. **Drabinka ziaren 1 → 2 → 4** (pomysł użytkownika: start od 1 ziarna).
   - Każda próba zaczyna od 1 ziarna (37).
   - Drugie ziarno (38), gdy wynik z pierwszego jest w górnej połowie dotychczasowych prób.
   - Ziarna 3 i 4 (39, 40 — do potwierdzenia, patrz otwarte pytania), gdy średnia z 2 ziaren jest „blisko lidera”.
   - Niedopuszczalne ziarno kończy drabinkę od razu.
2. **Model gaussowski w dwóch miejscach, tylko jako ocena:**
   - w trakcie study: powiadomienie po każdej próbie pokazuje obok surowego wyniku wynik wygładzony;
   - po study: top N do końcowego sprawdzenia na nowych ziarnach wybiera model.
   TPE i drabinka działają na surowych średnich.
3. **Sampler zostaje TPE.** Sampler oparty na modelu gaussowskim — na przyszłość (lista poniżej).
4. **Niedopuszczalność jako ograniczenie TPE** (`constraints_func` Optuny) zamiast reguły „najgorszy dopuszczalny
   minus 1”: dopuszczalna próba zawsze ma pierwszeństwo, wśród niedopuszczalnych TPE widzi miarę naruszenia.
   Zapis wyniku (−1) i wybór lidera bez zmian.

## Symulacja drabinki na danych v7 (2026-12-15)

Symulacja `scripts/meta7_ladder_sim.py` na zapisanych wynikach v7 (kolejność prób jak w v7, TPE nie reaguje inaczej — to jej
ograniczenie). Lider = najlepsza bieżąca średnia. „Blisko lidera” = średnia z 2 ziaren ≥ lider − δ.
Ziarna 39/40 znane tylko dla t00, t20, t01; dla pozostałych prób na szczeblu 3 symulacja zostawia średnią z 2 ziaren.

| δ (× 0,49) | przebiegi ziaren (v7: 250) | próby na szczeblu 4 ziaren |
|---|---|---|
| 0 | 207 (83%) | 5 |
| 0,5 | 221 (88%) | 12 |
| 1,0 | 265 (106%) | 34 |
| 1,5 | 297 (119%) | 50 |
| 2,0 | 309 (124%) | 56 |

Około 53 ze 125 prób kończy na 1 ziarnie. W każdym wariancie t20 na 4 ziarnach spada do ok. −0,05 (ziarna 39, 40),
a t01 odpada (ziarno 40 niedopuszczalne).

## Decyzje użytkownika (2026-12-15 22:15 Warszawa)

1. „Blisko lidera” = średnia z 2 ziaren ≥ lider − 0,25 SQN (δ ≈ 0,5 × 0,49; symulacja v7: 88% przebiegów ziaren v7,
   kilkanaście prób na 4 ziarnach).
2. Szczebel 4 ziaren: ziarna 39 i 40. **Każde study zaczyna z nowymi ziarnami** (zwykle start nowego study to Hall of
   Fame poprzedniego, więc ziarna, na których liderzy zostali wybrani, nie mogą być ziarnami nowego study).
3. Równoległość: liczbę wątków dopasować tak, żeby jedno ziarno liczyło się szybko; pomiar 18 vs 9 workerów
   (`scripts/bench_meta7_seed_run_workers.py`, t122 ziarno 37, wynik musi równać się zapisanemu).

## Decyzje użytkownika (2026-12-15 22:24 Warszawa)

4. Miara naruszenia dla TPE: liczba z 3 miesięcy walidacyjnych (foldów), których ziarno nie zaliczyło (przebieg
   przerywa się na pierwszym niezaliczonym, więc niezaliczone = 3 − zaliczone, co najmniej 1); odrzucone etykiety = 4.
5. Hall of Fame: gdy metryka study się zmieniła albo study przeliczono później inną metryką, wchodzi lider każdej
   metryki (jak v5: t77 według CE i t70 według SQN).

## Hall of Fame etapu 1 (2026-12-15)

Decyzja użytkownika 22:15: zebrać wszystkie historyczne study tego etapu, po jednym liderze na study, według metryki
obowiązującej w danym study; jedyny filtr: lider ma pełny obecny zestaw parametrów (tryb f, f, h_min, τ, W).
Lista: `scripts/stage1_hall_of_fame.py` → `reports/stage1_hall_of_fame.json`: 7 study, 10 liderów, 9 różnych zestawów
(lider v6 t01 = lider v7 t00). Dwóch liderów mają single_selection_v2 (t13 z frontu Pareto przed zmianą metryki, t19
po niej) i v5 (t77 według CE, t70 według SQN); full_oracle_v4 ma t221 i t258 (najwyższy przed regułą „Oracle bez
transakcji w lipcu = −1”, która go ukarała; decyzja użytkownika 22:27: do Hall of Fame mimo to, bo Hall of Fame idzie
do nowego study jako start i tam zostanie oceniony od nowa). Pominięte: `oracle_external_opt_v1` (unieważnione
technicznie, 2 próby) i przerwane restarty v5.

## Pomiar równoległości (2026-12-15, laptop, t122 ziarno 37, `scripts/bench_meta7_seed_run_workers.py`)

| układ | czas jednego przebiegu ziarna | przepustowość |
|---|---|---|
| v7: 2 ziarna naraz × 9 workerów | 387 s każde | ~194 s na ziarno |
| 1 ziarno × 18 workerów (Numba/replay 12) | 277 s | 277 s na ziarno |
| 1 ziarno × 9 workerów (Numba/replay 6) | 309 s | 309 s na ziarno |

Wynik (SQN −0,4408) identyczny z zapisanym w v7 we wszystkich układach. Selektor słabo skaluje się powyżej 9
workerów, więc dwa ziarna naraz dają większą przepustowość niż jedno z 18. Szacunek fazy TPE (rozkład szczebli
z symulacji v7: ~53 prób na 1 ziarnie, ~60 na 2, ~12 na 4; bez czasu Oracle):
- jedna próba naraz, ziarna po kolei z 18 workerami: ~16,4 h na 125 prób (v7: ~13,4 h) — wolniej mimo mniejszej
  liczby przebiegów;
- dwie próby naraz (TPE proponuje następną, gdy poprzednia jeszcze się liczy): ~11,9 h (~89% v7).
Decyzja o liczeniu dwóch prób naraz należy do użytkownika (TPE proponuje wtedy bez wyniku jednej próby).

## Kod (2026-12-15)

`src/trilevel_v1/extopt/ladder.py` (drabinka, wynik próby, naruszenie, TPE z ograniczeniem),
`gp_smooth.py` (ocena modelem gaussowskim; odtwarza `reports/meta7_gp_rank.json`), `meta_ladder.py` (driver na bazie
v7; config `configs/meta_ladder_template.json`, wartości study `null` do decyzji), testy `tests/test_meta_ladder.py`.
Nic nie uruchomiono jako study.

## Wynik v8, część Hall of Fame (2026-12-15 22:53 → 23:22 Warszawa, 29 min, 18 przebiegów ziaren)

| próba | źródło | ziarna | wynik (SQN, średnia) | f | h_min | τ | W |
|---|---|---|---|---|---|---|---|
| t02 | single_selection_v2 t19 | 4 | **+0,574** (+0,67 / +0,38 / +0,78 / +0,47) | 0,704 | 71 | 3,23e-3 | 12 |
| t08 | v6 t01 = v7 t00 | 2 | +0,272 (+0,12 / +0,42) | 0,244 | 594 | 1,48e-3 | 52 |
| t00 | oracle_external_opt_v1_1 t06 | 4 | +0,101 | 5,996 | 103 | 1,35e-3 | 57 |
| t04 | full_oracle_v4 t221 | 2 | +0,082 | 0,545 | 174 | 4,48e-3 | 52 |
| t01, t03, t05, t06, t07 | t13, t24, t258, t77, t70 | 1–2 | od −0,76 do −2,32 | | | | |

Wszystkie próby dopuszczalne. Lider t02. Decyzje o ciągu dalszym (punkty losowe, TPE, sprawdzenie końcowe) — u użytkownika.

## v8: 25 prób losowych (start 2026-12-16 00:45 Warszawa)

Decyzja użytkownika 00:36: dalej 25 prób losowych, nie LHS; 00:44: tryb „bez limitu” rzadko, z prawdopodobieństwem 1/25.
Losowanie zwykłe, niezależne (`meta_ladder.random_points`): f log-równomiernie 0,01–512, h_min równomiernie 1–720,
τ log-równomiernie 1e-5–0,1, W równomiernie 1–60. Dołożone do planu przez `--extend-startup` (9 prób Hall of Fame bez
zmian), budżet 34, log `data/results/trilevel/meta8_run_20261216.log`.

Wynik (koniec 2026-12-16 04:16 Warszawa, 3,5 h, 34/34 prób, 61 przebiegów ziaren łącznie; 4 próby niedopuszczalne:
t09, t10, t24, t31). Najlepsze surowo:

| próba | ziarna | wynik | f | h_min | τ | W | model gaussowski (20 startów) |
|---|---|---|---|---|---|---|---|
| t02 (HoF, ss_v2 t19) | 4 | **+0,574** | 0,704 | 71 | 3,2e-3 | 12 | +0,17 (2.) |
| t29 (losowa) | 4 | +0,521 (+1,02 / −0,10 / −0,20 / +1,37) | bez limitu | 443 | 2,7e-2 | 59 | **+0,28 (1.)** |
| t21 (losowa) | 2 | +0,312 | 0,297 | 695 | 2,9e-2 | 10 | +0,15 (3.) |
| t08 (HoF, v7 t00) | 2 | +0,271 | 0,244 | 594 | 1,5e-3 | 52 | −0,08 (6.) |
| t11 (losowa) | 2 | +0,183 | 0,592 | 557 | 6,4e-5 | 39 | |
| t33 (losowa) | 2 | +0,119 | 0,030 | 520 | 8,6e-3 | 16 | +0,05 (4.) |

Szum między ziarnami (model): 0,77. Dalszy budżet (TPE) i sprawdzenie końcowe — decyzja użytkownika.

## v8: 100 prób TPE (start 2026-12-16 04:18 Warszawa)

Decyzja użytkownika 04:18: dokładamy 100 prób (budżet 134); kiedy i na ilu najlepszych sprawdzenie końcowe — później.
TPE z opóźnieniem o jedną próbę (dwie naraz), niedopuszczalne jako ograniczenie. Log
`data/results/trilevel/meta8_run_20261216b.log`.

Przerwa 19:44–21:50: kopia zapasowa rclone użytkownika trzymała otwarty plik próby t85 (`RP.json`) podczas wysyłania
na Dysk Google, więc podmiana pliku się nie udała. Wznowione za zgodą użytkownika, log `meta8_run_20261216c.log`.

## v8: kolejne 100 prób TPE (decyzja 2026-12-17 00:25 Warszawa)

Decyzja użytkownika: po skończeniu budżetu 134 dokładamy kolejne 100 prób (budżet 234). Start automatycznie po zakończeniu
poprzedniego przebiegu (`--run --total 234`), log `data/results/trilevel/meta8_run_20261217.log`.

Zatrzymane przez użytkownika 2026-12-17 17:49 Warszawa („wystarczy”) po 205 zapisanych próbach (t00–t204);
t205 (w trakcie ziaren 44–45) i t206 przerwane, w rejestrze jako RUNNING. Lider surowy t187 +0,576 (4 ziarna:
f 0,481, h_min 637, τ 5,0e-4, W 6), tuż przed t02 +0,574; lider modelu gaussowskiego t02 (~+0,24).
Sprawdzenie końcowe (ziarna, top N) — decyzja użytkownika.

Dokończenie t205 na prośbę użytkownika (17:51): t205 +0,249 na 4 ziarnach. Skrypt zatrzymujący nie zadziałał (zakończył
się razem z sesją), więc study liczyło dalej do 19:04 Warszawa: t206–t212 zapisane, t213 i t214 przerwane (RUNNING).
Łącznie 213 zapisanych prób; liderzy bez zmian (surowo t187, model t02).

## Test końcowy etapu 1, nr 1 — stage1_final_check_1 (decyzja 2026-12-17 20:26 Warszawa)

Osobna nazwa (nie „v8”): `configs/stage1_final_check_1.json`, `src/trilevel_v1/extopt/stage1_final.py`, wynik
`data/results/trilevel/stage1_final_check_1/result.json`. Źródło: 213 zapisanych prób meta-study v8. Wybór: top 3
surowo (t187, t02, t87) + top 3 modelu gaussowskiego (t02, t177, t152) = 5 prób; nowe ziarna 46, 47, 48. Wartość =
średnie SQN po wszystkich ziarnach (drabinka + nowe), jedno niedopuszczalne ziarno → −1.

| Próba | Wybrana przez | Nowe ziarna 46/47/48 | Wynik końcowy |
| --- | --- | --- | --- |
| **t187** (f 0,481, h_min 637, τ 5,0e-4, W 6) | surowo | +0,58 / +0,20 / +0,64 | **+0,531** (7/7 dodatnie) |
| t87 (f 0,752, h_min 611, τ 4,5e-3, W 5) | surowo | +0,29 / +0,21 / +0,13 | +0,403 |
| t177 (f 0,561, h_min 653, τ 5,2e-4, W 3) | model | +0,34 / +0,59 / +0,08 | +0,282 |
| t152 (f 0,628, h_min 687, τ 8,2e-3, W 4) | model | −1,35 / +0,27 / −0,01 | −0,134 |
| t02 (f 0,704, h_min 71, τ 3,2e-3, W 12) | oba | niedopuszczalna / +0,28 / +0,03 | odpada (−1) |

Lider testu: **t187**. Decyzja użytkownika 2026-12-17 21:58 Warszawa: **t187 przechodzi do etapu 2** jako wybrany Oracle etapu 1.

## Bogatszy fit cech t187, krok 1 — stage1_richer_fit_1 (decyzja 2026-12-17 23:15 Warszawa)

Budżet fazy 1 selektora ×4 (1024 → 4096, każdy generator ×4), próbka, pula 8 i próg bez zmian; ziarna 46–48 w parach
ze zwykłym fitem (`src/trilevel_v1/extopt/stage1_richer_fit.py`, `configs/stage1_richer_fit_1.json`).

| Ziarno | Bogatszy (×4) | Zwykły | Kolumny bogatszy / zwykły | Czas przebiegu |
| --- | --- | --- | --- | --- |
| 46 | −0,234 | +0,582 | 184 / 192 | 18,4 min |
| 47 | −0,230 | +0,197 | 309 / 231 | 28,5 min (równolegle) |
| 48 | +0,639 | +0,637 | 152 / 245 | 16,3 min |
| średnio | +0,058 | +0,472 | | |

Większy budżet fazy 1 nie pomógł (2 z 3 ziaren gorzej, trzecie równo). Krok 2 — decyzja użytkownika.
Następnie (zgoda 23:31): rozdzielenie ziarna próbki od reszty, `stage1_seed_split_1`.

### Rozdzielenie ziarna — stage1_seed_split_1 (wynik 2026-12-18 00:09)

Ziarno próbki selektora osobno od reszty ziarna (TPE fazy 1, przesunięcia walidacji, Student); t187, budżet 1024.

| Reszta \ próbka | 46 | 47 | 48 |
| --- | --- | --- | --- |
| 46 | +0,582 (192 kol.) | +0,795 (368) | +0,923 (223) |
| 47 | +0,483 (125) | +0,197 (231) | — |
| 48 | +0,449 (161) | — | +0,637 (245) |

Zmiana samej próbki (reszta 46): rozstęp 0,34; zmiana samej reszty (próbka 46): rozstęp 0,13. Po 3 punkty na stronę —
wskazanie, nie dowód: próbka wydaje się większym źródłem rozrzutu. Dalsze kroki — decyzja użytkownika.

## Wynik v9, część Hall of Fame (2026-12-21 06:33 → 08:11 UTC, 1 h 38 min, 26 przebiegów ziaren, wstrzymane do przeglądu)

`configs/meta9_v1.json`, driver `trilevel_v1.extopt.meta9`, selektor Etapu 1 v2 (`rp-2.2`, dynamiczny budżet 1024,
zróżnicowane top-8, rozłączna walidacja Faza 1/Faza 2, pełne rundy Fazy 2 na 24 576 rozproszonych minutach), świeże
ziarna drabinki `49–52`, Hall of Fame v2 (`reports/stage1_hall_of_fame_v2.json`, 10 unikalnych liderów łącznie z `v8/t187`).
Wstrzymane automatycznie po `--total 10` (25 prób losowych `t10–t34` z `unlimited_p = 0,1` czeka na sygnał wznowienia).

| próba | źródło | ziarna | wynik meta9 (SQN) | PnL / mies. | Val CE | wynik meta8 | f | h_min | τ | W |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **t03** | ninefold_student_v3 t24 | 4 | **+0,376** (−0,16 / −0,03 / +0,76 / +0,93) | **+23,5 USDC** | 0,967 | −0,784 (1s) | 0,251 | 43 | 1,74e-4 | 33 |
| t02 | single_selection_v2 t19 | 4 | +0,155 (+0,40 / +0,25 / −0,16 / +0,13) | +14,6 USDC | 0,831 | +0,574 (4s) | 0,704 | 71 | 3,23e-3 | 12 |
| t09 | meta v8 t187 | 2 | +0,010 (−0,07 / +0,09) | +3,9 USDC | 0,951 | +0,576 (4s) | 0,481 | 637 | 4,98e-4 | 6 |
| t04 | full_oracle_v4 t221 | 4 | −0,007 (+0,61 / +0,08 / +0,28 / −0,99) | +6,7 USDC | 0,786 | +0,082 (2s) | 0,545 | 174 | 4,48e-3 | 52 |
| t05 | full_oracle_v4 t258 | 2 | −0,226 (+0,65 / −1,10) | +5,6 USDC | 1,818 | −0,878 (1s) | 0,022 | 338 | 7,11e-3 | 53 |
| t00 | oracle_external_opt_v1_1 t06 | 4 | −0,308 (−1,14 / −0,44 / +0,16 / +0,19) | −7,5 USDC | 0,709 | +0,101 (4s) | 5,996 | 103 | 1,35e-3 | 57 |
| t08 | v6 t01 = v7 t00 | 2 | −0,392 (+0,23 / −1,01) | −17,4 USDC | 0,778 | +0,271 (2s) | 0,244 | 594 | 1,48e-3 | 52 |
| t01 | single_selection_v2 t13 | 2 | niedop. (−1,00; s49 +0,18, s50 0 zamkn.) | — | 0,741 | −2,317 (1s) | bez lim. | 53 | 2,08e-4 | 7 |
| t07 | meta v5 t70 | 1 | −2,896 | −86,7 USDC | 0,738 | −1,702 (2s) | 59,02 | 6 | 6,58e-5 | 51 |
| t06 | meta v5 t77 | 1 | −4,740 | −108,1 USDC | 0,650 | −0,759 (1s) | 35,57 | 14 | 5,13e-5 | 30 |

Dopuszczalne 9/10 (model gaussowski uruchomi się od 10. dopuszczalnej próby, tj. zaraz po wznowieniu).

## v9: 25 prób losowych (`t10–t34`, 2026-12-21 08:18 → 11:00 UTC, 2 h 41 min, łącznie 35/35 prób, 76 przebiegów ziaren)

Zatwierdzone 25 prób losowych (`--total 35`, `unlimited_p = 1/10`, 6 prób w trybie `bez limitu`).
Łącznie 29/35 prób dopuszczalnych (6 niedopuszczalnych: `t01`, `t15`, `t26`, `t28`, `t31`, `t32`).
Model gaussowski (20 startów): **szum między ziarnami `seed_sd = 0,616`** (w `meta8`: `0,77`, w `meta7`: `0,69`),
**siła sygnału między Oracle’ami `signal_sd = 1,029`** (ponad 2× wyższy stosunek sygnału do szumu niż w `meta7`),
kluczowa oś przestrzeni: `log_f` (`length_scale = 0,047`).

Czołówka po 35 próbach (wszystkie 7 prób na 4 ziarnach z dodatnim SQN):

| próba | źródło | ziarna | wynik SQN (surowy) | model GP (20 startów) | PnL / mies. | Val CE | f | h_min | τ | W |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **t10** | losowa | 4 | **+0,390** (+0,25 / +0,03 / +0,77 / +0,52) | +0,136 (#4) | **+31,1 USDC** | 0,797 | 14,77 | 711 | 2,50e-4 | 17 |
| **t03** | HoF (`v3/t24`) | 4 | +0,376 (−0,16 / −0,03 / +0,76 / +0,93) | **+0,216 (#1)** | +23,5 USDC | 0,967 | 0,251 | 43 | 1,74e-4 | 33 |
| t34 | losowa | 4 | +0,311 (+0,08 / +0,43 / +0,19 / +0,55) | +0,145 (#2) | +25,9 USDC | 0,963 | 0,224 | 526 | 9,11e-2 | 57 |
| t29 | losowa | 4 | +0,270 (+0,06 / +0,48 / +0,26 / +0,27) | +0,081 (#8) | +19,5 USDC | 0,793 | 0,290 | 114 | 3,73e-2 | 10 |
| t16 | losowa | 4 | +0,242 (+0,20 / +0,46 / +0,56 / −0,26) | +0,081 (#9) | +21,1 USDC | 0,745 | 0,515 | 296 | 5,57e-3 | 60 |
| t33 | losowa | 4 | +0,164 (+0,02 / +0,60 / +0,36 / −0,32) | +0,141 (#3) | +14,9 USDC | 0,746 | 0,646 | 300 | 5,08e-2 | 51 |
| t02 | HoF (`v2/t19`) | 4 | +0,155 (+0,40 / +0,25 / −0,16 / +0,13) | +0,127 (#5) | +14,6 USDC | 0,831 | 0,704 | 71 | 3,23e-3 | 12 |

Dalszy budżet TPE — decyzja użytkownika.

## v9: 50 prób TPE (`t35–t84`, 2026-12-21 11:11 → 16:50 UTC, 5 h 39 min, łącznie 85/85 prób, 178 przebiegów ziaren)

Zatwierdzone 50 prób TPE (`--total 85`, `tpe_lag = 1`, niedopuszczalne jako ograniczenie `folds_not_passed`).
Łącznie `74/85` (87,1%) dopuszczalnych (`45/50` w TPE), `18` prób przeszło pełne 4 ziarna, w tym **`8` z 4/4 dodatnimi ziarnami** (`t46`, `t61`, `t69`, `t10`, `t37`, `t34`, `t29`, `t42`).
Średni czas selekcji na 178 przebiegach ziaren: **`238,6 s`** (mediana `230,4 s`), mediana `Val CE = 0,7830`.
Model GP (20 startów): `seed_sd = 0,726`, `signal_sd = 0,640`, skale długości `log_f = 0,280`, `h_min = 0,721`, `log_tau = 0,687`, `W = 20,0`.

Po 85 próbach zarysowały się dwa wyraźne bieguny:
- **Surowa czołówka TPE (wysokie `f = 5–46`, długie `h_min = 575–682`):** najwyższe wyniki (`+0,625` do `+0,656`, `+43..+47 USDC/mies.`), ale obok nich pojawiło się kilka słabych sąsiadów (`t48 −1,21`, `t71–t77 −0,41..−2,13`, `t84` niedop. na 4. ziarnie po `+0,65 / +1,03 / +0,64`), przez co GP obniżyło cały ten klaster.
- **Czołówka modelu GP (niskie `f = 0,25–0,70`, krótsze `h_min = 71–409`, głównie `71–300`):** mniejsze szczyty (`+0,16..+0,40`), ale niemal brak załamań wśród sąsiadów.

| Ranking | Próba | Źródło | Ziarna | SQN (surowy) | Model GP (20 startów) | PnL / mies. | Val CE | f | h_min | τ | W |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Surowy #1 | **t46** | TPE | 4/4 + | **+0,656** (+0,08 / +1,23 / +0,94 / +0,38) | −0,117 (#35) | +42,7 USDC | 0,797 | 5,24 | 575 | 3,34e-3 | 20 |
| Surowy #2 | **t61** | TPE | 4/4 + | **+0,635** (+0,50 / +0,71 / +0,75 / +0,58) | −0,113 (#32) | +46,0 USDC | 0,785 | 9,82 | 650 | 5,55e-2 | 11 |
| Surowy #3 | **t69** | TPE | 4/4 + | **+0,625** (+0,85 / +0,55 / +0,36 / +0,74) | −0,123 (#36) | **+47,3 USDC** | **0,749** | 45,6 | 682 | 1,91e-2 | 20 |
| GP #1 | **t29** | losowa | 4/4 + | +0,270 (+0,06 / +0,48 / +0,26 / +0,27) | **+0,242 (#1)** | +19,5 USDC | 0,793 | 0,290 | 114 | 3,73e-2 | 10 |
| GP #2 / Sur. #4 | **t60** | TPE | 2/2 + | +0,400 (+0,54 / +0,26) | **+0,238 (#2)** | +30,0 USDC | 0,904 | 0,248 | 122 | 4,97e-2 | 14 |
| GP #3 | t04 | HoF (`v4/t221`) | 4 | −0,007 (+0,61 / +0,08 / +0,28 / −0,99) | +0,145 (#3) | +6,7 USDC | 0,786 | 0,545 | 174 | 4,48e-3 | 52 |
| GP #4 | t02 | HoF (`v2/t19`) | 4 | +0,155 (+0,40 / +0,25 / −0,16 / +0,13) | +0,108 (#4) | +14,6 USDC | 0,831 | 0,704 | 71 | 3,23e-3 | 12 |
| GP #5 | t62 | TPE | 2/2 + | +0,177 (+0,18 / +0,17) | +0,104 (#5) | +10,9 USDC | 0,822 | 0,257 | 409 | 3,15e-2 | 21 |
| GP #6 | t16 | losowa | 4 | +0,242 (+0,20 / +0,46 / +0,56 / −0,26) | +0,103 (#6) | +21,1 USDC | 0,745 | 0,515 | 296 | 5,57e-3 | 60 |

Decyzja o dalszym budżecie TPE lub teście końcowym — u użytkownika.

## v9: kolejne 100 prób TPE (`t85–t184`, 2026-12-21 17:58 → 2026-12-22 17:16 UTC, 11,5 h aktywnego liczenia + ~11,7 h uśpienia w nocy, łącznie 185/185 prób, 371 przebiegów ziaren)

Zatwierdzone `+100` prób TPE (`--total 185`). Łącznie **`168/185` (90,8%)** dopuszczalnych (`94/100` w nowej setce), `29` prób przeszło pełne 4 ziarna, w tym **`9` z 4/4 dodatnimi ziarnami** (doszła `t105`: `+0,422`).
Mediana czasu selekcji na 371 przebiegach ziaren: **`239,8 s`** (średnia 358,7 s zawyżona przez nocne uśpienie w trakcie selekcji `t115`), mediana `Val CE = 0,7752` (średnia `0,8295`).
Model GP (20 startów, `n = 168`): `seed_sd = 0,724`, `signal_sd = 0,581`, poziom bazowy `−0,409`, skale długości `log_f = 0,277`, `h_min = 0,795`, `log_tau = 0,810`, `W = 20,0`.

Kluczowy wynik dodatkowej setki:
- **Obaj liderzy bez zmian:** żaden nowy punkt z `t85–t184` nie pobił surowej trójki `t46 (+0,656)` / `t61 (+0,635)` / `t69 (+0,625)` ani liderów GP `t29 (+0,236)` / `t60 (+0,235)`. Najlepsza nowa próba to **`t105` (`+0,422`, surowy #4, 4/4 +)**.
- **Zafiksowanie TPE na pasie `h_min >= 550`:** aż **`97/100`** nowych prób TPE trafiło w `h_min >= 550`, a **`0/100`** w strefę GP (`f < 1, h_min <= 400`).
- **Wyraźny kontrast średnich w obu strefach:**
  - strefa wysokiego `f` i długiego `h_min` (`f >= 2`, `h_min >= 550`, `n = 74`): średni SQN **`−0,372`**, mediana **`−0,301`**, tylko `35%` dodatnich i `34%` poniżej `−0,50` — gęste wpadki jeszcze mocniej obniżyły ocenę GP liderów surowych (`t46` do `−0,181`, #104; `t61` do `−0,143`, #85; `t69` do `−0,263`, #126);
  - strefa niskiego `f` i krótszego `h_min` (`0,15 <= f <= 1,2`, `h_min <= 410`, `n = 11`): średni SQN **`+0,040`**, mediana **`+0,164`**, `64%` dodatnich i tylko `9%` poniżej `−0,50`.

| Ranking | Próba | Źródło | Ziarna | SQN (surowy) | Model GP (20 startów) | PnL / mies. | Val CE | f | h_min | τ | W |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Surowy #1 | **t46** | TPE | 4/4 + | **+0,656** (+0,08 / +1,23 / +0,94 / +0,38) | −0,181 (#104) | +42,7 USDC | 0,797 | 5,24 | 575 | 3,34e-3 | 20 |
| Surowy #2 | **t61** | TPE | 4/4 + | **+0,635** (+0,50 / +0,71 / +0,75 / +0,58) | −0,143 (#85) | +46,0 USDC | 0,785 | 9,82 | 650 | 5,55e-2 | 11 |
| Surowy #3 | **t69** | TPE | 4/4 + | **+0,625** (+0,85 / +0,55 / +0,36 / +0,74) | −0,263 (#126) | **+47,3 USDC** | 0,749 | 45,6 | 682 | 1,91e-2 | 20 |
| Surowy #4 | **t105** | TPE (nowa) | 4/4 + | +0,422 (+0,58 / +0,46 / +0,13 / +0,52) | −0,048 (#19) | +27,8 USDC | 0,820 | 0,521 | 694 | 6,06e-3 | 18 |
| GP #2 / Sur. #5 | **t60** | TPE | 2/2 + | +0,400 (+0,54 / +0,26) | **+0,235 (#2)** | +30,0 USDC | 0,904 | 0,248 | 122 | 4,97e-2 | 14 |
| Surowy #6 | t123 | TPE (nowa) | 4 | +0,398 (+0,78 / +0,06 / +0,78 / −0,03) | −0,356 (#147) | +32,1 USDC | 0,827 | 263 | 703 | 9,07e-3 | 6 |
| GP #1 | **t29** | losowa | 4/4 + | +0,270 (+0,06 / +0,48 / +0,26 / +0,27) | **+0,236 (#1)** | +19,5 USDC | 0,793 | 0,290 | 114 | 3,73e-2 | 10 |
| GP #3 | t04 | HoF (`v4/t221`) | 4 | −0,007 (+0,61 / +0,08 / +0,28 / −0,99) | +0,132 (#3) | +6,7 USDC | 0,786 | 0,545 | 174 | 4,48e-3 | 52 |
| GP #4 | **t16** | losowa | 4 | +0,242 (+0,20 / +0,46 / +0,56 / −0,26) | +0,106 (#4) | +21,1 USDC | **0,745** | 0,515 | 296 | 5,57e-3 | 60 |
| GP #5 | t62 | TPE | 2/2 + | +0,177 (+0,18 / +0,17) | +0,096 (#5) | +10,9 USDC | 0,822 | 0,257 | 409 | 3,15e-2 | 21 |
| GP #6 | t33 | losowa | 4 | +0,164 (+0,02 / +0,60 / +0,36 / −0,32) | +0,087 (#6) | +14,9 USDC | 0,746 | 0,646 | 300 | 5,08e-2 | 51 |

Study zatrzymane na 185/185 próbach — decyzja o teście końcowym na świeżych ziarnach (lub dalszych krokach) u użytkownika.

## Test końcowy `stage1_final_check_2` (`configs/stage1_final_check_2.json`, 2026-12-22 22:44 → 23:54 UTC, 1 h 10 min)

Zatwierdzone 7 kandydatów (`raw_top = 4`: `t46`, `t61`, `t69`, `t105` + `gp_top = 3`: `t29`, `t60`, `t04`) × 3 świeże ziarna (`53, 54, 55`, `21` przebiegów, wynik w `data/results/trilevel/stage1_final_check_2/result.json`).

| Miejsce | Próba | Wybór | Drabinka (49–52) | Świeże ziarna (53 / 54 / 55) | Śr. świeżych | **Wynik łączny** | GP przed testem | f | h_min | τ | W |
|---:|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **1** | **t60** | GP #2 | +0,400 (2s) | +0,203 / −0,793 / +0,671 | **+0,027** | **+0,176** (5s) | +0,235 (#2) | 0,248 | 122 | 4,97e-2 | 14 |
| **2** | **t105** | Sur. #4 | +0,422 (4s) | +0,002 / +0,214 / −0,684 | −0,156 | **+0,175** (7s) | −0,048 (#19) | 0,521 | 694 | 6,06e-3 | 18 |
| **3** | **t29** | GP #1 | +0,270 (4s) | −0,290 / −0,190 / +0,531 | **+0,017** | **+0,161** (7s) | +0,236 (#1) | 0,290 | 114 | 3,73e-2 | 10 |
| 4 | t04 | GP #3 | −0,007 (4s) | −0,042 / −0,333 / −0,188 | −0,188 | −0,084 (7s) | +0,132 (#3) | 0,545 | 174 | 4,48e-3 | 52 |
| 5 | t69 | Sur. #3 | +0,625 (4s) | −0,667 / −0,610 / −2,188 | −1,155 | −0,138 (7s) | −0,263 (#126) | 45,6 | 682 | 1,91e-2 | 20 |
| 6 | t46 | Sur. #1 | +0,656 (4s) | −0,665 / −0,512 / niedop. | niedop. | −1,000 | −0,181 (#104) | 5,24 | 575 | 3,34e-3 | 20 |
| 7 | t61 | Sur. #2 | +0,635 (4s) | −0,487 / −0,740 / niedop. | niedop. | −1,000 | −0,143 (#85) | 9,82 | 650 | 5,55e-2 | 11 |

Wnioski i diagnoza (`1 150` foldów całego `meta9` + `stage1_final_check_2`):
1. **Model GP w pełni się potwierdził:** cała surowa trójka `t46`, `t61`, `t69` (ostrzegana przez GP: `#85`, `#104`, `#126`) załamała się kompletnie na świeżych ziarnach, a jedynymi kandydatami z dodatnią średnią na świeżych ziarnach okazał się duet liderów GP (`t60 +0,027`, `t29 +0,017`). Mimo to żaden z nich nie zbliżył się do wyniku `meta8/t187` w `stage1_final_check_1` (`+0,531` na 7 ziarnach, świeże `+0,472`).
2. **Główna przyczyna rozrzutu i załamań leży dziś po stronie reguły wyboru `(checkpoint, θ)` na ES (`choose_pair` po `es_sqn`), nie selektora cech:**
   - **`19 / 19` (`100%`) niedopuszczalnych foldów** w całym `meta9` (w tym `t46 s55` i `t61 s55`) wybrało parę z zaledwie **`es_closes = 1`** na 2 tygodniach ES — ani jeden fold z `es_closes >= 2` nie miał 0 zamknięć w walidacji.
   - **Overtrading na niskim `θ`:** na wszystkich `1 150` foldach wybór `θ ∈ {0,0..0,3}` (`n = 188`, śr. `104,6` trans./mies.) daje średni PnL **`−54,3 USDC`** (mediana `−71,5`; Fold 2: **`−95,1 USDC`**), `θ ∈ {0,4..0,5}` (`n = 165`) daje **`−29,0 USDC`**, a `θ ∈ {0,6..0,8}` (`n = 797`, śr. `32,0` trans./mies.) daje **`+15,4 USDC`** (Fold 2: **`+9,4`**).
   - **Przeuczone późne checkpointy (`Val CE >= 1,2`, `n = 60`):** średni PnL **`−23,2 USDC`** (mediana `−53,1`), np. `t105 s53 F3` (`ce = 3,58`, `−155`), `t105 s55 F1` (`ce = 3,38`, `−47`), `t04 s55 F3` (`ce = 3,17`, `−147`).
3. **Ogólny poziom `meta9` vs `meta8`:** mediana SQN wszystkich dopuszczalnych przebiegów w `meta9` (`+0,002`, `n = 373`) jest wyższa niż w `meta8` (`−0,069`, `n = 413`), ale TPE zafiksowało się na głośnym pasie `h_min >= 550` (`97/100` prób `t85–t184`), a szum reguły ES (`choose_pair`) zdominował ocenę pojedynczych ziaren. Decyzja o dalszym kroku u użytkownika.

## Benchmark statystycznych reguł wyboru `(checkpoint, θ)` na ES (`bench_es_rules.py`, 2026-12-23)

Aby usunąć główną przyczynę szumu i załamań wykrytą po `stage1_final_check_2` **bez wprowadzania jakichkolwiek ręcznych progów overtradingu ani stałych odcięć `θ`**, przeprowadzono pełny benchmark par `(checkpoint, θ)` na `67` zapisanych przebiegach `meta9` (`201` foldów, `17` niezależnych Oracle’ów; skrypt [scripts/bench_es_rules.py](../scripts/bench_es_rules.py), cache poza `C:` w `.cache/es_rule_bench/`):
- **Panel `final7` (`47` przebiegów, `141` foldów):** wszystkie `7` kandydatów ze `stage1_final_check_2` (`t46, t61, t69, t105, t29, t60, t04`) × pełne ziarna `49–55` (`49–50` + `53–55` dla `t60`).
- **Panel `indep10` (`20` przebiegów, `60` foldów — niezależna kontrola generalizacji):** `10` innych Oracle’ów z `meta9` (`t09` = `meta8/t187`, `t16`, `t02`, `t03`, `t10`, `t34`, `t37`, `t123`, `t142`, `t00`) × ziarna `49, 50`.
- **Weryfikacja wierności:** `67 / 67` przebiegów (`201 / 201` foldów) odtworzyło oryginalne wyniki `meta9` **bitowo dokładnie** (`orig == new`), po czym na zapisanych macierzach `es`/`val` oceniono kilkadziesiąt statystycznie uzasadnionych reguł bez ponownego treningu.

### 1. Dlaczego obecna reguła (`all + es_sqn + es_closes >= 1`) zawodziła — 3 błędy konstrukcyjne
1. **Przeglądanie przeuczonych checkpointów cierpliwości i niedouczonych wczesnych punktów (`all`):** w `83–85%` foldów `meta8`/`meta9` wybierany był checkpoint inny niż `min(ES CE)`. Ograniczenie do otoczenia `1-SE` minimum ES CE (reguła Breimana z godzinowym błędem blokowym SE: `ce_1se`) lub odrzucenie checkpointów cierpliwości (`no_patience`) eliminuje wybór przeuczonych punktów bez żadnego strojenia ręcznego.
2. **Rozkład o 1 stopniu swobody przy `es_closes = 1`:** w `hlsim` otwarta pozycja z końca segmentu bywała dopisywana jako 2. obserwacja w `m_trade_t` (`df = 1`), dając ogromne losowe wartości `t` i odpowiadając za **`19/19` (`100%`)** niedopuszczalnych foldów w `meta9`. Wymóg `es_closes >= 2` (minimalny warunek istnienia niezerowej wariancji próby zamkniętych transakcji: `df >= 1`) zlikwidował niedopuszczalność do **`67 / 67` (`100%`)** w obu panelach.
3. **Mnożnik `√N` w `es_sqn` na stałym 14-dniowym oknie:** metryka transakcyjna `√N · μ / σ` nagradza sztuczne rozdrabnianie handlu w dziesiątki transakcji w 2 tygodnie. Zastąpienie jej metryką **stałoczasową** na godzinowej krzywej kapitału (`sharpe_h`, `sortino_h`, `nw_sharpe_h`, `log_growth` — bez czynnika `√N_transakcji`) samoistnie zredukowało foldy overtradingu (`es_closes > 50`) z `15` do `1–3` bez żadnego górnego limitu liczby transakcji.

### 2. Wyniki zbiorcze (wszystkie `67` przebiegów / `201` foldów / `17` Oracle’ów)

| Reguła ES | Dop. | SQN łączny (`final7` / `indep10`) | Med. SQN | ΔSQN vs obecna (95% CI, Wilcox. `p`) | PnL / mies. | Val CE | `seedSD` | Popr. (przeb. / Or.) | Ckpt. ES | Foldy `cl>50` |
|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|
| Obecna (`all + es_sqn + cl>=1`) | 65/67 | `+0,081` (`+0,099` / `+0,150`*) | +0,246 | baza | +14,3 USDC | 0,845 | 0,603 | — | 7,1 (100%) | 15 |
| **`ce_1se + sharpe_h + cl>=2`** | **67/67** | **`+0,333`** (**`+0,372`** / `+0,240`) | **+0,372** | **`+0,252` (`[+0,120, +0,387]`, `p=0,0010`)** | **+25,0 USDC** | **0,775** | **0,363** | 41/67 · 11/17 | **3,3 (46%)** | **3** |
| `ce_1se + sortino_h + cl>=2` | **67/67** | `+0,318` (`+0,360` / `+0,219`) | **+0,372** | `+0,237` (`[+0,102, +0,374]`, `p=0,0020`) | +24,1 USDC | 0,776 | **0,351** | 42/67 · 11/17 | 3,3 (46%) | 3 |
| `ce_1se + nw_sharpe_h + cl>=2` | **67/67** | `+0,304` (`+0,341` / `+0,218`) | +0,372 | `+0,223` (`[+0,094, +0,359]`, `p=0,0037`) | +23,7 USDC | 0,776 | 0,379 | 41/67 · 10/17 | 3,3 (46%) | 3 |
| `ce_1se + log_growth + cl>=2` | **67/67** | `+0,293` (`+0,326` / `+0,214`) | +0,346 | `+0,211` (`[+0,075, +0,352]`, `p=0,0052`) | +23,6 USDC | 0,775 | 0,415 | 40/67 · 10/17 | 3,3 (46%) | 3 |
| **`no_patience + log_growth + cl>=2`** | **67/67** | **`+0,301`** (`+0,302` / **`+0,297`**) | +0,268 | `+0,219` (`[+0,073, +0,375]`, `p=0,0050`) | +24,9 USDC | 0,785 | 0,368 | 39/67 · **15/17** | 4,1 (57%) | **1** |
| `no_patience + sharpe_h (smooth θ) + cl>=2` | **67/67** | `+0,314` (`+0,321` / **`+0,299`**) | +0,304 | `+0,233` (`[+0,080, +0,395]`, `p=0,0081`) | **+27,8 USDC** | 0,786 | 0,416 | 39/67 · 14/17 | 4,1 (57%) | **1** |
| `no_patience + sharpe_h + cl>=2` | **67/67** | `+0,273` (`+0,267` / `+0,287`) | +0,198 | `+0,192` (`[+0,050, +0,341]`, `p=0,0117`) | +22,9 USDC | 0,778 | 0,397 | 40/67 · **15/17** | 4,1 (57%) | 2 |
| `min_ce + sharpe_h + cl>=2` (tylko 1 ckpt) | **67/67** | `+0,199` (`+0,243` / `+0,095`) | +0,330 | `+0,118` (`[−0,021, +0,260]`, `p=0,0464`) | +18,4 USDC | 0,778 | 0,377 | 40/67 · 11/17 | 1,0 (14%) | 4 |
| `ce_1se + no_best_trade + cl>=2` (odrzucona) | 67/67 | `−0,076` (`−0,075` / `−0,077`) | +0,180 | ujemna na obu panelach | +5,0 USDC | 0,777 | 0,650 | — | 3,3 (46%) | — |

\* Dla obecnej reguły średnia `SQN_pen` (z karą `−1,0` za 2 niedopuszczalne przebiegi `t46 s55`, `t61 s55`) wynosi `+0,081` (na `65/67` dopuszczalnych: `+0,114`, tj. `+0,099` na `final7` i `+0,150` na `indep10`). Cała rodzina `ce_1se + metryka stałoczasowa + cl>=2` wygrywa wysoce istotnie (`p = 0,0010–0,0052`), co dowodzi efektu strukturalnego, a nie dopasowania jednej metryki. Zauważalnie słabszy jest sztywny `min_ce` (tylko 1 punkt kontrolny traci na `indep10`), ponieważ minimum ES CE na 14 dniach ma szum rzędu `1 SE`.

### 3. Przeliczony ranking `final7` (49–52 vs świeże 53–55) pod dwoma czołowymi regułami

| Próba | Obecna (`all + es_sqn`) | **`ce_1se + sharpe_h + cl>=2`** (49–52 / świeże 53–55 / **łączny**, PnL) | **`no_patience + log_growth + cl>=2`** (49–52 / świeże / **łączny**, PnL) | Parametry Oracle’a |
|---|---|---|---|---|
| **t105** | `+0,175` (św. `−0,156`) | `+0,490` / **`+0,757`** / **`+0,604`** (`sd=0,258`, **`+43,5 USDC/m`**) | `+0,139` / `+0,621` / `+0,345` (`+30,5`) | `f=0,521, h_min=694, τ=6,06e-3, W=18` |
| **t46** | `−1,000` (s55 niedop.) | `+0,660` / `+0,261` / **`+0,489`** (`sd=0,475`, `+32,2 USDC/m`) | `+0,615` / `+0,387` / **`+0,517`** (`+35,6`) | `f=5,24, h_min=575, τ=3,34e-3, W=20` |
| **t60** | `+0,176` (5s, św. `+0,027`) | `+0,454` / **`+0,425`** / **`+0,437`** (`sd=0,213`, `+32,1 USDC/m`) | `+0,288` / `+0,204` / `+0,238` (`sd=0,087`, `+19,3`) | `f=0,248, h_min=122, τ=4,97e-2, W=14` |
| **t69** | `−0,138` (św. `−1,155`) | `+0,724` / `−0,059` / `+0,388` (`+30,4 USDC/m`) | `+0,495` / `−0,008` / `+0,280` (`+23,3`) | `f=45,6, h_min=682, τ=1,91e-2, W=20` |
| **t04** | `−0,084` (św. `−0,188`) | `+0,273` / `+0,271` / `+0,272` (`sd=0,179`, `+19,7 USDC/m`) | `+0,309` / `+0,063` / `+0,204` (`+19,7`) | `f=0,545, h_min=174, τ=4,48e-3, W=52` |
| **t61** | `−1,000` (s55 niedop.) | `+0,264` / `+0,277` / `+0,269` (`sd=0,285`, `+19,6 USDC/m`) | `+0,300` / `+0,233` / `+0,271` (`+22,0`) | `f=9,82, h_min=650, τ=5,55e-2, W=11` |
| **t29** | `+0,161` (św. `+0,017`) | `+0,254` / `+0,046` / `+0,165` (`+15,2 USDC/m`) | `+0,350` / `+0,099` / `+0,243` (`+20,9`) | `f=0,290, h_min=114, τ=3,73e-2, W=10` |

Na panelu niezależnym `indep10` (2 ziarna `49, 50`) pod `ce_1se + sharpe_h + cl>=2` najwyższe wyniki osiągnęły `t123` (`+0,702`, `+49,5 USDC/m`), `t142` (`+0,485`, `+37,0`), `t02` (`+0,442`, `+32,1`), `t16` (`+0,324`; pod `no_patience + log_growth`: `+0,661`, `+50,0 USDC/m`), natomiast `t09` (`meta8/t187`) pozostał słaby (`−0,004` pod `ce_1se`, `+0,140` pod `no_patience`). Decyzja o wyborze docelowej reguły ES (`ce_1se + sharpe_h + cl>=2` jako faworyt vs `no_patience + log_growth + cl>=2` jako alternatywa o najszerszym zasięgu `15/17` Oracle’ów) należy do użytkownika.

## Meta-study v10 — 3 pasma `h_min` i bezparametrowa metryka `log_growth_dd` (decyzje 2026-12-30)

Aby wyeliminować ślepą plamkę liniowego `h_min ∈ [1, 720]` (w `meta9`: `0/25` losowych poniżej `98 min` i `141/168` prób przy `h_min ≥ 420`) oraz ślepotę `SQN` i surowego Calmara na skalę pozycji, Etap 1 przechodzi na driver [src/trilevel_v1/extopt/meta10.py](../src/trilevel_v1/extopt/meta10.py) (bez zmian w zamrożonych modułach `meta5–meta9`):

1. **3 osobne study pasmowe po `h_min` (skala logarytmiczna wewnątrz każdego pasma, `f/τ/W` bez zmian):**
   - **Pasmo 1** ([configs/meta10_b1.json](../configs/meta10_b1.json)): `h_min ∈ [2, 30]` min (`log = true`), start z `2` wpisów Hall of Fame v3 (`v5/t77 h=14`, `v5/t70 h=6`).
   - **Pasmo 2** ([configs/meta10_b2.json](../configs/meta10_b2.json)): `h_min ∈ [31, 120]` min (`log = true`), start z `5` wpisów Hall of Fame v3 (`v1.1/t06 h=103`, `v2/t13 h=53`, `v2/t19 h=71`, `v3/t24 h=43`, `meta9/t29 h=114`).
   - **Pasmo 3** ([configs/meta10_b3.json](../configs/meta10_b3.json)): `h_min ∈ [121, 360]` min (`log = true`), start z `3` wpisów Hall of Fame v3 (`v4/t221 h=174`, `v4/t258 h=338`, `meta9/t60 h=122`).
   - Budżet: **`128` prób na pasmo (`3 × 128` łącznie)**; wspólne `shared_subdir = trilevel_meta_v7` (natychmiastowe użycie już policzonych ścieżek Oracle’a Lagrange’a).
2. **Bezparametrowa metryka `log_growth_dd` w ES i walidacji:**
   - Wzór (dokładny w log-skali na godzinowych log-zwrotach kapitału `h`): `log_growth_dd = log(E_end / E_0) + log(1 − max_dd) = log((E_end / E_0) · (1 − max_dd))`. Zero ręcznych stałych, niezmiennicza względem kapitału początkowego, ściśle wrażliwa na wielkość pozycji i ściśle monotoniczna przy stratach.
   - **ES:** `ce_1se + log_growth_dd + es_closes >= 2` (remis → wcześniejszy checkpoint, potem mniejsze `θ`); replay `hlsim` na ES uruchamiany wyłącznie dla checkpointów dopuszczonych przez `ce_1se` (~2,2× szybciej, wynik bit-w-bit identyczny).
   - **Walidacja:** per ziarno chronologiczne złączenie 3 rozłącznych miesięcy walidacyjnych (VIII+IX+X) w jedną 3-miesięczną krzywą godzinową → `log_growth_dd_3m(s)`; wynik próby `Y` = średnia po ocenionych ziarnach (nigdy nie mieszamy różnych ziaren w jednej krzywej).
3. **Drabinka `1 → 2 → 4` bez stałej `near_leader = 0,25`:**
   - 4 świeże ziarna `[110, 111, 112, 113]` (wspólne dla 3 pasm dla bezpośredniej porównywalności).
   - Szczebel 1 → 2 (`s2`): `v1 ≥ mediana(wcześniejsze)` (niedopuszczalne = `−∞`; puste → przechodzi).
   - Szczebel 2 → 3 (`s3, s4`): `średnia(v1, v2) ≥ kwantyl Q` wcześniejszych dopuszczalnych prób z `≥ 2` ziarnami (puste → przechodzi; w pełni niezmiennicze względem skali metryki): mediana `Q = 0,50` w Pasmie 1, **górny kwartyl `Q = 0,75` w Pasmach 2 i 3** (decyzja 2026-12-31 00:52).
   - Ocena równoległa GP (`gp_assess_v10`) skaluje `h_min` logarytmicznie w obrębie pasma `[lo, hi] → [0, 1]`.
4. **Stała reguła Hall of Fame:** utworzono [reports/stage1_hall_of_fame_v3.json](../reports/stage1_hall_of_fame_v3.json) z dopisanymi liderami `meta9` (`t46`, `t29`, `t60`, `t105`; `14` unikalnych wpisów); aktualizacja HoF po każdym ukończonym study Etapu 1 jest odtąd stałą regułą projektu.
5. **Wyniki końcowe wszystkich 3 pasm `meta10` (`3 × 128 = 384` prób, `920` przebiegów ziaren, `0` błędów, 2026-12-30 → 2027-01-02):**
   - **Pasmo 1 (`h_min ∈ [2, 30]`, `Q50`, `124/128` dop., `344` ziarna, `seed_sd=0,120`, `signal_sd=0,074`):**
     - **`b1/t72` (`#1` surowo / `#2` GP):** **`+0,0694`** (`3/4+`, `GP −0,0364`), **`+162,5 $/3m` (`+54,2 $/m`**, VIII `+144` / IX `+31` / X `−12`), **`DD 7,9%`**, ref. **`SQN +0,90`**, `f=3,87, h_min=14, τ=2,33e-2, W=59` (`27,5` tr/m, med. trzymania `12,8 h`, `61% L / 39% S`).
     - `#2` `b1/t90` (`+0,0534`, `+168,5 $/3m`, `DD 9,4%`, `SQN +0,94`, `f=8,21 h=18 W=50`), `#3` `b1/t75` (`+0,0356`, `GP #4`, `DD 8,5%`, `f=4,23 h=11 W=60`); `GP #1` `b1/t86` (`GP −0,0364`, `f=4,16 h=16 W=58`).
   - **Pasmo 2 (`h_min ∈ [31, 120]`, `Q75` `meta10_q75`, `16h 58m`, `118/128` dop., `287` ziaren, `seed_sd=0,135`, `signal_sd=0,055`):**
     - **`b2/t77` (`#1` surowo):** **`−0,0053`** (`2/4+`, `GP #14 −0,0751`), **`+120,0 $/3m` (`+40,0 $/m`**, VIII `+171` / IX `−16` / X `−35`), `DD 10,4%`, ref. `SQN +0,55`, `f=2,30, h_min=118, τ=5,78e-2, W=9`.
     - `#2` `b2/t59` (`−0,0128`, `h=100 W=6`), `#3` `b2/t118` (`−0,0158`, `GP #4`, `+121,8 $/3m`, `h=105 W=19`), `GP #1` `b2/t65` (`−0,0217`, `GP −0,0641`, `f=1,15 h=106 W=9`). Uwaga: TPE w Pasmie 2 skupiło się na `W < 25` (`101` prób vs tylko `9` z `W ≥ 40`).
   - **Pasmo 3 (`h_min ∈ [121, 360]`, `Q75` `meta10_q75`, `16h 47m`, `121/128` dop., `289` ziaren, `seed_sd=0,111`, `signal_sd=0,090` — najwyższe SNR `0,81`):**
     - **`b3/t103` (`#1` surowo / `#3` GP):** **`+0,0482`** (**`4/4` dodatnie ziarna!** `+0,029 / +0,031 / +0,115 / +0,017`, `GP −0,0156`), **`+153,8 $/3m` (`+51,3 $/m`**, **wszystkie 3 mies. dodatnie**: VIII `+126` / IX `+26` / X `+3`), **`DD 9,2%`**, ref. **`SQN +0,76`**, `f=2,41, h_min=220, τ=1,41e-2, W=58` (`32,8` tr/m, med. trzymania `12,2 h`, `64% L / 36% S`).
     - **`b3/t63` (`#2` surowo / `#2` GP):** **`+0,0474`** (`4/4 ≥ 0`, `GP −0,0139`), `+152,5 $/3m`, `DD 9,0%`, `SQN +0,72`, `f=2,12 h=156 τ=4,29e-3 W=54`; `#3` `b3/t125` (`+0,0436`, `DD 8,6%`, `SQN +0,85`, `f=4,39 h=124 W=45`); `GP #1` `b3/t72` (`GP −0,0125`, `f=2,20 h=160 W=56`).
   - Zgodnie ze stałą regułą Hall of Fame liderzy `b1`, `b2`, `b3` zostali dopisani do [reports/stage1_hall_of_fame_v4.json](../reports/stage1_hall_of_fame_v4.json) (`20` unikalnych zestawów).
6. **Test weryfikacyjny `stage1_final_check_3` (2027-01-02, `1h 36m`, Top-3 każdego pasma × 3 świeże ziarna `114–116`, `27/27` dopuszczalnych, `0` błędów):**
   - **Pasmo 1** ([configs/stage1_final_check_3_b1.json](../configs/stage1_final_check_3_b1.json)): **`#1 b1/t90` (`7s +0,0702`, `6/7+`, świeże `+0,0927` `3/3+`, `+61,3 $/m`, `DD 9,0%`, `SQN +0,91`)**, `#2 b1/t72` (`7s +0,0604`, `6/7+`, `sd=0,059`, świeże `+0,0483` `3/3+`, `+53,0 $/m`, `DD 8,4%`), `#3 b1/t75` (`7s +0,0445`, `+49,5 $/m`).
   - **Pasmo 2** ([configs/stage1_final_check_3_b2.json](../configs/stage1_final_check_3_b2.json)): **`#1 b2/t77` (`7s −0,0382`, świeże `−0,0821`, `+29,3 $/m`, `DD 10,8%`)**, `#2 b2/t118` (`7s −0,0404`, `+32,9 $/m`), `#3 b2/t59` (`7s −0,0677`, `0/3+` na świeżych).
   - **Pasmo 3** ([configs/stage1_final_check_3_b3.json](../configs/stage1_final_check_3_b3.json)): **`#1 b3/t103` (`7s +0,0674`, `6/7+`, świeże `+0,0930`, `+55,7 $/m`, `DD 8,4%`, `SQN +0,82`)**, **`#2 b3/t63` (`7s +0,0551`, `7/7+`, `sd=0,045`, świeże `+0,0653` `3/3+`, `+53,3 $/m`, `h=156`)**, `#3 b3/t125` (`7s +0,0049`, `h=124`, `+40,6 $/m`).
   - Zwycięzca `b1/t90` dopisany do [reports/stage1_hall_of_fame_v5.json](../reports/stage1_hall_of_fame_v5.json) (`21` unikalnych zestawów). Wybór docelowej trójki Oracle’ów do wspólnego wielozadaniowego Etapu 2 u użytkownika.

## Na przyszłość

- Sampler oparty na modelu gaussowskim (Optuna `GPSampler`) zamiast TPE — naturalnie uwzględnia szum oceny.
- Docelowo po `meta10`: jedna wspólna wielozadaniowa sieć Etapu 2 na unii cech z Top-3 pasmowych Oracle’ów (3 głowy znormalizowanej CE), przekazująca do PPO bogaty wspólny `latent` pod metryką `log_growth_dd`.
