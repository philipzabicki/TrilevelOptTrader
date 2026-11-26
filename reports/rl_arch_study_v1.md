# Selekcja architektur agenta RL BTC-PERP: imitacja dwóch Oracle'i → PPO (rl_arch_study_v1)

Polecenie użytkownika z 2026-11-25, gałąź `rl/hyperliquid-env`, worktree `TrilevelOptTrader-rl`. Config:
`configs/rl_arch_study_v1.json` (reguły zapisane przed wynikami; jedna jawna poprawka, sekcja 3). Kod:
`src/trilevel_v1/rl/arch_oracle.py`, `arch_models.py`, `arch_imit.py`, `arch_ownstate.py`, `arch_ppo.py`,
`arch_report.py`, rodzina `arch` w `hpo_models.py`; launcher `scripts/run_rl_arch_study.ps1`; testy
`tests/test_rl_arch_study.py` (6 passed). Dane: `data/rl/runs/arch_study_v1/` (worktree). Holdout (od 2026-08-01)
pozostał zamknięty: tabela cech jest obcinana do wierszy developmentu przy wczytaniu, a PPO ocenia wyłącznie bloki
luty / kwiecień / lipiec 2026.

## Odpowiedzi

1. **Które hybrydy pobiły własne uproszczenia?** Dwie, u obu Oracle'i i na obu splitach.
   - `pr_h`: odczyt historii z zapytaniem zależnym od pozycji. Względem obu kontroli Δ AP wynosi +0,005 / +0,002
     (t221 / t68) na S1 oraz +0,006 / +0,025 na S2. To jedyny model z log loss poniżej stałego modelu a priori na S2
     (0,0030 wobec 0,0033). Jego kontrole: uczone zapytanie niezależne od pozycji i pooling. Spadają poniżej
     częstości bazowej, więc w tej rodzinie decyduje to, że stan pozycji steruje odczytem historii.
   - `moe_h`: eksperci TCN / GRU / attention z wagami zależnymi od bieżącego rynku. Δ AP wynosi +0,005…+0,013 na S1
     oraz +0,005 / +0,0025 na S2 względem stałych wag i względem jednego szerszego GRU. Wynik opiera się jednak głównie
     na jednym typie odwrócenia (REV_SL): kilka trafień wysoko w rankingu przy ~20 zdarzeniach. Jest więc kruchy.
   - Pozostałe cztery hybrydy nie odróżniają się od swoich uproszczeń, a ich AP pozostaje na poziomie częstości
     bazowej (~0,0003). Dotyczy to równoległych skal (`ps_h`), mieszanych bloków (`mb_h`), pamięci z uwagą (`ma_h`)
     oraz grup cech × czas (`gt_h`). Różnice są rzędu 1e-5…7e-4 i zmieniają znak między Oracle'ami lub splitami.
   - Uwaga do miar: AP liczy się wyłącznie na odwróceniach. Wejść i wyjść jest w walidacji 0–2 na typ, więc są
     oznaczone jako RARE i nie wchodzą do rankingu. Nawet najlepsze AP (0,005–0,026) oznacza słabą imitację co do minuty.
     Przy argmaxie ważonego rozkładu (S2, ±15 min) `pr_h` nie sygnalizuje żadnego odwrócenia; u t68 daje tylko 70
     fałszywych wejść. `moe_h` trafia 11 z 30 i 8 z 24 odwróceń, ale za cenę 6 274 i 4 049 fałszywych sygnałów.

2. **Czy architektury wysoko w imitacji wypadały lepiej w PPO?** Kolejność w części się przeniosła, wynik netto nie.
   - Etap 1 (3 mln, seed 37, luty / kwiecień): przed s00 znalazły się tylko dwie hybrydy z czoła imitacji, obie w
     kwietniu. `pr_h` osiągnął +5,6 USD przy −5,6 USD s00, a `moe_h` −1,0 USD.
   - Pozostałe modele traciły od 16 do 99 USD ze 100 USDC przy obrotach rzędu 10⁵ USD. Dotyczy to obu kontroli
     prostych, czyli `b_gru` (#3 imitacji na S2) i `moe_single`, oraz `ps_h`. Dotyczy też `ma_h`: model wybrany jako
     przeciętny w imitacji (#14 na S1, #5 na S2) wypadł w PPO najgorzej z hybryd (−90 / −92 USD).
   - Finał (6,02 mln, luty / kwiecień / lipiec × seedy 37 / 38 / 39), różnica do s00:

     | model | średnia | mediana | dodatnie komórki | bez najlepszego bloku | bez najlepszego seedu |
     |---|---|---|---|---|---|
     | `pr_h` | +0,34 USD | +2,33 USD | 7 / 9 | −3,30 USD | −3,28 USD |
     | `moe_h` | −4,69 USD | −0,51 USD | 4 / 9 | −5,64 USD | −10,47 USD |

   - Oba werdykty to nierozstrzygnięte (`unresolved`). Imitacja przewidziała, które dwie architektury nie będą najgorsze.
     Nie dała natomiast powtarzalnej przewagi netto.

3. **Czy któraś architektura powtarzalnie poprawia PnL względem prostego baseline'u i bije FLAT?** Nie.
   - `pr_h` jest najbliżej: w 7 z 9 komórek ma wynik ≥ s00. Przewaga znika jednak po pominięciu kwietnia albo seeda 37.
   - Względem FLAT wszystkie trzy modele są ujemne we wszystkich ujęciach (werdykt `negative`):

     | model | średnio względem FLAT | dodatnie komórki |
     |---|---|---|
     | s00 | −6,8 USD | 1 / 9 |
     | `pr_h` | −6,5 USD | 3 / 9 |
     | `moe_h` | −11,5 USD | 3 / 9 |

   - Co zawiodło, w kolejności:
     - **Jakość imitacji.** Odwrócenia Oracle'a co do minuty są prawie nieprzewidywalne z 354 cech: AP ≈ częstości
       bazowej u 20 z 24 architektur. Model a priori ma lepszy log loss niż wszystkie modele poza `pr_h` na S2.
       Zgodność pozycji przy własnych decyzjach wynosi 0,32–0,49 przy ~0,5 dla losowego long / short.
     - **Transfer do PPO.** Przewaga imitacyjna `pr_h` i `moe_h` przełożyła się na ograniczenie strat względem innych
       sieci W64, ale nie na zysk. Obie hybrydy handlują zwykle 10–100× więcej niż s00 i płacą 4–35 USD opłat na blok.
     - **Powtarzalność.** Rozrzut między seedami tego samego modelu (np. s00 luty: −41,9 / −7,8 / −5,5 USD) jest
       tego samego rzędu co różnice między architekturami.

**Rzeczywisty koszt.**

| etap | składnik | czas na zegarze | uwagi |
|---|---|---|---|
| Oracle | ponowne rozwiązania | ~1 min | 2 weryfikacje pełnego developmentu + 8 partycji |
| Imitacja | przesiew S1 (24 konfiguracje) | 43 min | 2 322 s czystego treningu |
| Imitacja | S2 (15) + replay własnych pozycji (7) | 17 min | 739 s + 226 s |
| PPO | etap 1 (14 przebiegów) | 3 h 17 min | dwa procesy |
| PPO | finał (27 przebiegów, 21 nowych lub wznowionych) | 8 h 07 min | dwa procesy |

PPO łącznie: 37 827 s treningu i 27 297 s ocen (sumy procesów). Szczyt VRAM: imitacja ≤ 5,6 GB (`moe_h` przy
ewaluacji), PPO ≤ 2,8 GB na proces. Trening hybrydy W64 na 6 mln trwał 1 200–2 300 s, s00 150–225 s.

## 1. Nauczyciele, etykiety i granice solve'ów

| | t221 | t68 |
|---|---|---|
| teacher_id (v4) | `xo_c4446075a637f0be` | `xo_70c903222137085f` |
| f / h_min / τ / W | 0,54451 / 174 / 0,004478 / 52 | 0,44567 / 132 / 0,004481 / 49 |
| ścieżka v4 (pełny development 2025-03-22 10:48 → 2026-08-01) | K 270, EXACT, 270 transakcji, 285 zmian strony | K 221, EXACT, 221 transakcji, 233 zmiany |

- **Znaczenie eksportu v4 (`fold0/labels`).** Plik zawiera miękkie etykiety pozycji q_flat / q_long / q_short
  (joint forward–backward, ±W, τ) oraz `source_class`. `source_class` to strona twardej ścieżki *po* decyzji:
  side[t + 1], czyli pozycja po fillu na otwarciu minuty t + 1. Decyzja w wierszu t korzysta z wiersza cech t,
  dostępnego na koniec minuty t (tak jak Student v4).
- **Wyrównanie.** Akcję wyprowadziłem z przejścia side[t] → side[t + 1]. Sprawdzenie na zapisanej trajektorii objęło
  trzy rzeczy, a wszystkie wyniki zapisano w `oracle.json` (`verify_full`):
  - solver z worktree odtwarza zapisaną ścieżkę transakcja w transakcję (te same wejścia, wyjścia i strony, ten sam
    cel);
  - `source_class` = side[t + 1] dla 715 031 wierszy, a `decision_ns` = początek minuty t;
  - każda zmiana strony wypada na otwarciu transakcji.
- **Granice solve'ów.** Ścieżka v4 obejmuje cały development, więc wcześniejsze etykiety zależą od późniejszych cen.
  Partycji zgodnych ze splitami nie było, dlatego policzyłem je ponownie. Użyłem tego samego solvera
  (`extopt.teacher.fold_references`: dokładne optimum mtm_v2 dla (K = ⌊f·D⌋ zakresu, h_min), start z FLAT, kontrola
  replayem) i tych samych parametrów. Zakresy:
  - trening: od początku historii do końca treningu splitu;
  - walidacja: osobno od FLAT na początku walidacji.

  Wszystkie partycje mają status EXACT:

  | partycja | t221: K / transakcje / zmiany | t68: K / transakcje / zmiany |
  |---|---|---|
  | S1 trening (→ 2026-01-01) | 154 / 154 / 162 | 126 / 126 / 137 |
  | S1 walidacja (01-01 → 04-01) | 49 / 49 / 52 | 40 / 40 / 42 |
  | S2 trening (→ 06-02) | 237 / 237 / 253 | 194 / 194 / 203 |
  | S2 walidacja (06-02 → 08-01) | 32 / 32 / 34 | 26 / 26 / 28 |

  Etykiety treningu nie znają cen walidacji, a etykiety walidacji nie znają cen sprzed walidacji ani po niej.
  Wiersze wewnętrzne (wybór checkpointu) pochodzą ze ścieżki treningowej. Miękkie q z v4 nie były używane: celem
  jest twarda akcja Oracle'a.
- **Przestrzeń akcji Oracle'a.** Pozycja ∈ {FLAT, LONG, SHORT}, jednostkowa, bez dźwigni i SL / TP. Akcje to KEEP,
  OPEN_LONG / OPEN_SHORT, CLOSE_LONG / CLOSE_SHORT, REV_LS / REV_SL. Głowica przewiduje stronę po decyzji. Oba
  Oracle'e prawie zawsze są w pozycji (FLAT 0,4–9,5% minut), a 85–95% zmian to odwrócenia.
- **Stan nauczyciela w głowicy.** Strona sprzed decyzji (znak `pos_notional_rel`) oraz `entry_bps_vs_mark` / 100
  (cena wejścia ścieżki względem close minuty t). Obie wielkości są przyczynowe i dostępne agentowi PPO. Wielkość
  pozycji Oracle'a (kapitał rośnie do ~3·10¹⁰) i jego budżet K nie są polami agenta, więc ich nie podawano.
- **Na jakich danych wybrano cechy.** Kolumny t221 i t68 to generatory wybrane w v4 na wierszach do 2026-06-02.
  Selekcja korzystała z etykiet ścieżki pełnego developmentu, a te zależą od cen do 2026-08-01. Walidacja S1
  (styczeń–marzec) leży więc wewnątrz danych selekcji cech (in-sample względem wyboru cech). Walidacja S2
  (czerwiec–lipiec) jest po wierszach selekcji, ale etykiety użyte w selekcji znały ceny z tego okresu. Bloki PPO
  luty / kwiecień leżą w danych selekcji, lipiec za nimi. Wnioski dotyczą więc developmentu przy cechach wybranych
  na tym samym developmencie.

## 2. Wspólny zbiór, splity, okno

- **Splity** ustalone przed rankingami, UTC, koniec wyłączny. Wiersze nadzorowane zaczynają się od końca rozgrzewki,
  2025-04-21 10:48.

  | split | fit | wybór checkpointu | walidacja |
  |---|---|---|---|
  | S1 | 2025-04-21 10:48 → 2025-12-02 | 2025-12-02 → 2026-01-01 | 2026-01-01 → 04-01 |
  | S2 | → 2026-05-03 | 2026-05-03 → 06-02 | 2026-06-02 → 08-01 |

  Skaler (mediana + średnia / odchylenie, jak w PPO) i wagi klas dopasowano na wierszach fit danego splitu.
- **Luki.** Jedyne prawdziwe luki w tabeli to minuty naprawione Monte Carlo: 333 minuty w 97 odcinkach, najdłuższy
  42 min. Braki w kolumnach RP `*_center_dist` oznaczają brak poziomu i są imputowane jak w PPO. Reguła resetu:
  minuta wypada dla wszystkich modeli, gdy jej okno 64 minut zawiera minutę naprawioną.
- **Kontekst.** Odsetek minut developmentu z pełnym kontekstem bez luki: 16 min → 99,8%, 64 → 99,3%, 128 → 98,7%,
  256 → 97,5%, 1024 → 90,2%. Zostało okno 64 minut, wspólne dla wszystkich modeli sekwencyjnych. MLP czytają bieżącą
  minutę, ale na tym samym zbiorze minut.
- **Liczności.** S1: fit 320 583 minut, wybór checkpointu 43 068, walidacja 128 944. S2: odpowiednio 538 350,
  43 003, 85 875. Odwrócenia na typ w walidacji: S1 22–23 (t221) i 18–19 (t68), S2 15 i 12. Wejścia i wyjścia:
  0–2 na typ, oznaczone jako RARE (< 10 zdarzeń). Pełne liczności: `reports/rl_arch_study_v1/imitation_stats.json`.
- **Trening.** GPU float32 (TF32 wyłączony), seed 37. AdamW 3e-4 z harmonogramem cosinusowym. Budżet 4 000
  aktualizacji × 512, wspólny dla wszystkich: pilot pokazał, że log loss wierszy wewnętrznych rośnie już po
  200–400 aktualizacjach. Strata to CE ważone sqrt-balanced w komórkach (pozycja przed, pozycja po), średnio z obu
  nauczycieli z wagą ½. Checkpoint wybierany jest co 500 aktualizacji według log loss wierszy wewnętrznych po korekcie
  priorów. Prawie wszystkie modele wybrały krok 500, `pr_h` krok 2 000.
- **Reguła decyzji** (ustalona przed oceną): argmax rozkładu z ważonego treningu. Dopasowanie zdarzeń w oknie
  ±15 min dla tego samego typu.

## 3. 24 konfiguracje i wybór do PPO

- **Baseline'y** z dotychczasowego przesiewu PPO: `b_mlp` (W1 2×128 = s00), `b_gru`, `b_tcn`, mały `b_tf`.
- **Mocniejsze kontrole jednorodne** z najlepszych prostych rodzin: `c_mlp_big` (W1 3×256) i `c_tcn_wide` (TCN 192).
- **Rodziny po trzy** zgodnie z tabelą polecenia. Kontrolę o wolnej szerokości dopasowano do liczby parametrów
  hybrydy (encoder, różnica ≤ 3%). Wyjątek: `pr_pool` / `pr_learned` mają odpowiednio 18,6% i 6,3% mniej parametrów,
  bo usunięto im warstwę zapytania. To różnica mechanizmu, zapisana w planie.
- **S5** nie jest zaimplementowany w repo, więc użyto GRU.
- **Reguła wyboru do PPO** zapisana przed wynikami i zastosowana do S1:
  - `pr_h`, `moe_h` i `ps_h` jako hybrydy powyżej mediany u obu Oracle'i;
  - brak specjalisty (żaden model nie był pierwszy u jednego Oracle'a i poniżej mediany u drugiego);
  - `b_gru` jako drugi prosty baseline obok s00;
  - `moe_single` jako kontrola najlepszej hybrydy, na ostatnim miejscu.
- **Poprawka 1** (po rankingu S1, przed S2 i PPO). Z góry wskazany model mechanizmowy (`pr_h`, a zapasowo `moe_h`)
  okazał się mocny, więc reguła nie dawała modelu z przeciętną imitacją. Wziąłem hybrydę o randze najbliższej
  medianie, czyli `ma_h` (#14). Lista PPO: s00, `b_gru`, `moe_h`, `pr_h`, `ps_h`, `ma_h`, `moe_single`.
- **S2** (15 przebiegów od zera: kandydaci i ich kontrole) potwierdził kolejność `pr_h` > `moe_h` i pozycje
  hybryd względem mediany. Lista się nie zmieniła.

## 4. PPO

- **Ustawienie.** Środowisko, nagroda ΔE (USDC), wykonanie hyb + replay_depth (central), akcje taker SL / TP,
  harmonogram low-discrepancy, bf16, ustawienia PPO s00 i ocena ciągłym rachunkiem pochodzą z
  `rl_window_hpo_v2` (FLAT = 0). Architektury startują od losowych wag i zachowują encoder oraz fuzję ze stanem.
  W PPO stanem jest LayerNorm(rachunek, 24 pola), a wyjście trafia do aktualnych głowic. Baseline s00 przeliczono
  w tym samym potoku: wyniki przy 49 iteracjach (luty / kwiecień, seed 37) są równe zapisanym bit w bit.
- **Krzywe przed progami.** Ranking przy ≤ 25 mln w `reward_scale_v1` koreluje z końcowym na poziomie 0,03–0,49.
  s00 przy 3 → 6 mln zmienia znak między seedami. Dlatego pierwszy etap dostał 3 mln dla wszystkich modeli, a punkty
  0,74 / 1,54 mln zapisano jako krzywą bez odsiewu.
- **Awans** według reguły z configu: średnia sparowana Δ względem s00 przy 49 iteracjach. Hybryda z Δ ≤ 0 w obu
  blokach zarówno przy 25, jak i 49 iteracjach odpada. Odpadły `ps_h` i `ma_h`; finaliści to `pr_h` i `moe_h`.
- **Parowanie.** Te same harmonogramy fragmentów i startów epizodów (seed), te same segmenty oceny, ciągły rachunek
  od 100 USDC, te same koszty i deterministyczny wybór akcji.

## 5. Tabele

#### S1

| # | konfiguracja | rola | wynik | AP t221 (#) | AP t68 (#) | REV_LS / REV_SL t221 | REV_LS / REV_SL t68 | log loss | krok | param. enc. | trening s | VRAM GB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | moe_h | hybrid | 0.01008 | 0.00601 (1) | 0.01416 (1) | 0.0003 / 0.0117 | 0.0003 / 0.0280 | 0.0392 | 500 | 196,615 | 56 | 5.62 |
| 2 | pr_h | hybrid | 0.00367 | 0.00494 (2) | 0.00239 (2) | 0.0030 / 0.0069 | 0.0023 / 0.0024 | 0.0079 | 2000 | 268,160 | 61 | 1.47 |
| 3 | ps_fixed | control | 0.00089 | 0.00137 (3) | 0.00042 (7) | 0.0004 / 0.0023 | 0.0003 / 0.0005 | 0.0485 | 500 | 374,656 | 26 | 1.37 |
| 4 | moe_single | control | 0.00071 | 0.00090 (4) | 0.00053 (4) | 0.0005 / 0.0013 | 0.0004 / 0.0006 | 0.0265 | 500 | 194,960 | 45 | 2.58 |
| 5 | moe_fixed | control | 0.00064 | 0.00076 (5) | 0.00052 (5) | 0.0003 / 0.0012 | 0.0003 / 0.0007 | 0.0574 | 500 | 184,451 | 55 | 1.82 |
| 6 | ps_h | hybrid | 0.00061 | 0.00068 (7) | 0.00054 (3) | 0.0004 / 0.0009 | 0.0004 / 0.0007 | 0.0337 | 500 | 407,680 | 28 | 3.51 |
| 7 | b_gru | baseline | 0.00056 | 0.00069 (6) | 0.00042 (6) | 0.0004 / 0.0010 | 0.0003 / 0.0005 | 0.0226 | 500 | 144,512 | 28 | 2.42 |
| 8 | b_tf | baseline | 0.00037 | 0.00042 (8) | 0.00031 (9) | 0.0004 / 0.0005 | 0.0003 / 0.0003 | 0.0249 | 500 | 60,416 | 25 | 1.37 |
| 9 | c_mlp_big | strong_control | 0.00035 | 0.00038 (9) | 0.00032 (8) | 0.0003 / 0.0005 | 0.0003 / 0.0004 | 0.0310 | 500 | 223,172 | 10 | 1.00 |
| 10 | ps_fast | control | 0.00033 | 0.00037 (10) | 0.00029 (10) | 0.0004 / 0.0003 | 0.0003 / 0.0003 | 0.1188 | 500 | 399,000 | 24 | 4.30 |
| 11 | ma_mem | control | 0.00032 | 0.00036 (11) | 0.00028 (12) | 0.0003 / 0.0004 | 0.0003 / 0.0003 | 0.0382 | 500 | 366,880 | 95 | 2.82 |
| 12 | b_tcn | baseline | 0.00031 | 0.00033 (15) | 0.00028 (13) | 0.0003 / 0.0003 | 0.0003 / 0.0002 | 0.1875 | 500 | 341,120 | 64 | 3.98 |
| 13 | b_mlp | baseline | 0.00030 | 0.00032 (17) | 0.00029 (11) | 0.0003 / 0.0004 | 0.0003 / 0.0003 | 0.0257 | 500 | 62,660 | 10 | 1.00 |
| 14 | ma_h | hybrid | 0.00030 | 0.00033 (14) | 0.00027 (14) | 0.0003 / 0.0003 | 0.0003 / 0.0002 | 0.0690 | 500 | 376,960 | 94 | 2.49 |
| 15 | mb_h | hybrid | 0.00030 | 0.00034 (12) | 0.00026 (19) | 0.0003 / 0.0003 | 0.0003 / 0.0002 | 0.0806 | 500 | 409,728 | 95 | 1.60 |
| 16 | mb_noattn | control | 0.00029 | 0.00033 (13) | 0.00026 (17) | 0.0003 / 0.0003 | 0.0003 / 0.0002 | 0.0786 | 500 | 421,464 | 102 | 1.57 |
| 17 | mb_sections | control | 0.00029 | 0.00032 (16) | 0.00026 (16) | 0.0003 / 0.0003 | 0.0003 / 0.0002 | 0.1227 | 500 | 409,728 | 95 | 1.60 |
| 18 | c_tcn_wide | strong_control | 0.00029 | 0.00032 (18) | 0.00026 (15) | 0.0004 / 0.0003 | 0.0003 / 0.0002 | 0.3576 | 500 | 732,864 | 131 | 1.65 |
| 19 | gt_time | control | 0.00028 | 0.00031 (19) | 0.00025 (20) | 0.0003 / 0.0003 | 0.0002 / 0.0003 | 0.0252 | 500 | 293,632 | 604 | 2.58 |
| 20 | ma_end | control | 0.00027 | 0.00028 (21) | 0.00026 (18) | 0.0003 / 0.0003 | 0.0003 / 0.0002 | 0.0788 | 500 | 376,960 | 94 | 2.49 |
| 21 | gt_h | hybrid | 0.00027 | 0.00029 (20) | 0.00024 (22) | 0.0003 / 0.0003 | 0.0002 / 0.0002 | 0.0260 | 500 | 293,632 | 449 | 2.44 |
| 22 | gt_comp | control | 0.00026 | 0.00028 (22) | 0.00024 (21) | 0.0003 / 0.0003 | 0.0003 / 0.0002 | 0.0481 | 500 | 290,752 | 31 | 1.19 |
| 23 | pr_learned | control | 0.00020 | 0.00023 (23) | 0.00018 (23) | 0.0002 / 0.0002 | 0.0002 / 0.0002 | 0.0446 | 500 | 251,392 | 60 | 1.47 |
| 24 | pr_pool | control | 0.00020 | 0.00022 (24) | 0.00018 (24) | 0.0002 / 0.0002 | 0.0002 / 0.0002 | 0.0404 | 500 | 218,240 | 38 | 1.47 |

Częstość bazowa (AP stałego wyniku) w walidacji S1: t221 REV_LS 0.00040, REV_SL 0.00032; t68 REV_LS 0.00032, REV_SL 0.00026. Log loss stałego modelu a priori (częstości wierszy fit per pozycja): 0.0033.

| rodzina | hybryda | kontrola | Δ AP t221 | Δ AP t68 |
|---|---|---|---|---|
| parallel_scales | ps_h | ps_fixed | -0.00069 | +0.00013 |
| parallel_scales | ps_h | ps_fast | +0.00031 | +0.00025 |
| mixed_blocks | mb_h | mb_sections | +0.00002 | -0.00000 |
| mixed_blocks | mb_h | mb_noattn | +0.00001 | -0.00000 |
| mem_attn | ma_h | ma_end | +0.00005 | +0.00002 |
| mem_attn | ma_h | ma_mem | -0.00003 | -0.00001 |
| group_time | gt_h | gt_time | -0.00002 | -0.00001 |
| group_time | gt_h | gt_comp | +0.00001 | -0.00001 |
| position_read | pr_h | pr_learned | +0.00472 | +0.00221 |
| position_read | pr_h | pr_pool | +0.00472 | +0.00222 |
| experts | moe_h | moe_fixed | +0.00525 | +0.01364 |
| experts | moe_h | moe_single | +0.00511 | +0.01363 |

#### S2

| # | konfiguracja | rola | wynik | AP t221 (#) | AP t68 (#) | REV_LS / REV_SL t221 | REV_LS / REV_SL t68 | log loss | krok | param. enc. | trening s | VRAM GB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | pr_h | hybrid | 0.01609 | 0.00654 (1) | 0.02563 (1) | 0.0026 / 0.0105 | 0.0023 / 0.0490 | 0.0030 | 2000 | 268,160 | 61 | 1.49 |
| 2 | moe_h | hybrid | 0.00434 | 0.00553 (2) | 0.00315 (2) | 0.0108 / 0.0003 | 0.0061 / 0.0002 | 0.0302 | 500 | 196,615 | 56 | 5.63 |
| 3 | b_gru | baseline | 0.00112 | 0.00155 (3) | 0.00069 (5) | 0.0023 / 0.0008 | 0.0011 / 0.0003 | 0.0237 | 500 | 144,512 | 28 | 2.43 |
| 4 | ps_fixed | control | 0.00095 | 0.00096 (6) | 0.00095 (3) | 0.0016 / 0.0003 | 0.0017 / 0.0002 | 0.0358 | 500 | 374,656 | 27 | 1.38 |
| 5 | ma_h | hybrid | 0.00090 | 0.00098 (5) | 0.00082 (4) | 0.0015 / 0.0005 | 0.0010 / 0.0006 | 0.0252 | 500 | 376,960 | 95 | 2.50 |
| 6 | ps_h | hybrid | 0.00084 | 0.00107 (4) | 0.00061 (7) | 0.0006 / 0.0015 | 0.0005 / 0.0008 | 0.0393 | 1000 | 407,680 | 28 | 3.53 |
| 7 | moe_fixed | control | 0.00079 | 0.00089 (8) | 0.00069 (6) | 0.0013 / 0.0004 | 0.0008 / 0.0006 | 0.0289 | 500 | 184,451 | 54 | 1.84 |
| 8 | moe_single | control | 0.00073 | 0.00089 (7) | 0.00057 (9) | 0.0011 / 0.0006 | 0.0008 / 0.0003 | 0.0247 | 500 | 194,960 | 44 | 2.59 |
| 9 | ma_mem | control | 0.00067 | 0.00077 (9) | 0.00056 (10) | 0.0010 / 0.0006 | 0.0006 / 0.0005 | 0.0287 | 500 | 366,880 | 96 | 2.83 |
| 10 | ma_end | control | 0.00059 | 0.00060 (10) | 0.00057 (8) | 0.0007 / 0.0005 | 0.0005 / 0.0007 | 0.0269 | 500 | 376,960 | 95 | 2.50 |
| 11 | b_tf | baseline | 0.00045 | 0.00055 (12) | 0.00036 (11) | 0.0007 / 0.0003 | 0.0005 / 0.0002 | 0.0275 | 500 | 60,416 | 25 | 1.39 |
| 12 | b_mlp | baseline | 0.00045 | 0.00058 (11) | 0.00031 (13) | 0.0008 / 0.0003 | 0.0004 / 0.0002 | 0.0267 | 500 | 62,660 | 9 | 1.02 |
| 13 | ps_fast | control | 0.00033 | 0.00034 (13) | 0.00031 (12) | 0.0003 / 0.0004 | 0.0003 / 0.0004 | 0.0379 | 1000 | 399,000 | 24 | 4.32 |
| 14 | pr_learned | control | 0.00020 | 0.00022 (15) | 0.00018 (14) | 0.0002 / 0.0002 | 0.0002 / 0.0002 | 0.0222 | 500 | 251,392 | 60 | 1.48 |
| 15 | pr_pool | control | 0.00020 | 0.00022 (14) | 0.00018 (15) | 0.0003 / 0.0002 | 0.0002 / 0.0002 | 0.0277 | 500 | 218,240 | 38 | 1.48 |

Częstość bazowa (AP stałego wyniku) w walidacji S2: t221 REV_LS 0.00036, REV_SL 0.00035; t68 REV_LS 0.00029, REV_SL 0.00028. Log loss stałego modelu a priori (częstości wierszy fit per pozycja): 0.0033.

| rodzina | hybryda | kontrola | Δ AP t221 | Δ AP t68 |
|---|---|---|---|---|
| parallel_scales | ps_h | ps_fixed | +0.00011 | -0.00033 |
| parallel_scales | ps_h | ps_fast | +0.00072 | +0.00030 |
| mem_attn | ma_h | ma_end | +0.00038 | +0.00024 |
| mem_attn | ma_h | ma_mem | +0.00021 | +0.00025 |
| position_read | pr_h | pr_learned | +0.00632 | +0.02545 |
| position_read | pr_h | pr_pool | +0.00632 | +0.02546 |
| experts | moe_h | moe_fixed | +0.00464 | +0.00246 |
| experts | moe_h | moe_single | +0.00464 | +0.00257 |

#### Trafienia / pominięcia / fałszywe sygnały (S2, stan nauczyciela, ±15 min, argmax ważonego rozkładu)

| model | Oracle | wejścia z/t/p/f | wyjścia z/t/p/f | odwrócenia z/t/p/f |
|---|---|---|---|---|
| b_mlp | t221 | 2/1/1/668 | 2/0/2/0 | 30/0/30/658 |
| b_mlp | t68 | 2/1/1/1368 | 2/0/2/0 | 24/0/24/454 |
| b_gru | t221 | 2/1/1/667 | 2/0/2/20 | 30/5/25/1095 |
| b_gru | t68 | 2/1/1/1371 | 2/0/2/0 | 24/0/24/428 |
| moe_h | t221 | 2/1/1/667 | 2/0/2/59 | 30/11/19/6274 |
| moe_h | t68 | 2/1/1/1371 | 2/0/2/11 | 24/8/16/4049 |
| pr_h | t221 | 2/0/2/0 | 2/0/2/0 | 30/0/30/0 |
| pr_h | t68 | 2/0/2/70 | 2/0/2/0 | 24/0/24/0 |
| ps_h | t221 | 2/1/1/667 | 2/0/2/29 | 30/1/29/20 |
| ps_h | t68 | 2/1/1/1368 | 2/0/2/0 | 24/0/24/4 |
| ma_h | t221 | 2/1/1/667 | 2/0/2/0 | 30/7/23/3205 |
| ma_h | t68 | 2/1/1/1354 | 2/0/2/45 | 24/4/20/1122 |
| moe_single | t221 | 2/1/1/667 | 2/0/2/45 | 30/4/26/1714 |
| moe_single | t68 | 2/1/1/1372 | 2/0/2/0 | 24/0/24/366 |

(z = zdarzenia Oracle'a, t = trafione, p = pominięte, f = fałszywe sygnały)

#### Replay na własnych pozycjach (S2 walidacja)

| model | Oracle | zgodność pozycji | zmiany własne | zmiany Oracle'a | zmiany przy stanie nauczyciela | trafienia własne | trafienia przy stanie nauczyciela |
|---|---|---|---|---|---|---|---|
| b_mlp | t221 | 0.489 | 14 | 34 | 1341 | 0 | 1 |
| b_mlp | t68 | 0.459 | 24 | 28 | 1832 | 1 | 1 |
| b_gru | t221 | 0.489 | 54 | 34 | 1825 | 0 | 6 |
| b_gru | t68 | 0.471 | 32 | 28 | 1806 | 1 | 1 |
| moe_h | t221 | 0.411 | 111 | 34 | 7104 | 1 | 12 |
| moe_h | t68 | 0.402 | 101 | 28 | 5470 | 1 | 9 |
| pr_h | t221 | 0.410 | 18 | 34 | 0 | 0 | 0 |
| pr_h | t68 | 0.322 | 30 | 28 | 70 | 0 | 0 |
| ps_h | t221 | 0.389 | 70 | 34 | 733 | 1 | 2 |
| ps_h | t68 | 0.371 | 57 | 28 | 1382 | 0 | 1 |
| ma_h | t221 | 0.392 | 91 | 34 | 3929 | 2 | 8 |
| ma_h | t68 | 0.389 | 81 | 28 | 2532 | 2 | 5 |
| moe_single | t221 | 0.482 | 118 | 34 | 2464 | 1 | 5 |
| moe_single | t68 | 0.470 | 92 | 28 | 1744 | 2 | 1 |

#### PPO etap 1 (seed 37, 3,01 mln; krzywa 0,74 / 1,54 / 3,01 mln)

| model | blok | wynik dzienny 12 / 25 / 49 | PnL USD 49 | − s00 USD 49 | obrót USD 49 | opłaty USD 49 | trening s | VRAM GB |
|---|---|---|---|---|---|---|---|---|
| s00 | feb | +0.0004 / -0.0184 / +0.0041 | +12.1 | +0.0 | 4,846 | 2.2 | 151 | 1.19 |
| s00 | apr | -0.0000 / -0.0008 / -0.0019 | -5.6 | +0.0 | 129 | 0.1 | 154 | 1.19 |
| b_gru | feb | -0.1645 / -0.1645 / -0.1645 | -99.0 | -111.1 | 262,740 | 118.2 | 484 | 1.74 |
| b_gru | apr | -0.1459 / -0.0772 / -0.0163 | -38.7 | -33.1 | 106,428 | 47.9 | 485 | 1.74 |
| moe_h | feb | -0.1040 / -0.0386 / -0.1645 | -99.2 | -111.4 | 57,016 | 25.7 | 1448 | 2.76 |
| moe_h | apr | -0.0180 / -0.0056 / -0.0003 | -1.0 | +4.5 | 35,998 | 16.2 | 2055 | 2.76 |
| pr_h | feb | -0.1108 / -0.0620 / -0.0127 | -30.0 | -42.1 | 33,957 | 15.3 | 1250 | 2.57 |
| pr_h | apr | -0.0812 / -0.0039 / +0.0018 | +5.6 | +11.1 | 12,286 | 5.5 | 1641 | 2.57 |
| ps_h | feb | -0.1645 / -0.1481 / -0.0500 | -75.3 | -87.4 | 125,340 | 56.4 | 665 | 1.36 |
| ps_h | apr | -0.1289 / -0.0288 / -0.0080 | -21.2 | -15.7 | 50,951 | 22.9 | 850 | 1.36 |
| ma_h | feb | -0.1645 / -0.1645 / -0.0823 | -90.0 | -102.1 | 181,587 | 81.7 | 1039 | 1.94 |
| ma_h | apr | -0.1535 / -0.1299 / -0.0831 | -91.7 | -86.2 | 193,971 | 87.3 | 920 | 1.94 |
| moe_single | feb | -0.1645 / -0.1645 / -0.0823 | -90.0 | -102.1 | 233,236 | 105.0 | 635 | 1.80 |
| moe_single | apr | -0.0230 / -0.0234 / -0.0059 | -16.1 | -10.6 | 56,839 | 25.6 | 393 | 1.80 |

#### PPO finał, 6,02 mln (wiersz = blok × seed)

| model | blok | seed | PnL USD | − s00 USD | wynik dzienny | transakcje | obrót USD | opłaty USD | wyczerpany | trening s | VRAM GB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| s00 | feb | 37 | -41.9 | +0.0 | -0.01942 | 444 | 70,478 | 31.7 | nie | 151 | 1.19 |
| s00 | feb | 38 | -7.8 | +0.0 | -0.00289 | 45 | 2,521 | 1.1 | nie | 225 | 2.32 |
| s00 | feb | 39 | -5.5 | +0.0 | -0.00202 | 141 | 7,007 | 3.2 | nie | 148 | 2.32 |
| s00 | apr | 37 | -4.1 | +0.0 | -0.00141 | 5 | 299 | 0.1 | nie | 154 | 1.19 |
| s00 | apr | 38 | -2.5 | +0.0 | -0.00084 | 11 | 277 | 0.1 | nie | 158 | 2.32 |
| s00 | apr | 39 | -1.9 | +0.0 | -0.00064 | 5 | 190 | 0.1 | nie | 153 | 2.32 |
| s00 | jul | 37 | -2.7 | +0.0 | -0.00091 | 12 | 549 | 0.2 | nie | 199 | 2.32 |
| s00 | jul | 38 | -1.8 | +0.0 | -0.00059 | 4 | 125 | 0.1 | nie | 161 | 2.32 |
| s00 | jul | 39 | +6.9 | +0.0 | +0.00222 | 12 | 428 | 0.2 | nie | 220 | 2.32 |
| pr_h | feb | 37 | -32.5 | +9.4 | -0.01404 | 465 | 38,817 | 17.5 | nie | 1250 | 2.57 |
| pr_h | feb | 38 | -31.9 | -24.1 | -0.01374 | 383 | 30,718 | 13.8 | nie | 1638 | 2.57 |
| pr_h | feb | 39 | -3.2 | +2.3 | -0.00115 | 114 | 11,036 | 5.0 | nie | 1211 | 2.57 |
| pr_h | apr | 37 | +5.4 | +9.5 | +0.00174 | 115 | 11,377 | 5.1 | nie | 1641 | 2.57 |
| pr_h | apr | 38 | +10.1 | +12.6 | +0.00320 | 159 | 17,071 | 7.7 | nie | 1608 | 2.57 |
| pr_h | apr | 39 | -1.1 | +0.8 | -0.00037 | 253 | 25,584 | 11.5 | nie | 1318 | 2.57 |
| pr_h | jul | 37 | +1.1 | +3.8 | +0.00033 | 152 | 15,436 | 6.9 | nie | 1556 | 2.57 |
| pr_h | jul | 38 | -0.7 | +1.1 | -0.00030 | 186 | 18,545 | 8.3 | nie | 1840 | 2.57 |
| pr_h | jul | 39 | -5.4 | -12.3 | -0.00187 | 195 | 18,085 | 8.1 | nie | 1328 | 2.57 |
| moe_h | feb | 37 | -28.4 | +13.5 | -0.01195 | 1293 | 78,647 | 35.4 | nie | 1448 | 2.76 |
| moe_h | feb | 38 | +4.8 | +12.6 | +0.00168 | 488 | 43,523 | 19.6 | nie | 2236 | 2.75 |
| moe_h | feb | 39 | -40.0 | -34.5 | -0.01821 | 986 | 64,203 | 28.9 | nie | 1777 | 2.76 |
| moe_h | apr | 37 | -4.7 | -0.5 | -0.00159 | 395 | 37,908 | 17.1 | nie | 2055 | 2.76 |
| moe_h | apr | 38 | -26.5 | -24.0 | -0.01026 | 322 | 27,595 | 12.4 | nie | 2296 | 2.75 |
| moe_h | apr | 39 | -1.1 | +0.8 | -0.00037 | 721 | 35,207 | 15.8 | nie | 1791 | 2.75 |
| moe_h | jul | 37 | +4.9 | +7.6 | +0.00157 | 91 | 8,608 | 3.9 | nie | 2122 | 2.75 |
| moe_h | jul | 38 | -14.6 | -12.9 | -0.00511 | 197 | 18,455 | 8.3 | nie | 2303 | 2.75 |
| moe_h | jul | 39 | +2.0 | -4.8 | +0.00059 | 141 | 13,425 | 6.0 | nie | 1370 | 2.75 |

| model | miara | średnia | mediana | dodatnie / 9 | bez najlepszego bloku | bez najlepszego seedu | werdykt |
|---|---|---|---|---|---|---|---|
| s00 | − FLAT, USD | -6.81 | -2.68 | 1 | -10.62 (jul) | -10.13 (39) | negative |
| s00 | − FLAT, wynik dzienny | -0.00295 | -0.00091 | 1 | -0.00454 (jul) | -0.00434 (39) | negative |
| pr_h | − s00, USD | +0.34 | +2.33 | 7 | -3.30 (apr) | -3.28 (37) | unresolved |
| pr_h | − FLAT, USD | -6.47 | -1.09 | 3 | -12.10 (apr) | -8.09 (39) | negative |
| pr_h | − s00, wynik dzienny | +0.00003 | +0.00087 | 7 | -0.00119 (apr) | -0.00158 (37) | unresolved |
| pr_h | − FLAT, wynik dzienny | -0.00291 | -0.00037 | 3 | -0.00513 (apr) | -0.00380 (39) | negative |
| moe_h | − s00, USD | -4.69 | -0.51 | 4 | -5.64 (feb) | -10.47 (37) | unresolved |
| moe_h | − FLAT, USD | -11.50 | -4.66 | 3 | -15.97 (jul) | -12.56 (37) | negative |
| moe_h | − s00, wynik dzienny | -0.00191 | -0.00018 | 4 | -0.00225 (jul) | -0.00449 (37) | unresolved |
| moe_h | − FLAT, wynik dzienny | -0.00485 | -0.00159 | 3 | -0.00678 (jul) | -0.00528 (37) | negative |

#### PPO finał, 3,01 mln (wiersz = blok × seed)

| model | blok | seed | PnL USD | − s00 USD | wynik dzienny | transakcje | obrót USD | opłaty USD | wyczerpany | trening s | VRAM GB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| s00 | feb | 37 | +12.1 | +0.0 | +0.00409 | 57 | 4,846 | 2.2 | nie | 151 | 1.19 |
| s00 | feb | 38 | -71.5 | +0.0 | -0.04481 | 906 | 53,842 | 24.2 | nie | 225 | 2.32 |
| s00 | feb | 39 | -9.0 | +0.0 | -0.00337 | 69 | 3,802 | 1.7 | nie | 148 | 2.32 |
| s00 | apr | 37 | -5.6 | +0.0 | -0.00191 | 3 | 129 | 0.1 | nie | 154 | 1.19 |
| s00 | apr | 38 | -0.4 | +0.0 | -0.00015 | 67 | 1,994 | 0.9 | nie | 158 | 2.32 |
| s00 | apr | 39 | -1.5 | +0.0 | -0.00052 | 8 | 256 | 0.1 | nie | 153 | 2.32 |
| s00 | jul | 37 | -2.5 | +0.0 | -0.00088 | 28 | 1,216 | 0.5 | nie | 199 | 2.32 |
| s00 | jul | 38 | -1.9 | +0.0 | -0.00063 | 2 | 50 | 0.0 | nie | 161 | 2.32 |
| s00 | jul | 39 | +4.2 | +0.0 | +0.00136 | 14 | 776 | 0.3 | nie | 220 | 2.32 |
| pr_h | feb | 37 | -30.0 | -42.1 | -0.01274 | 402 | 33,957 | 15.3 | nie | 1250 | 2.57 |
| pr_h | feb | 38 | -20.3 | +51.1 | -0.00812 | 191 | 16,168 | 7.3 | nie | 1638 | 2.57 |
| pr_h | feb | 39 | -52.1 | -43.1 | -0.02626 | 1215 | 83,196 | 37.4 | nie | 1211 | 2.57 |
| pr_h | apr | 37 | +5.6 | +11.1 | +0.00181 | 119 | 12,286 | 5.5 | nie | 1641 | 2.57 |
| pr_h | apr | 38 | +2.8 | +3.3 | +0.00093 | 189 | 20,041 | 9.0 | nie | 1608 | 2.57 |
| pr_h | apr | 39 | -5.7 | -4.2 | -0.00196 | 407 | 39,969 | 18.0 | nie | 1318 | 2.57 |
| pr_h | jul | 37 | +1.3 | +3.8 | +0.00035 | 156 | 16,054 | 7.2 | nie | 1556 | 2.57 |
| pr_h | jul | 38 | -12.6 | -10.8 | -0.00454 | 461 | 40,844 | 18.4 | nie | 1840 | 2.57 |
| pr_h | jul | 39 | -14.0 | -18.2 | -0.00483 | 276 | 26,001 | 11.7 | nie | 1328 | 2.57 |
| moe_h | feb | 37 | -99.2 | -111.4 | -0.16447 | 1026 | 57,016 | 25.7 | tak | 1448 | 2.76 |
| moe_h | feb | 38 | -44.2 | +27.3 | -0.02081 | 1105 | 74,848 | 33.7 | nie | 2236 | 2.75 |
| moe_h | feb | 39 | -57.5 | -48.5 | -0.03058 | 2764 | 106,215 | 47.8 | nie | 1777 | 2.76 |
| moe_h | apr | 37 | -1.0 | +4.5 | -0.00034 | 1147 | 35,998 | 16.2 | nie | 2055 | 2.76 |
| moe_h | apr | 38 | -18.4 | -17.9 | -0.00677 | 281 | 15,653 | 7.0 | nie | 2296 | 2.75 |
| moe_h | apr | 39 | -1.5 | +0.1 | -0.00050 | 881 | 31,918 | 14.4 | nie | 1791 | 2.75 |
| moe_h | jul | 37 | -1.8 | +0.6 | -0.00068 | 295 | 26,501 | 11.9 | nie | 2122 | 2.75 |
| moe_h | jul | 38 | -22.1 | -20.2 | -0.00791 | 753 | 29,347 | 13.2 | nie | 2303 | 2.75 |
| moe_h | jul | 39 | -8.8 | -13.0 | -0.00300 | 875 | 57,790 | 26.0 | nie | 1370 | 2.75 |

| model | miara | średnia | mediana | dodatnie / 9 | bez najlepszego bloku | bez najlepszego seedu | werdykt |
|---|---|---|---|---|---|---|---|
| s00 | − FLAT, USD | -8.46 | -1.88 | 2 | -12.65 (jul) | -13.36 (37) | negative |
| s00 | − FLAT, wynik dzienny | -0.00520 | -0.00063 | 2 | -0.00778 (jul) | -0.00802 (37) | negative |
| pr_h | − s00, USD | -5.44 | -4.15 | 4 | -9.87 (apr) | -15.44 (38) | unresolved |
| pr_h | − FLAT, USD | -13.89 | -12.63 | 3 | -21.29 (apr) | -16.98 (37) | negative |
| pr_h | − s00, wynik dzienny | -0.00095 | -0.00144 | 4 | -0.00198 (apr) | -0.00707 (38) | unresolved |
| pr_h | − FLAT, wynik dzienny | -0.00615 | -0.00454 | 3 | -0.00936 (apr) | -0.00746 (37) | negative |
| moe_h | − s00, USD | -19.83 | -12.96 | 4 | -27.52 (apr) | -27.93 (38) | unresolved |
| moe_h | − FLAT, USD | -28.28 | -18.39 | 0 | -38.94 (apr) | -31.12 (39) | negative |
| moe_h | − s00, wynik dzienny | -0.02092 | -0.00436 | 4 | -0.03053 (apr) | -0.03306 (38) | unresolved |
| moe_h | − FLAT, wynik dzienny | -0.02612 | -0.00677 | 0 | -0.03791 (apr) | -0.03350 (39) | negative |
