# Target engineering v2: wspólny rozkład przesunięć zmian, τ = 0,001 i graniczny funding (2026-11-13)

Kontrakt: [docs/target_engineering_soft_position_contract.md](../docs/target_engineering_soft_position_contract.md);
config `configs/target_engineering_soft_position_v1.json` (wersja 2.0, protokół `target_engineering_soft_position_v2`);
kod `src/trilevel_v1/target_eng/` (nowy `joint_shift.py`). Poprzedni etap:
[raport v1](target_engineering_soft_position_20261113.md) (`d55a216`). Dane wyłącznie z developmentu
[2025-03-22 10:48, 2026-08-01). Holdout nie był czytany. Nie było treningu, solvera Oracle'a, tabel Q, regeneracji
nauczycieli ani strojenia τ.

## 1. Status

| Element | Stan |
| --- | --- |
| Gotowość kodu (polityka v2, wspólny rozkład, etykiety, CLI, raport) | **gotowy, przetestowany**: 26 nowych testów + 22 dotychczasowe testy warstwy, strażnik wydajności, separacja Studenta |
| Kompletność eksportu | **COMPLETE dla obu źródeł** (f0.25_h0, funl_h0): wszystkie wiersze [0, L), 0 błędów wyceny, kontrole w tolerancjach |
| Przyszły eksperyment treningowy | **niezatwierdzony**: zakres, budżet i reguły wyboru wymagają osobnego uzgodnienia; nic nie uruchomiono |

Zmiana targetu nie dowodzi poprawy imitacji ani wyniku ekonomicznego.

## 2. Decyzje planistyczne (rejestr)

**τ = 0,001 oraz ±15 minut są naszymi jawnymi decyzjami planistycznymi. τ nie było strojone i nie jest udowodnionym
optimum. Wspólna wartość może później zostać zmieniona po uzgodnieniu z użytkownikiem.**

| Ustawienie | Wartość i pochodzenie |
| --- | --- |
| τ | 0,001 log zmiany wyniku; wspólne dla wszystkich Oracle'ów (`common_fixed`) |
| Pochodzenie τ | decyzja planistyczna użytkownika z 2026-11-13; `tuned: false` (bez HPO i walidacji); nie stała teoretyczna ani optimum |
| Zakres przesunięć | −15…+15 min (robocze założenie planistyczne z etapu v1) |
| Kolizje chmur | wspólny rozkład po uporządkowanych przesunięciach, marginały forward–backward |
| Graniczny funding | niekorzystna kolejność: obciążenie księgowane, wpływ nieprzyznany; przy odwróceniu jedna płatność strony płacącej, według jej q (stara strona przed sizingiem nowej, nowa po swoim sizingu) |

Ten rejestr jest zapisany w configu (`tau`, `planning_decisions`, `approved_methods`), w manifestach eksportu
(`planning_decisions`), w kontrakcie i w AGENTS.md. Rozbieżność configu z zatwierdzonym zapisem blokuje eksport.

## 3. Co zbudowano

- **Polityka `continuous_shift_score_v2`** (hash w manifeście, v1 zachowana). Na granicy transakcji składnik na
  jednostkę wynosi min(−s·F, 0). Sprawdziłem, że diagnostyczny wariant D3 z v1 liczy dokładnie to samo, łącznie z
  kolejnością wobec sizingu nowej pozycji. Nie przeniosłem go do produkcji na podstawie nazwy: zgodność potwierdza
  niezależna symulacja gotówki, która stosuje kolejność jawnie, oraz wzór ręczny dla czterech przypadków odwrócenia.
  Polityka nie ma statusu PENDING.
- **Wspólny rozkład** (`joint_shift`):
  - domeny ±15 tworzone od nowa z danych, bez dawnych ORDER_CONFLICT;
  - czynniki parowe transakcji liczone w O(1) z prefiksów, równolegle po przejściach (Numba `prange`);
  - sekwencyjne przebiegi w przód i wstecz w przestrzeni log z normalizacją warstw;
  - marginały ρ_k oraz minutowe q z marginałów par, wyłącznie sumami nieujemnych składników.
- **Eksport**: `labels.parquet` (wiersz, czas decyzji, minuta etykiety, `in_support`, q FLAT/LONG/SHORT jako float32,
  klasa źródła), `event_marginals.parquet` (ρ, status domeny, lokalny profil warunkowy v2, dG pojedynczego
  przesunięcia), `events.parquet` (diagnostyka zmian) oraz manifest. Tensory par nie są zapisywane, bo da się je
  odtworzyć z klucza.

## 4. Testy (syntetyczne, bez danych developmentu)

Zaliczone wszystkie wymagane kontrole:
- **pełny przegląd**: wszystkie harmonogramy dwóch małych rodzin (5 i 4 zmiany, domeny ±3 / ±4, nakładające się,
  odcinek FLAT, odwrócenie, otwarta pozycja na końcu, cięcie horyzontu, start okna taryfy, settlement co 2 minuty),
  każdy wyceniony niezależną symulacją gotówki. Z, marginały i minutowe q zgadzają się z forward–backward z dokładnością
  ≤ 1e-9;
- ruch wspólny poprawny przy konflikcie pojedynczego ruchu (wejście 108 przy zamrożonym wyjściu 106) dostaje masę;
- przy zamrożonych pozostałych momentach rozkład warunkowy równa się softmaxowi pojedynczych dG/τ v2;
- cztery przypadki odwrócenia × znak fundingu, kolejność q_old / q_new, jedna płatność. Test odróżnia złą kolejność
  i podwójne obciążenie;
- zwykłe wejście i wyjście: obciążenie księgowane, wpływ nieprzyznany; wpływy podczas trzymania zachowane;
- gorsza z dwóch taryf w rezerwie sizingu; niezależność od kapitału; brak parametrów nauczyciela;
- jawne błędy brakującej ceny i fundingu oraz bramka eksportu; brak wycieku za L;
- bitowa zgodność dla porcji 1/2/3/5/100, 1 i 16 wątków oraz powtórzeń;
- pojedyncza zmiana daje dotychczasowy wzór CDF; źródło stale FLAT nie dostaje zdarzeń;
- τ jest jawne i walidowane; config i manifest zapisują τ jako decyzję planistyczną z `tuned = false`.

Wynik: 48 testów warstwy, 69 łącznie z `test_perf_policy` i `test_student_market_only`. Dotychczasowe testy v1
działają z jawnym argumentem polityki.

Pełny zestaw repo w `.venv-nn`: 501 zaliczonych, 5 pominiętych, 11 niezaliczonych (8 min 44 s). Wszystkie 11 to
testy generatorów cech (`test_featgen_v3*`, `test_featgen_v4*`), żaden nie importuje zmienionych modułów:
- w `.venv-nn` brakuje `optuna` i `pymoo`;
- w głównym `.venv` te pliki dają 42 zaliczone i 2 niezaliczone (`test_featgen_v4_campaign`: brak `plan.json` w
  tymczasowym katalogu kampanii `d511f4fafd7e`, zależne od lokalnych danych);
- na czystym `d55a216` w osobnym worktree oba testy są pomijane z powodu braku danych, więc porównania nie było.

Nie naprawiałem tego w tym zadaniu, bo leży poza zakresem.

## 5. Benchmark na developmencie

Sprzęt: i7-13650HX, 63,7 GB RAM, Windows 11. Środowisko: Python 3.14.5, NumPy 2.5.4, Numba 0.68.1 (16 wątków),
Polars 2.1.0. Backend: Numba CPU. **GPU nieużyte i nietestowane** (to nie jest dowód, że byłoby wolniejsze).
Komenda: `scripts\run_target_engineering.ps1 -Bench` / `-ExportLabels`; rekordy w
`data/results/target_engineering/soft_position_v2/bench_20261113T145504.json` (5 rozgrzanych powtórzeń),
`bench_20261113T145537.json` (porcje 4096) i `export_20261113T1455{57,04}.json`.

| | f0.25_h0 | funl_h0 |
| --- | --- | --- |
| transakcje / zmiany | 124 / 131 | 73 595 / 73 715 |
| domeny: sloty / w domenie / brak danych / poza horyzontem | 4 061 / 4 059 / 2 / 0 | 2 285 165 / 2 284 645 / 513 / 7 |
| pary możliwe | 124 930 | 70 839 154 |
| pary wycenione (OK) / odrzucone strukturalnie (kolejność) / wykluczone domeną | 124 806 / 0 / 124 | 49 502 226 / 21 306 184 / 30 744 |
| błędy wyceny (brak ceny fundingu, m ≤ 0, nieskończone) | 0 | 0 |
| inferencja po rozgrzaniu, mediana 5× [min–max] | 0,020 s [0,020–0,022] | 1,209 s [1,202–1,224] |
| — wycena par / forward / backward + pary + q / marginały i brzegi / kontrole | 0,5 / 0,9 / 6,0 / 0,1 / 12 ms | 193 / 322 / 505 / 27 / 50 ms |
| profile lokalne v2 (diagnostyka) / kontrola wyrównania / diagnostyka / zapis | 0,00 / 0,30 / 0,04 / 0,16 s | 0,07 / 0,29 / 0,23 / 0,75 s |

Pomiary wspólne:
- odczyt rynku: 0,83 s; odczyt źródła: 0,01–0,03 s; tablice kosztów: 0,04 s;
- kompilacja kerneli: 5,5 s zimna, 0,53 s z cache Numby;
- cały eksport obu źródeł: 9,9 s z zimnym JIT-em, 4,9 s z cache;
- szczytowy RSS: 1,6–1,8 GB.

Składanie minutowych q jest połączone z przebiegiem wstecz (marginały par), więc jego koszt jest wliczony w kolumnę
backward. Porcje 4096 przejść dają 2,15 s zamiast 1,21 s przy RSS niższym tylko o 0,085 GB, dlatego zostaje jedna
porcja (`chunk_layers: null`). Pomiary starego kernela v1 nie są dowodem szybkości nowej metody.

## 6. Diagnostyka przy ustalonym τ = 0,001 (bez doboru)

Wykresy w `reports/target_engineering_soft_position_joint_20261113_figs/`:
`mean_marginal_by_shift.png`, `per_change_spread.png`, `examples_<źródło>.png`, `labels_<źródło>.png`;
liczby w `summary.json`.

| Mediana po zmianach (średnia w nawiasie) | f0.25_h0 | funl_h0 |
| --- | --- | --- |
| masa w minucie źródłowej | 0,44 (0,50) | 0,18 (0,21) |
| E\|przesunięcie\| [min] | 1,50 (2,18); q90 5,35 | 4,52 (4,53); q90 6,34 |
| entropia [nat] / efektywna liczba momentów exp(H) | 1,67 / 5,3 (7,0) | 2,66 / 14,3 (14,4) |
| masa na brzegach −15 / +15 (średnia) | 0,0045 / 0,0055 | 0,0081 / 0,0083 |
| P(później) − P(wcześniej), średnia | +0,040 | +0,022 |
| odległość TV: profil lokalny vs wspólny marginał, mediana [q90] | 0,0001 [0,0002] | 0,36 [0,70] |
| wiersze wsparcia z miękką etykietą (max q < 1) | 3 468 / 671 831 (0,5%) | 657 423 / 671 831 (97,9%) |
| wiersze z max q < 0,6 | 150 | 103 771 |
| średnia entropia q na wsparciu [nat] | 0,0008 | 0,425 |

Odczyt:
- **Rzadkie źródło**: wspólne marginały prawie nie różnią się od lokalnych profili (sąsiednie zmiany są
  daleko). Odwrócenia są ostrzejsze (mediana masy w źródle 0,48) niż wejścia i wyjścia z FLAT (0,10–0,21).
- **Gęste źródło**: łańcuch zależności poszerza rozkład wobec profilu lokalnego (masa w źródle 0,18 wobec 0,34
  lokalnie, TV ~0,36). Poprzednio zamrożony sąsiad sztucznie zawężał chmury. Prawie każda minuta ma miękką etykietę.
- **Asymetria**: późniejsze wykonanie jest średnio nieco bardziej prawdopodobne (jak w profilach v1).
- **Różnica między źródłami** wynika z tej samej wspólnej τ: ta sama strata dostaje tę samą wagę, a szerokość
  chmury zależy od ekonomii przesunięć i gęstości zmian.

**Te wykresy służą zrozumieniu zatwierdzonej wartości. Nie wybierałem na ich podstawie nowego τ, zakresu okna ani
wariantu metody.**

Spójność numeryczna:

| Kontrola | f0.25_h0 | funl_h0 | Tolerancja |
| --- | --- | --- | --- |
| błąd masy ρ | 1,7e-14 | 2,2e-11 | 1e-9 |
| błąd masy q | 1,9e-14 | 2,1e-11 | 1e-9 |
| zgodność marginałów par z ρ | 2,7e-14 | 2,1e-11 | 1e-9 |
| zgodność log Z przód / tył | 0 | 0 | 1e-8 |
| błąd konwersji float32 | 3,0e-8 | 3,0e-8 | 1e-7 |
| błąd masy float32 | 3,0e-8 | 4,5e-8 | 1e-6 |

Wartości minimalne ρ i q wynoszą 0 (nieujemne z konstrukcji). G źródła w polityce v2 wynosi 10,136579 / 128,035307,
tyle samo co w v1, bo źródła nie wykonują transakcji na minutach settlementu. Wyrównanie wierszy zgadza się z
`labels.reference_side` i wsparciem [43 200, L−1].

## 7. Ograniczenia

- Score ciągły bez lotów, bez L2 / spreadu / impactu. Nie jest globalnym regretem modelu z lotami ani bitowym
  odpowiednikiem replayu. Źródła są optimum starej polityki, nie nowej.
- Funding na granicy liczony jest na minutę. Eksport odmawia, gdy minuta ma więcej niż jeden settlement (development:
  maks. 1).
- Wyeksportowano tylko dwa zatwierdzone źródła developmentu. API obsługuje pozostałe źródła i foldy, ale ich nie
  liczyłem.
- Holdout nie był czytany. Etykiet nie użyto w żadnym treningu.
