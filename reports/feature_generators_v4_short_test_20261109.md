# Generatory cech v4: domknięcie wydajności i krótkie porównanie optymalizatorów (2026-11-09)

Instrukcja: `TRILEVELOPTTRADER_DOMKNIECIE_WYDAJNOSCI_I_KROTKI_TEST_OPTYMALIZATOROW_20261109.md`. Gałąź
`perf/polars-numba`, baza `6e9d069`. Pomiary wykonano na drzewie roboczym z tego commitu, czyli na kodzie wypchniętym
razem z tym raportem. Sprzęt: i7-13650HX (6P + 8E, 20 wątków), 68 GB RAM, RTX 4060 Laptop 8 GB, sterownik 621.14.
Oprogramowanie: Python 3.14.5, NumPy 2.5.4, Numba 0.68.1, Optuna 5.0.0, pymoo 0.6.2, CuPy 14.2.0. Dane wyłącznie
development (< 2026-08-01, targety calibration), f4_h0 na zamrożonym BASE. Holdoutu nie czytano. Nie zmieniano
Oracle'ów, targetów, BASE ani kerneli generatorów. Nie było Studentów ani kampanii fitowania.

## 1. Co zmieniono i z jakim skutkiem

| Zmiana | Skutek |
| --- | --- |
| `compare4`: start bez argumentów tylko wypisuje stan | Nie uruchamia już starego pełnego planu (wcześniej domyślnie `--phase all`). |
| `compare4 --reduced` | Wykonuje tylko kroki bez `optional: true`. Krok opcjonalny wymaga `--include-optional` albo `--step N`. Pełny plan wymaga jawnego `--phase ...`. |
| `compare4 --short` (nowy, jedyny tryb rutynowy) | Zakres z `comparison_v4.short_test`. Lista przypadków i limit trafiają do `plan.json` przed pierwszą oceną. |
| Kontrola czasu (`study4.run_study(deadline=…)`, `Evaluator.run(deadline=…)`) | Po limicie nie startuje nowa partia ani ocena. Zadania już uruchomione kończą się, a checkpoint dostaje status `PARTIAL_TIME_LIMIT`. Brak automatycznego wznowienia; potwierdzenia po limicie są pomijane i zapisywane w rekordzie. |
| Warianty arytmetyki (`StageMetric4.set_exec`, `Case(precision=…, feature_dtype=…)`, kernel `correction_fast2p`) | Każdy wariant ma własny `exec_id` i scope, więc osobne run keys i wyniki. Domyślne `cpu-f64` zachowuje dotychczasowy scope bitowo, dzięki czemu stare wyniki pozostają ważne. |
| `featgen/prec4.py`, `configs/featgen_precision_set_v4.json` | Zestaw 16 konfiguracji zamrożony przed porównaniem: po 4 dla MA, ADX, VP i RP z próbek kosztów, od najkrótszego do najdłuższego okresu. VP/RP mają horyzont `all` bez zaniku, MA ma KAMA. |

Wniosek: domyślna ścieżka pozostaje **CPU float64** (`cpu-f64`). Histogramy float32 (`hist-f32`) przechodzą kontrolę
i są o 4,4% szybsze w całym przebiegu oceny. Na potrzeby tego testu nie warto ich jednak włączać. Nowy `exec_id`
wymagałby ponownego policzenia MA (768 ocen, ok. 100 s), a oszczędność wyniosłaby ok. 4% z ~1100 s. Wariant jest
zwalidowany i dostępny na później. Float32 cech odrzucono. GPU nie jest podłączone.

## 2. Warianty CPU/GPU/precyzji

Odniesienie: CPU float64. Tolerancja techniczna: `1e-5 + 1e-3·|ref|` dla s0..s3 i score_v4. To tolerancja wykonania,
nie próg akceptacji. Ranking sprawdzono na wszystkich 120 parach z 16 konfiguracji. Zakres pomiaru: pełny przebieg
oceny 16 konfiguracji × 4 warianty (gotowe Z, bez generatora) na jednej puli 8 wątków, po rozgrzewce, mediana z
3 powtórzeń. Cały pomiar zajął **140 s z limitu 600 s**, szczyt RSS 4,3 GB
(`data/results/featgen/v4/precision/precision.json`).

| Wariant | maks. błąd s0..s3 / score_v4 | przekroczenia | odwrócenia par | powtarzalność | czas przebiegu [s] (rozrzut) | względem ref. |
| --- | --- | --- | --- | --- | --- | --- |
| cpu-f64 (ref.) | 0 | — | — | 3/3 identyczne | 7.69 (7.63–7.74) | 1.000× |
| cechy float32 (`cpu-f64+zf32`) | 1.3e-3 / 1.6e-5 | **3** (VP `b4b75f…`: s1, s2, s3) | 0 | identyczne | 7.54 (7.53–7.56) | 1.020× |
| histogramy + gradienty float32 (`hist-f32`) | 1.1e-11 / 1.1e-11 | 0 | 0 | identyczne | 7.37 (7.36–7.42) | **1.044×** |
| mieszana (gradienty f32, sumy f64) | 1.1e-11 / 1.1e-11 | 0 | 0 | identyczne | 7.67 (7.63–7.77) | 1.004× |

- Cechy float32: maski NaN zgodne we wszystkich 16 konfiguracjach, względna różnica wartości ≤ 6e-8. Dla RP
  maksymalna różnica względna wynosi 1,0, bo wartości bliskie zeru zaokrąglają się do 0. Problemem są kody binów:
  kwantyle liczone na wartościach float32 przesuwają krawędzie, co zmienia drzewa przesuniętych wariantów VP. Wariant
  nie przechodzi kontroli i zostaje odrzucony. Zysk i tak był mały (1,02×), bo kopiowanie Z to < 3% oceny.
- `hist-f32`: wszystkie decyzje i ranking są zgodne z odniesieniem. Zgodności bitowej nie ma (0/16 konfiguracji,
  błąd rzędu 1e-11). Przypadków przy zerze i bliskich remisów w zestawie: 0.
- Odniesienie CPU float64 jest równe wynikom zapisanym w próbach kosztów dla wszystkich 16 konfiguracji.

GPU, **wyłącznie pomiar histogramów** jednego drzewa korekty (3 poziomy, routing drzewa kontroli). Wejścia
rzeczywiste: 108 650 wierszy C, kody BASE trzymane na GPU między wywołaniami, rzeczywiste Kz i gradienty. Czasy z
synchronizacją, mediana z 5 powtórzeń po rozgrzewce:

| Przypadek (kolumny) | CPU 1 wątek f64 / f32 [ms] | CPU 15 wątków współbieżnie [drzew/s] | GPU obliczenie: atomiki f32 / porcje f32 / mieszana [ms] | transfery Kz + gradienty + wynik [ms] | GPU całe drzewo [drzew/s] | powtarzalność GPU | różne decyzje podziału |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MA (19) | 15.8 / 14.4 | 383 | 5.6 / 5.8 / 5.9 | 0.15 + 0.71 + 0.21 | 151 / 145 / 144 | atomiki: **nie**; porcje w stałej kolejności: tak | 0 / 56 |
| VP (38) | 31.5 / 27.3 | 218 | 7.7 / 11.0 / 9.6 | 0.41 + 0.65 + 0.27 | 111 / 81 / 91 | jw. | 0 / 56 |
| RP (46) | 38.1 / 34.4 | 190 | 10.7 / 13.3 / 12.1 | 0.57 + 0.68 + 0.32 | 81 / 67 / 73 | jw. | 0 / 56 |

GPU liczy jedno drzewo 2,5–3× szybciej niż jeden wątek CPU. Przepustowość jest jednak **2,3–2,9× niższa** niż przy
15 współbieżnych wątkach CPU, czyli przy rzeczywistym sposobie pracy. Stała kolejność łączenia sum częściowych daje
wynik powtarzalny bitowo; atomiki float32 nie. Błąd względem CPU f64 wynosi ≤ 1.4e-10 względnie i nie zmienił żadnej
decyzji podziału. Rozstrzygnięte: GPU nie przyspiesza oceny na tym sprzęcie. Nierozstrzygnięte: całe drzewa i paczki
wariantów na GPU, bo to duża przebudowa poza zakresem. Takiego wariantu nie podłączano do oceny i nie deklaruję
przyspieszenia całej selekcji.

## 3. Wyniki optymalizatorów i rekomendacja robocza

f4_h0, BASE, seed 37, budżet 256 unikalnych poprawnych konfiguracji, ten sam score_v4, te same przesunięcia i
przestrzeń. Trzy metody jednego generatora liczyły się równolegle (3 × 5 wątków), generatory kolejno: MA, ADX, RP.
GA ma populację z reguły źródła: MA 10, ADX 34, RP 47. GA koduje okresy liniowo, a TPE i losowanie log-jednostajnie.
To znana różnica, której nie zmieniano. Nieudanych generatorów: 0 we wszystkich przebiegach.

**Jakość przy tej samej liczbie ocen** (najlepszy score_v4 po n poprawnych ocenach; potwierdzenie = score_v4
zwycięzcy @256 na bloku potwierdzającym z innymi przesunięciami; nie trafia do optymalizatora):

| Generator | Metoda | @32 | @64 | @128 | @256 (RP: @229 wspólne) | potwierdzenie | duplikaty / partie (GA: generacje) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MA (reużyte) | losowe + perturbacje | 0.06399 | 0.06399 | 0.07086 | **0.07307** | 0.08885 | 0 / 9 |
| MA (reużyte) | TPE | 0.06399 | 0.07075 | 0.07106 | **0.07307** | 0.08885 | 13 / 33 |
| MA (reużyte) | GA | 0.06233 | 0.06591 | 0.07075 | 0.07075 | 0.08373 | 19 / 26 |
| ADX | losowe + perturbacje | 0.04159 | 0.04159 | 0.04877 | 0.05617 | 0.06618 | 0 / 9 |
| ADX | TPE | 0.04159 | 0.04962 | 0.05821 | **0.06067** | **0.07490** | 0 / 32 |
| ADX | GA | 0.02745 | 0.02745 | 0.02745 | 0.04966 | 0.06631 | 0 / 8 |
| RP | losowe + perturbacje | 0.07104 | 0.07104 | 0.07669 | 0.07996 | — (limit) | 0 / 8 |
| RP | TPE | 0.07104 | 0.07764 | 0.07936 | **0.08085** | — (limit) | 0 / 29 |
| RP | GA | 0.06796 | 0.06796 | 0.06982 | 0.07733 | — (limit) | 0 / 5 |

Informacyjnie, wyniki @512 starych przebiegów MA: losowe 0.07307, TPE 0.07307, GA 0.07243. Stare MACD/BB (bez
ponownego liczenia) @256: losowe / TPE / GA = MACD 0.07023 / **0.07521** / 0.06528, BB 0.07657 / **0.07822** / 0.07053.

**Czas** (pokazuję osobno; porównywalny tylko w obrębie jednego generatora):

| Generator | warunki | czas do 256 ocen [s]: losowe / TPE / GA | ocen w limicie |
| --- | --- | --- | --- |
| MA | stary przebieg: jedno study naraz, 8 workerów | 60 / 76 / 77 | — |
| ADX | 3 metody równolegle, 3 × 5 wątków | 425 / **332** / 532 | 256 / 256 / 256 |
| RP | 3 metody równolegle, 3 × 5 wątków | limit po ~1260 s | 234 / 229 / 245 |

Czasów MA z 8 workerów nie porównuję z ADX/RP liczonymi na 3 × 5 wątkach.

**Rekomendacja robocza** (`fit_v4.methods`): wszędzie **TPE**.
- **ADX: TPE (zmierzone).** Najlepszy wynik @64, @128 i @256, najwyższe potwierdzenie i najkrótszy czas przy tym
  samym obciążeniu.
- **MA: remis TPE = losowe.** Ten sam zwycięzca i to samo potwierdzenie. Zostaje dotychczasowa metoda robocza, TPE.
- **RP: bez rozstrzygnięcia.** TPE prowadzi przy wspólnych 229 ocenach (+0.0009 nad losowaniem, +0.0035 nad GA),
  ale potwierdzeń nie policzono przez limit. Zostaje TPE.
- **MACD, BB:** stare dane sprzyjają TPE (tylko informacyjnie). **KC, STOCH, CHAIKIN, VP: bez bezpośredniego
  porównania**; TPE jako ustawienie robocze, nie jako zmierzony zwycięzca.
- GA w tej implementacji i przy tym budżecie wypada najsłabiej we wszystkich przypadkach. To nie wyklucza całej
  rodziny GA. Jeden seed i trzy generatory to ograniczona decyzja robocza, nie dowód uniwersalnej przewagi.

Właściwy fit nadal działa niezależnie dla każdego Oracle'a: generator na zamrożonym BASE+, cały zestaw albo
pominięcie, nowe study dla każdego generatora. Kampanii nie uruchamiano.

## 4. Wykorzystanie starych wyników i zakres nowych obliczeń

- Sposób liczenia się nie zmienił (`cpu-f64`, ten sam scope `1d3dd6ccf29add76` i te same run keys). Dlatego MA wzięto
  jako pierwsze 256 ocen istniejących przebiegów 512, tylko do odczytu, ze zwycięzcą @256 i jego zapisanym
  potwierdzeniem. MACD i BB są wyłącznie informacyjne.
- Nowe obliczenia: ADX 3 × 256 = 768 ocen + 3 potwierdzenia; RP 708 ocen (229 + 234 + 245) do limitu. Razem
  **1476 nowych ocen z 1536 planowanych**. Brakuje 60 ocen RP i 3 potwierdzeń RP. Checkpointy RP mają status
  `PARTIAL_TIME_LIMIT`, są zachowane lokalnie i nie zostały automatycznie wznowione.
- Czas etapów: pomiar precyzji/GPU **140 s / 600 s**. Porównanie optymalizatorów **1806 s / 1800 s**
  (przygotowanie przypadku 2,3 s, ADX 541 s, RP 1262 s). Przekroczenie o **5,7 s** wynika z dokończenia ocen, które
  już działały w chwili limitu.
- Wyniki: `data/results/featgen/v4/short_test/cpu-f64/{plan,summary}.json`, przebiegi w
  `data/results/featgen/v4/compare/f4_h0/BASE/{ADX,RP}_*_s37.json` (lokalnie, poza Gitem).

## 5. Powtórzenie i testy

    PYTHONPATH=src .venv/Scripts/python.exe -m trilevel_v1.featgen.prec4            # precyzja / GPU, limit 600 s
    PYTHONPATH=src .venv/Scripts/python.exe -m trilevel_v1.featgen.compare4 --short  # krótki test, limit 1800 s

Ponowne `--short` na tych samych danych reużyje zakończonych przebiegów i dokończy RP od checkpointu, w nowym limicie
1800 s. Bez argumentów `compare4` nic nie uruchamia. **Plan reduced, krok opcjonalny, pełny plan, rozszerzenia oraz
kampania 25 Oracle'i pozostają wyłączone** i wymagają decyzji użytkownika.

Testy celowane: `tests/test_featgen_v4_short.py` (wybór kroku opcjonalnego, brak uruchomienia bez argumentów, limit
czasu z checkpointem i wznowieniem na małym przypadku, rozdzielenie wyników według `exec_id`, warianty precyzji w
tolerancji, pełny zestaw RP = 28 kolumn, odczyt tylko development) oraz `tests/test_featgen_v4.py` i
`tests/test_perf_policy.py`: **23 passed** (188 s).
