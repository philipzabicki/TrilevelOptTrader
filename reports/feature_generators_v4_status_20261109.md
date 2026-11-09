# Generatory cech v4 — wstrzymanie porównania, pomiar wydajności i mniejszy plan (2026-11-09)

Na polecenie użytkownika porównanie optymalizatorów (§8 instrukcji v4) **wstrzymano** 2026-11-09 o 21:47. Ukończone
oceny, pomiary kosztów i checkpointy zostały zachowane lokalnie (`data/results/featgen/v4/`), więc pracę można wznowić.
Rozszerzeń do 1024 ani sprawdzenia na BASE+ nie uruchamiano. Pełne tabele kosztów:
[`feature_generators_v4_costs.md`](feature_generators_v4_costs.md); kontrakt §18–§24:
[`docs/feature_generators_contract.md`](../docs/feature_generators_contract.md); eksport:
[`featgen_v4_export/`](featgen_v4_export/).

Sprzęt: i7-13650HX (6 rdzeni P + 8 rdzeni E, 20 wątków), 68 GB RAM, RTX 4060 Laptop 8 GB. Python 3.14.5, Numba 0.68.1,
Optuna 5.0.0, pymoo 0.6.2, CuPy 14.2.0. Dane wyłącznie development (< 2026-08-01, targety calibration); holdout nie
był czytany.

## 1. Co już policzono (porównanie metod, f4_h0 / BASE)

Najlepszy score_v4 po 128 / 256 / 512 unikalnych ocenach; potwierdzenie = score_v4 zwycięzcy @512 na bloku
potwierdzającym z trzema innymi przesunięciami; czas = czas ścienny study przy jednym study naraz na 8 workerach.

| Generator | Oracle | Metoda | Seed | Ukończone konfiguracje | najlepszy @128 / @256 / @512 | potwierdzenie @512 | czas [s] | bezczynność workerów |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MA | f4_h0 | losowe + perturbacje | 37 | 512 | 0.07086 / 0.07307 / 0.07307 | 0.08885 | 119 | 5% |
| MA | f4_h0 | TPE | 37 | 512 | 0.07106 / 0.07307 / 0.07307 | 0.08885 | 155 | 19% |
| MA | f4_h0 | GA | 37 | 512 | 0.07075 / 0.07075 / 0.07243 | 0.08173 | 140 | 15% |
| MACD | f4_h0 | losowe + perturbacje | 37 | 512 | 0.06975 / 0.07023 / 0.07108 | 0.08335 | 246 | 6% |
| MACD | f4_h0 | TPE | 37 | 512 | 0.06792 / 0.07521 / 0.08003 | 0.09675 | 181 | 17% |
| MACD | f4_h0 | GA | 37 | 512 | 0.06493 / 0.06528 / 0.06946 | 0.08413 | 273 | 6% |
| BB | f4_h0 | losowe + perturbacje | 37 | 512 | 0.07519 / 0.07657 / 0.07693 | 0.09078 | 145 | 13% |
| BB | f4_h0 | TPE | 37 | 512 | 0.07427 / 0.07822 / 0.07987 | 0.09828 | 199 | 25% |
| BB | f4_h0 | GA | 37 | 512 | 0.06776 / 0.07053 / 0.07424 | 0.09564 | 196 | 10% |
| KC | f4_h0 | losowe + perturbacje | 37 | 368 (przerwane, wznawialne) | 0.06846 / 0.06949 / — | — | 103 | 10% |

To jeden Oracle i jeden seed, więc **nie ma tu wniosku o przewadze metody**. Widać tylko, że przy 512 ocenach TPE
prowadzi dla MACD i BB, a dla MA remisuje z losowaniem. GA (z liniowym kodowaniem okresów, jak w źródle) jest
najsłabsze w tych trzech przypadkach i wolniejsze, bo częściej proponuje długie okresy, czyli droższe generatory.
Wszystkie potwierdzenia są dodatnie. Dla losowania i TPE pierwsze 32 oceny są wspólne (ten sam start), dlatego
ich krzywe pokrywają się do 32.

## 2. Gdzie upływa czas (pomiar)

Pełna ocena konfiguracji = generator + 4 warianty (s0, s1, s2, s3); każdy wariant to 2 schematy rankingu. Mediany z
prób 100 na f4_h0 / BASE (praca jednej konfiguracji w sekundach, przy 8 workerach):

| Generator | praca razem | generator | s0 | s1 + s2 + s3 | ściennie / ocena (8 workerów) |
| --- | --- | --- | --- | --- | --- |
| MA | 1.44 | 0.10 | 0.51 | 0.80 | 0.238 |
| ADX | 3.43 | 1.18 | 0.68 | 1.39 | 0.526 |
| VP | 8.31 | 1.72 | 1.73 | 4.82 | 1.081 |
| RP | 14.58 | 8.30 | 1.68 | 4.75 | 1.836 |

Rozbicie jednego schematu jednego wariantu (1 wątek):

| | MA (1 kol.) | ADX (5 kol.) | VP (36 kol.) | RP (28 kol.) |
| --- | --- | --- | --- | --- |
| kopiowanie Z dla wierszy C/V (indeksowanie) | 0.7–2.6 ms | 6–8 ms | 20–24 ms | 18 ms |
| biny (kwantyle numpy + kody) | 6 ms | 41–45 ms | 410–420 ms | 150–160 ms |
| korekta kandydata (8 drzew) | 103–155 ms | 167–262 ms | 330–460 ms | 430–440 ms |
| strata + diagnostyka ogona | 13–15 ms | 13 ms | 13 ms | 14 ms |

- **Metryka dominuje dla prostych generatorów** (~90% pracy), a w niej korekty. Z tych ~0,07 s na schemat
  odtworzonego drzewa przypadało na gradienty i nakładanie drzew kontroli, chociaż wynik był z góry znany.
- **Generator dominuje dla RP** (8,3 z 14,6 s przy 8 wątkach; 4,6 s jednowątkowo, cztery horyzonty liczone kolejno)
  i jest istotny dla VP (1,7 s). Kernele generatorów są wierne źródłu i rekurencyjne w czasie. Nie zmieniałem ich.
- **Biny VP** (kwantyle 36 kolumn × 8 schematów-wariantów) kosztują ~3,3 s na konfigurację.
- **Kopiowanie danych** jest pomijalne (< 3% wariantu).
- **Przygotowanie referencji** to jednorazowy koszt etapu: F0 ×3 schematy zajmuje 25–62 s na zimno i 0 s z cache
  dyskowego; kody X, kontrola i ślad zajmują 2–7 s. Przy setkach ocen na etap ma to mały wpływ.

## 3. Krótkie porównywalne próby (łącznie ~15 min obliczeń)

### 3.1 Liczba workerów (jedno study, próba 10 konfiguracji, f4_h0 / BASE; s / ukończoną ocenę)

| Generator | 1 | 4 | 8 | 12 | 16 |
| --- | --- | --- | --- | --- | --- |
| MA | 1.586 | 0.429 | **0.309** | 0.357 | 0.372 |
| ADX | 4.120 | 1.035 | **0.659** | 0.764 | 0.778 |
| VP | 7.642 | 1.997 | 1.140 | 1.115 | **1.103** |
| RP | 10.851 | 2.716 | **1.872** | — | — |

Powyżej 8 wątków w jednym study nie ma zysku: rdzenie E są wolniejsze, a przy prostych generatorach dochodzi
synchronizacja partii. Pomiar pochodzi z pierwszego przebiegu kosztów, przed ograniczeniem liczby konfiguracji
w locie (zachowany w `data/results/featgen/v4/cost/cost_run1_unbounded_scheduler.json`). Ograniczenie zmniejszyło
szczyt RAM prób VP/RP z 17,5 GB do ~4 GB bez straty przepustowości.

### 3.2 Równoległe niezależne wyszukiwania (TPE, MA, po 96 ocen na study, f4_h0 / BASE)

| Wariant | ukończone oceny / s | względem jednego study na 8 wątkach |
| --- | --- | --- |
| 2 study kolejno, po 8 wątków | 3.49 | 1.00× |
| 2 study równolegle, po 4 wątki | 4.85 | 1.39× |
| 2 study równolegle, po 8 wątków | 4.86 | 1.39× |
| **3 study równolegle, po 5 wątków** | **5.46** | **1.57×** |

TPE ocenia partie po 8 konfiguracji i czeka na najwolniejszą, a GA czeka na całą generację: w ukończonych study
bezczynność workerów wynosiła 5–25%. Równoległe niezależne study wypełniają te przerwy. To **największe zmierzone
przyspieszenie**. Wyniki się nie zmieniają (study są deterministyczne). Uruchamianie trzech metod tego samego
przypadku razem daje im też to samo obciążenie maszyny, więc widok czasu pozostaje porównywalny.

### 3.3 RAM: zachowanie obliczeń, których nie trzeba powtarzać

- **Wdrożone (dokładne):** gradienty i stany D korekty kontrolnej przed każdym drzewem trzymam w RAM, raz na
  etap (~0,2 GB na przypadek). Odtworzone drzewo kosztuje teraz tylko test histogramu Z, bez liczenia gradientów
  i nakładania liści; przy pierwszej wygranej kolumny Z kontynuuję od zapisanego stanu. Wyniki są bitowo zgodne z v3
  (200 przypadków syntetycznych, 48 ocen rzeczywistych, 400 ocen prób 100). Na tych samych 100 konfiguracjach
  (8 workerów): MA 0,238 → 0,201 s/ocenę (1,18×), ADX 1,04×, VP 1,03×, RP 1,05×. Praca MA spadła o 24%, ale czas
  ścienny tylko o 16%, bo resztę ogranicza CPU (rdzenie E, przepustowość pamięci).
- **Cache Z (macierze generatora)** jest niezależny od targetu, ale w porównaniu metod te same konfiguracje
  powtarzają się rzadko: tylko 32 wspólne starty na seed. Szacowany zysk to około 4% czasu generatorów. Nie wdrażałem.
  Opłaca się przy ponownej ocenie tych samych konfiguracji, np. potwierdzeniu albo innym Oracle'u z tym samym
  generatorem. Z zajmuje 160 MB na konfigurację VP/RP, więc 68 GB RAM mieści kilkaset takich macierzy.
- Odczyt danych i referencję współdzielę już raz na przypadek (wątki w jednym procesie, bez kopii na workera).

### 3.4 GPU (RTX 4060 Laptop, CuPy 14.2, `data/results/featgen/v4/gpu_bench.json`)

Zmierzyłem najdroższą część metryki, czyli histogram jednego poziomu drzewa korekty (108 650 wierszy C, 46 lub
19 kolumn, 33 biny, 3 akcje), prostym kernelem z atomowymi sumami float64, łącznie z transferami:

| Przypadek | CPU: całe drzewo (3 poziomy), 1 wątek | GPU: jeden poziom na wariant (paczka 32 wariantów) | transfer kodów i gradientów H2D (32 warianty) | sumy powtarzalne bitowo |
| --- | --- | --- | --- | --- |
| 46 kolumn | 38 ms (≈ 13 ms/poziom; przy 8 wątkach ≈ 1,6 ms efektywnie) | 2.2 ms | 119 ms | **nie** |
| 19 kolumn | 29 ms (≈ 10 ms/poziom) | 0.9 ms | 55 ms | **nie** |

Prosty kernel GPU nie jest szybszy od 8 wątków CPU, a atomowe sumy float64 zmieniają się między uruchomieniami.
To łamałoby dokładną odtwarzalność score_v4: przy bliskich zyskach podziały mogłyby się zamieniać. GPU wymagałby
większych zmian, które dotyczą korekty kandydata (`metric4.correction_fast2` / `_fit_tree8`), czyli wszystkich
czterech wariantów każdej konfiguracji:

1. całe drzewa na GPU (histogramy, wybór podziału, routing, liście), a nie sam histogram — inaczej transfery i
   synchronizacja zjadają zysk;
2. paczkowanie wielu wariantów i konfiguracji naraz (dziesiątki korekt w jednym wywołaniu), z kodami X i F0
   trzymanymi na GPU przez cały etap (8 GB VRAM wystarcza na kody X oraz kilkadziesiąt wariantów);
3. deterministyczne sumowanie (stałoprzecinkowe int64 albo redukcja posortowana) i nowy test zgodności. Bez tego
   wynik nie będzie bitowo równy CPU, a to wymagałoby nowej wersji metryki;
4. generatory VP/RP (rekurencja po czasie) nadają się na GPU najwyżej przez równoległość po konfiguracjach i
   horyzontach; to osobna, duża zmiana kerneli źródłowych.

Szacunkowo to kilka dni pracy przy niepewnym zysku na laptopowym GPU. Nie rozpoczynałem tej przebudowy.

## 4. Zmierzone możliwości przyspieszenia — podsumowanie

| Zmiana | Status | Zmierzony efekt (ukończone oceny / s) |
| --- | --- | --- |
| 3 niezależne study naraz (3 × 5 wątków) | gotowe w `compare4 --reduced` | **1,57×** (TPE, MA) |
| stany kontroli w RAM (dokładne odtwarzanie drzew) | wdrożone | 1,18× MA, 1,03–1,05× pozostałe |
| więcej niż 8 wątków w jednym study | zmierzone | brak zysku (12/16 wolniej albo tak samo) |
| ograniczenie konfiguracji w locie (2 × workerzy) | wdrożone | bez zmiany szybkości; RAM VP/RP 17,5 → ~4 GB |
| cache Z | niewdrożone | ~4% czasu generatorów w porównaniu metod |
| GPU (naiwny histogram) | zmierzone | brak zysku; niepowtarzalne sumy; wymaga przebudowy (§3.4) |
| szybsze kwantyle binów VP | niewdrożone | do ~3 s na konfigurację VP (≈ 35% pracy VP), wymaga dokładnej zgodności z numpy |

## 5. Znacznie mniejszy plan porównania optymalizatorów (nie uruchomiony)

Config: `comparison_v4.reduced_plan`, komenda
`PYTHONPATH=src .venv/Scripts/python.exe -m trilevel_v1.featgen.compare4 --reduced`. Trzy metody danego
(Oracle, generator, seed) liczone są równolegle na 3 × 5 wątkach.

| Krok | Zakres | Ocen do policzenia | Przewidywany czas |
| --- | --- | --- | --- |
| 1 | f4_h0 / BASE, 9 generatorów × 3 metody × seedy 37 i 38, budżet 256 (seed 37 MA/MACD/BB i KC-losowe reużyte jako prefiks 256 z gotowych study) | ≈ 12 000 | **≈ 1,3–1,8 h** |
| 2 (opcjonalnie) | f4_h120 / BASE, 9 × 3, seed 37, budżet 256 | ≈ 6 900 | ≈ 0,6–0,8 h |

Szacunek: zmierzony koszt ocen przy 8 wątkach (próby 100) podzielony przez zmierzony zysk z równoległych study
1,3–1,6 (dolna granica dla VP/RP, gdzie bezczynność jest mniejsza), plus ~10% na droższe propozycje GA.
Ograniczenia mniejszego planu: dwa seedy na jednym Oracle'u dają tylko wstępną rekomendację, nie wyraźną. Widok
czasu porównuję tylko między study liczonymi przy tym samym obciążeniu, bo MA, MACD i BB dla seeda 37 liczyły się
kolejno na 8 wątkach. Kolejność generatorów i budżety fitu (`fit_v4.order`, `fit_v4.budgets` 10/30/60 min) wynikają
z pomiaru kosztów; metody per generator czekają na ten plan.
