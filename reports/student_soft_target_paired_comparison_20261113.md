# Pilotaż soft vs hard: odtworzony hard, porównanie sparowane i PnL (2026-11-13)

Protokół `student_soft_target_paired_v2`. Instrukcja: `TRILEVELOPTTRADER_SOFT_TARGET_STUDENT_PILOT_20261113.md` w wersji 2, zgoda użytkownika z 2026-11-13. To kontynuacja [raportu pilotażu v1](student_soft_target_pilot_20261113.md), który zostaje jako historia.
- Kontrakt: [docs/student_soft_target_pilot_contract.md](../docs/student_soft_target_pilot_contract.md), §10–§16.
- Config: `configs/student_soft_target_paired_v2.json`.
- Kod: `students/market_only/soft_paired.py`, `paired_metrics.py` i `soft_paired_report.py`. Commit `aa4fec9` został wypchnięty przed pierwszym nowym fitem.
- Wyniki (poza gitem): `data/results/students/soft_target_pilot/pilot_20261113/hard_reconstruction/` i `.../paired_comparison/`.
- Tabela maszynowa: [student_soft_target_paired_comparison_20261113_table.json](student_soft_target_paired_comparison_20261113_table.json) / `.csv`.
- Pełne tabele: [student_soft_target_paired_comparison_20261113_tables.md](student_soft_target_paired_comparison_20261113_tables.md).
- Wykresy (PNG i SVG) oraz dane wykresów: `student_soft_target_paired_comparison_20261113_figs/`.

## Status (osobno dla każdej części)

| Element | Status |
| --- | --- |
| Rekonstrukcja hard | **COMPLETE, REPRODUCED 18/18**: 45 fold-epok, 7 min 50 s (trening 7,3 min GPU) |
| Zgodność z historycznymi metrykami | **Identyczne** wszystkie zachowane pola walidacji 45 fold-epok (J, L_position, F1 / P / R TOL5, liczniki błędnych minut i zmian, macierze pomyłek, liczniki per typ). Identyczny również ślad treningu: loss i norma gradientu co 50 kroków, średni loss epoki, końcowy LR. |
| Zgodność wag / predykcji ze starym artefaktem | **NOT_AVAILABLE**: stary run nie zachował wag ani predykcji epok 2 / 3. Zgodność J nie dowodzi tożsamości całej starej sekwencji predykcji. Zgodność wszystkich liczników i całego śladu treningu jest jednak mocnym poszlakowym dowodem. |
| Predykcje hard / soft | **COMPLETE**: 99 zapisanych predykcji (2 Oracle'e × 9 foldów × 5–6 wariantów); sha256 sprawdzane przed i po wykonaniu. J z predykcji = J z walidacji tych samych wag, 99/99. Predykcje soft epoki 5 / 2 wzięte z pilotażu bez ponownej inferencji; ich ekonomia odtworzona identycznie, 18/18. |
| q_val (tylko do oceny) | **COMPLETE 18/18** (bramka v2 COMPLETE, wyrównanie ze stroną referencji). Policzone po zamrożeniu predykcji. |
| Imitacja, prawdopodobieństwa, trajektorie | **COMPLETE** dla A i B (18/18 bloków). |
| Realny PnL (wspólny replay) | **COMPLETE** dla A i obowiązkowego B, obu ramion (18/18 bloków). |
| Ciągły score G i jego kontrola | **COMPLETE**: wszystkie czynniki transakcji wycenione (status OK). G referencji = G źródła z buildera q_val (różnica ≤ 9e-16). Zgodność z niezależną symulacją gotówki sprawdzona w testach. |
| Kontrolne porównanie jednakowych epok (B) | **COMPLETE**: epoka 2 (f0.25_h0) / 3 (funl_h0) plus krzywe 1–2 / 1–3. Wagi soft wszystkich tych epok istniały, więc nie trenowano soft. |

Nie zrobiono:
- treningów soft;
- epok hard powyżej 2 / 3;
- nowych seedów i Oracle'i;
- zmian τ, okna, cech, progów i wykonawcy;
- końcowego refitu;
- odczytu holdoutu;
- uruchomienia solvera i tabel Q.

Hashe etykiet treningowych, kalibracji soft, zamrożonych predykcji i wyjść wykonawcy sprawdzono przed porównaniem i po nim: bez zmian.

## Jak czytać wyniki

- **Dwa porównania.**
  - **A** to dawna procedura wyboru. Oba warianty mają epokę wybraną tą samą wspólną regułą: f0.25_h0 hard epoka 2 vs soft epoka 5; funl_h0 hard 3 vs soft 2.
  - **B** to kontrola: ta sama liczba epok. Obowiązkowy punkt to dawna epoka hard (2 / 3), a obok są krzywe epok 1–2 / 1–3.
- **Różnice** liczę jako soft − hard dla każdego z 9 foldów i uśredniam równo po foldach. „Foldy” oznaczają: soft lepszy / gorszy / remis. Kierunek korzyści: niższe J / KL / NLL / straty; wyższe F1 / A / G / PnL.
- **Ograniczenia statystyczne.** To jeden seed i 9 skorelowanych foldów expanding, a nie niezależne repliki. Nie liczę p-value. Cechy wybrano wcześniej na developmencie zawierającym te bloki walidacji.
- **Wykonanie.** Rachunki bloków są restartowane (10 000 USDC na blok); żaden wynik nie jest ciągłym portfelem.
- **q_val** to wspólny, kosztowo ukształtowany cel oceny (joint v2, τ = 0,001, ±15 to nasze decyzje planistyczne). Nie jest prawdziwym rozkładem przyszłości. Dla f0.25_h0 jest prawie one-hot: tylko 0,4–0,6 % minut ma niepełną pewność. Dla funl_h0 niepełną pewność ma 86–98 % minut.

![J sparowane](student_soft_target_paired_comparison_20261113_figs/paired_J.png)

## Odpowiedzi na pięć pytań

### 1. Czy przy tej samej procedurze wyboru (A) poprawiła się imitacja?

| Oracle | J hard → soft | Δ J (śr. / mediana / zakres) | foldy soft lepszy / gorszy |
| --- | --- | --- | --- |
| f0.25_h0 (ep 2 vs 5) | 0,77115 → 0,76552 | −0,0056 / −0,0069 / [−0,031; +0,025] | 5 / 4 |
| funl_h0 (ep 3 vs 2) | 0,47111 → 0,45839 | −0,0127 / −0,0120 / [−0,021; −0,006] | **9 / 0** |

- **funl_h0: tak, we wszystkich foldach.** Poprawa pochodzi wyłącznie ze zdarzeń:
  - F1_TOL5 +0,029 (9/9), precision +0,038 (9/9);
  - recall −0,028 (0/9), czyli więcej pominiętych zmian referencji: średnio +119 na blok;
  - L_position pogarsza się o 0,0035 (1/8).
- **f0.25_h0: wynik niejednoznaczny.** Średnia różnica jest mniejsza niż rozrzut foldów (sd 0,018), a kierunek się dzieli (5/4).

### 2. Czy po tej samej liczbie epok (B) kierunek się utrzymuje?

| Oracle | epoka | J hard | J soft | Δ (foldy soft lepszy / gorszy) |
| --- | --- | --- | --- | --- |
| f0.25_h0 | 1 | 0,78392 | 0,77981 | −0,0041 |
| f0.25_h0 | **2 (B)** | 0,77115 | 0,77791 | **+0,0068 (3 / 6)** |
| funl_h0 | 1 | 0,49680 | 0,48261 | −0,0142 |
| funl_h0 | 2 | 0,47544 | 0,45839 | −0,0171 |
| funl_h0 | **3 (B)** | 0,47111 | 0,46151 | **−0,0096 (8 / 1)** |

- **funl_h0:** kierunek utrzymuje się w każdej wspólnej epoce. Przy epoce 3 soft ma niższe J w 8 foldach na 9, a F1 i precision są wyższe w 9/9. Zmiana wynika więc z etykiety, a nie z innej liczby aktualizacji.
- **f0.25_h0:** kierunek się nie utrzymuje. Przy dawnej epoce hard (2) soft ma wyższe J w 6 foldach na 9. Niższe J soft w A pochodzi z innej liczby epok (5 vs 2), nie z etykiety. Jest to zgodne z tym, że q_val tego Oracle'a prawie nie różni się od twardego y.

![Krzywe wspólnych epok](student_soft_target_paired_comparison_20261113_figs/epoch_curves.png)

### 3. Czy poprawiły się decyzje i ciągłość trajektorii, czy tylko rozkład pewności?

**Prawdopodobieństwa (A).** Wszystkie metryki liczone są na tych samych celach walidacyjnych.

| Oracle | NLL vs y | Brier vs y | KL(q_val‖p) | D_B vs q_val | KL blisko zmian (≤ 15 min) | KL dalej |
| --- | --- | --- | --- | --- | --- | --- |
| f0.25_h0 | 3,243 → 3,742 (1 / 8) | 0,755 → 0,752 (5 / 4) | 3,241 → 3,740 (1 / 8) | 0,754 → 0,751 (5 / 4) | 3,89 → 4,60 (1 / 8) | 3,24 → 3,73 (1 / 8) |
| funl_h0 | 0,6416 → 0,6386 (6 / 3) | 0,4420 → 0,4425 (4 / 5) | 0,2518 → 0,2228 (**9 / 0**) | 0,1918 → 0,1704 (**9 / 0**) | 0,222 → 0,197 (9 / 0) | 0,609 → 0,529 (9 / 0) |

- **funl_h0.** Soft wyraźnie lepiej pokrywa wspólną chmurę q_val: KL i D_B są niższe w 9/9 foldach. Zgodność z twardym harmonogramem pozostaje prawie bez zmian: NLL 6/3, Brier 4/5.
  - W B (ta sama epoka 3) NLL i Brier względem twardego y są gorsze (1/8 i 0/9), a KL nadal lepsze (7/2). Jest to poprawa względem miękkiej referencji kosztem zgodności z twardym harmonogramem, a nie ogólna „lepsza kalibracja”.
- **f0.25_h0.** Oba modele są pewne siebie także na błędnych minutach: NLL ≈ 3,2–3,7 nat przy około 45 % błędnych minut. Soft epoki 5 jest jeszcze pewniejszy: NLL i KL gorsze w 8/9 foldach. Brier i D_B prawie się nie zmieniają. Ponieważ q_val jest tu prawie one-hot, KL ≈ NLL.

**Decyzje argmax (A, średnio na blok).**
- **funl_h0.** Soft zmienia klasę w 10–15 % minut, prawie wyłącznie przez zamianę LONG↔SHORT. Poprawki i regresje względem twardej referencji prawie się równoważą, z lekką przewagą regresji (np. fold 0: 2717 poprawek / 2637 regresji). Stąd L_position +0,0035.
  - Wspólna chmura nagradza jednak decyzje soft. Średnie A_t = q[t, a_s] − q[t, a_h] jest dodatnie we wszystkich 9 foldach (0,004–0,012 na minutę), czyli R_q spada. Tożsamość ΔR_q = −mean(A) zachodzi we wszystkich foldach.
  - Soft częściej wybiera klasę z większą masą chmury, także tam, gdzie formalnie myli się względem twardego harmonogramu. To nie jest pieniężny regret ani przewaga Q.
- **f0.25_h0.** Zmienione jest 5–20 % minut. A ma mieszany znak: 5 foldów dodatnich, 4 ujemne. Bilans poprawek i regresji zależy od foldu.

![Decyzje i profil wokół zmian](student_soft_target_paired_comparison_20261113_figs/decisions.png)

Profil wokół zmian referencji (dolny panel; event-centred, minuty mogą liczyć się wielokrotnie, nie wchodzi do wyników globalnych):
- **funl_h0:** oba modele mają w minucie zmiany zgodność bliską 0, a po niej szybko odzyskują pozycję. Soft odzyskuje ją nieco wolniej w minutach +1…+4. Ten sam obraz widać w krzywych tolerancji: przy tolerancji ≤ 2 min hard ma wyższą precyzję, recall i F1, a od około 3 min soft ma wyższe F1 i precyzję.
- **f0.25_h0:** przed zmianą soft trafia rzadziej (około 0,6 wobec 0,7), po zmianie częściej (około 0,25–0,3 wobec 0,12–0,24). Zdarzeń jest jednak tylko 79 w 9 blokach.

![Krzywe tolerancji](student_soft_target_paired_comparison_20261113_figs/tolerance_curves.png)

**Ciągłość poprawnej pozycji (A, odcinki twardej referencji).**
- **funl_h0.** Soft mniej „drży” wewnątrz stabilnych odcinków: zmian na 1000 minut odcinka LONG jest 223 → 192 (9/9), SHORT 205 → 186 (8/1). Udział poprawnych minut rośnie w LONG (+0,017; 6/3) i spada w SHORT (−0,028; 2/7). Średni udział poprawnych minut na odcinek spada (SHORT −0,042; 0/9). Mniej zmian nie oznacza więc odzyskania całych poprawnych fragmentów.
- **f0.25_h0.** Soft ma więcej zmian wewnątrz odcinków (LONG 8,3 → 14,3 na 1000 min; 1/8). Najdłuższy poprawny fragment jest krótszy w 6–7 foldach na 9.

![Ciągłość](student_soft_target_paired_comparison_20261113_figs/continuity.png)

### 4. Czy soft zmniejszył koszt błędów czasowych zgodnie z chmurą, czy przesunął kompromis precision / recall?

- **funl_h0:** oba efekty naraz.
  - Względem wspólnej asymetrycznej chmury soft jest lepszy: KL, D_B i A lepsze 9/9.
  - Na zdarzeniach przesuwa kompromis: około 960 mniej nadmiarowych zmian na blok przy około 119 więcej pominiętych.
  - W ścisłym oknie (≤ 2 min) traci, w szerszym (≥ 3 min) zyskuje.
  - Średnie |opóźnienie| dopasowanych par przy TOL5 rośnie nieznacznie (2,30 → 2,40 min). Pary różnią się jednak między wariantami, bo dopasowanie maksymalizuje ich liczbę, a nie minimalizuje opóźnienie.
- **f0.25_h0:** brak spójnego efektu. Soft epoki 5 ma średnio +118 nadmiarowych zmian na blok (gorzej w 8/9). Pojedyncze trafione zdarzenia (1–3 na blok) nie pozwalają oceniać opóźnień.

### 5. Czy zmiana jest korzystna ekonomicznie?

Realny replay (A; każdy blok to osobny rachunek od 10 000 USDC):

| Oracle | PnL hard → soft [USDC] | Δ PnL (foldy) | opłaty hard → soft | otwarcia hard → soft | G/doba hard → soft (foldy) |
| --- | --- | --- | --- | --- | --- |
| f0.25_h0 | −2 359 → −2 889 | −530 (2 / 7) | 2 319 → 3 006 (1 / 8) | 299 → 404 | −0,0093 → −0,0119 (2 / 7) |
| funl_h0 | −9 997,3 → −9 994,5 | +2,9 (9 / 0) | 10 163 → 10 089 (8 / 1) | 10 112 → 9 180 | −0,299 → −0,272 (**9 / 0**) |

- **Oba warianty tracą we wszystkich 18 blokach**, w A i w B. Soft nie jest korzystny ekonomicznie.
- **f0.25_h0:** soft jest gorszy. Traci więcej (7/9), głównie przez więcej otwarć i opłat. W B (ta sama epoka) różnica maleje do −181 USDC (4/5).
- **funl_h0:** oba warianty tracą praktycznie cały kapitał (końcowe equity 2,66 → 5,52 USDC). Kwota końcowa ukrywa różnicę, ale log-score ją pokazuje:
  - G/doba jest wyższe o 0,026 w 9/9 foldach;
  - spadek do 10 % kapitału następuje średnio o około 1 170 min później (9/9);
  - średnie equity w bloku jest wyższe (0,106 → 0,118 kapitału).

  To wolniejsza utrata kapitału, a nie rentowność.
- **Referencja dla porównania** (kontrola ex post, polityka Oracle'a ze znajomością przyszłości bloku): G_ref/doba ≈ +0,020 (f0.25_h0) i +0,29 (funl_h0). G_ref − G_student nie jest globalnym regretem.

**G (ciągły score v2) a PnL replayu**: znak sparowanej różnicy jest zgodny w 9/9 foldach w A obu Oracle'ów i w B f0.25_h0. Wyjątek to B funl_h0, gdzie zgodność wynosi 7/9: PnL soft jest wyższy w 9 foldach, G tylko w 7. G nie ma lotów, ma niekorzystny graniczny funding i gorszą taryfę. Wykonane harmonogramy nie mają fillów na minutach settlementu ani na minutach niepewnej taryfy (maski historycznego wykonawcy), więc granice kosztów nie różnicują tu obu ocen. Pozostała rozbieżność to loty i zaokrąglenia. Różnicy nie przypisuję w całości lotom.

![PnL i G](student_soft_target_paired_comparison_20261113_figs/economics.png)

Ścieżki equity każdego foldu: [f0.25_h0](student_soft_target_paired_comparison_20261113_figs/equity_f0p25_h0.png), [funl_h0](student_soft_target_paired_comparison_20261113_figs/equity_funl_h0.png).

## Wniosek: ile wniósł soft target

- **funl_h0 (gęsty, chmura szeroka).** Soft target zmienił zachowanie w spójnym kierunku, niezależnie od liczby epok:
  - mniej zmian pozycji;
  - wyższa precyzja zdarzeń kosztem recall;
  - lepsza zgodność z zamierzoną chmurą q_val (KL, D_B, A) przy niezmienionej lub lekko gorszej zgodności minutowej z twardym harmonogramem;
  - wolniejsza utrata kapitału (G/doba +0,026, 9/9).

  Oba warianty nadal tracą praktycznie cały kapitał w każdym bloku. To poprawa imitacji i kształtu prawdopodobieństw bez poprawy ekonomii.
- **f0.25_h0 (rzadki, chmura prawie one-hot).** Soft target prawie nie zmienia celu, więc nie ma czego wnieść. Niższe średnie J w A wynika z innej liczby epok (5 vs 2). Przy tej samej epoce soft jest nieco gorszy, a w A traci więcej pieniędzy przez więcej transakcji.
- **Ograniczenia wniosków:**
  - jeden seed;
  - wybrana historycznie epoka;
  - 9 skorelowanych foldów;
  - walidacja developmentowa z cechami wybranymi na tym samym okresie.

  Bez nowej zgody nie ma kolejnych kroków.

## Wydajność i zasoby

| Etap | Czas | Zasoby |
| --- | --- | --- |
| Plan (CPU) | 32 s | — |
| Rekonstrukcja hard: 45 fold-epok, GPU RTX 4060 Laptop, torch 2.14.1+cu130, `device_fused`, bf16 | 7 min 50 s (trening 436 s, czyli 9,7 s / fold-epokę) | VRAM do 1,34 GB, 0 pominiętych kroków, 0 OOM |
| Predykcje i wykonanie: 99 wariantów, 81 inferencji | 2 min 6 s | GPU: inferencja; CPU: replay |
| q_val: 18 bloków, joint v2 | około 12 s (inferencja 0,005–0,13 s na blok) | CPU |
| Porównanie: 18 bloków | 10 s | CPU (NumPy / Numba) |
| Raport i wykresy | poniżej 1 min | CPU (matplotlib) |

Szacunek z planu (7,6 min GPU, ze zmierzonych czasów starego runu) był trafny. Nie ustawiono limitu czasu i nie powtarzano poprawnych fitów.

## Testy

- `tests/test_student_soft_target_paired.py`: 17 testów, w tym lokalny test q_val na prawdziwych danych.
- Razem z testami pilotażu, refitu, expanding, market-only, target engineering i perf_policy: **174 zaliczone, 2 pominięte**. Oba pominięte testy pochodzą spoza tego etapu.
- Pełnego zestawu repo nie uruchamiałem. Wcześniej wyglądał tak: 501 zaliczonych, 5 pominiętych, 11 niezaliczonych (9 przez brak optuna / pymoo w `.venv-nn`, 2 w featgen_v4_campaign / plan.json). Nie nazywam go zielonym.

## Odtworzenie (PowerShell)

```powershell
scripts\run_student_soft_target_paired.ps1 -Tests
scripts\run_student_soft_target_paired.ps1 -Plan
scripts\run_student_soft_target_paired.ps1 -ReconstructHard   # wznawia; nie przekracza 45 fold-epok
scripts\run_student_soft_target_paired.ps1 -Predict           # odmawia, gdy predykcje są już zamrożone
scripts\run_student_soft_target_paired.ps1 -QVal
scripts\run_student_soft_target_paired.ps1 -Compare
scripts\run_student_soft_target_paired.ps1 -Report            # tylko zapisane artefakty, bez fitów
```
