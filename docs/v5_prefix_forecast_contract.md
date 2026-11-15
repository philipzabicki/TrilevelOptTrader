# Kontrakt: v5 z korektą uczoną na prognozach z wcześniejszych minut (`v5_prefix_forecast_v1`)

Stan: 2026-11-15. Instrukcja `TRILEVELOPTTRADER_V5_PROGNOZY_Z_WCZESNIEJSZYCH_MINUT.md`. Config:
[`configs/v5_prefix_forecast_v1.json`](../configs/v5_prefix_forecast_v1.json) (zapisany przed wynikami). Kod:
`src/trilevel_v1/featgen/v5pf.py` (trzy ścieżki v5), `v5pf_run.py` (plan, sprawdzenia, etapy, bramka, koszty,
tabele), skrypt `scripts/run_v5_prefix_forecast.ps1`. Testy: `tests/test_v5_prefix_forecast.py`. Raport:
[`reports/v5_prefix_forecast_20261115.md`](../reports/v5_prefix_forecast_20261115.md), tabele
`reports/v5_prefix_forecast/`.

**Status:** to próba mechanizmu metryki v5: dwa warianty i jedna kontrola techniczna. Bez TPE, selekcji
sekwencyjnej, Studentów, nowych targetów Oracle'a i kampanii 216. Do żadnego sterownika nie dopisano bramki
akceptacji. `mch`, `metric5`, `gbdt5`, sterownik v5 i wyniki poprzednich prób pozostają bez zmian.

## 1. Decyzje użytkownika (z instrukcji)

- Cel: jedna metryka do oceny generatorów na różnych Oracle'ach. Punkt odniesienia to drzewiasta v5. Wariant
  rozwijamy na `f0.25_h0`, a na `funl_h0` sprawdzamy go bez zmian tylko po spełnieniu reguły z §4.
- Zakres: BASE25 na `base-2.1-mc` (seed naprawy 37), miękkie targety, τ = 0,001, W = 15, ta sama maska, granica
  2026-08-01, pięć foldów i zapisane próbki 8 192 / 2 048 (seed 37, `main`). Parametry v5, przesunięcia, pusty
  dodatek z wynikiem 0 i ranking bez zmian: `s_j = (L_control − L_j)/L_control` z sum pięciu foldów,
  `score = s_0 − max(0, s_1, s_2, s_3)`.
- Ścieżki (T0…T3 to posortowane indeksy treningu pocięte na cztery kolejne grupy po 2 048):

| Ścieżka | Prognoza F0 do nauki korekty | Wiersze obu korekt |
|---|---|---|
| `full` (dotychczasowa v5) | jedno dopasowanie na 8 192, prognoza na tych samych minutach | 8 192 |
| `ctl6144` (kontrola liczby wierszy) | to samo dopasowanie i te same prognozy | T1–T3 = 6 144 |
| `prefix` (proponowana) | F0(T0)→T1, F0(T0+T1)→T2, F0(T0+T1+T2)→T3 | T1–T3 = 6 144 |

- Walidacyjna prognoza F0 jest identyczna we wszystkich ścieżkach: pochodzi z modelu dopasowanego na 8 192 minutach.
  W obrębie ścieżki obie korekty dostają te same wiersze, prognozy bazowe, wagi i miękki target. Model z prefiksu
  dopasowuje wszystko na swoim prefiksie: granice 64 binów, początkowe logity i drzewa. Granice 32 binów korekty (X i
  Z) pochodzą z wierszy korekty danej ścieżki.
- Kontrola ze znaną odpowiedzią z `mch.py`: `q0 = 0,88 q + 0,12 u`, `q_test = q0 + a z v`, `v = (0, +1, −1)`. Cecha
  zaszyta i niezależna to znaki dwóch niezależnych procesów AR(1) o półokresie doby, oceniane osobno na tej samej
  kopii targetu. Przypadki: `N` (0 / 0), `Pw` (0,008 / 0,008), `Ps` (0,025 / 0,025, test główny), `Rs`
  (0,025 / −0,025).
- 96 sparowanych realizacji na nauczyciela. Strumienie RNG są nowe i rozłączne z wcześniejszymi 24 oraz między
  nauczycielami (`{rule v5pf-proc-1.0, teacher, real, role}`). Ścieżki cech sprawdzono w planie: nie ma powtórzeń.
- Pomiar podstawowy: wynik cechy zaszytej po przesunięciach jest wyższy niż wynik cechy niezależnej. Wygrana = 1,
  remis = ½, przegrana = 0. Obok podajemy przypadki, w których wynik zaszytej jest dodatni i wyższy od niezależnej.
  Niepewność liczymy bootstrapem całych realizacji: 10 000 replik, przedział percentylowy 95%. Wynik rozkładamy na
  etapy: podział drzewa → surowy błąd walidacji → wynik po przesunięciach.
- **Reguła tej próby (bramka budżetu, nie próg akceptacji):** etap `funl_h0` uruchamiamy, gdy dla `Ps` na
  `f0.25_h0` dolna granica 95% trafności ścieżki `prefix` przekracza 0,5 **i** dolna granica średniej sparowanej
  różnicy `w_prefix − w_full` przekracza 0. W przeciwnym razie kończymy po `f0.25_h0`. Po fakcie nie szukamy
  innego podziału ani innej głębokości drzew.

Wartości wykonawcze (`execution_values_20261115` w configu, zapisane przed wynikami): 10 000 replik i jedna macierz
losowań na nauczyciela. Odtworzenie obejmuje realizacje 0–2 dawnej reguły procesów (48 rekordów, równość dokładna).
Test wycieku: fold 3 `f0.25_h0`, klasa 0,025, targety T2+T3 albo samego T3 zastąpione rozkładem jednostajnym.
Brzmienie werdyktu przeniesienia: instrukcja nie określa liczbowo „odczuwalnego pogorszenia”, więc każdą ujemną dolną
granicę traktujemy zachowawczo jako „przedział dopuszcza pogorszenie”. Sam próg pozostaje pytaniem do użytkownika.

## 2. Sprawdzenia (przed nowymi losowaniami; `checks.json`)

1. Ścieżka `full` odtwarza zapisane rekordy v5 z `fdf62d6` (`metric_choice/bank/controls.jsonl`): `s_0…s_3`,
   karę i wynik końcowy, z równością dokładną.
2. Zmiana targetów T2/T3 nie zmienia prognoz T1, a zmiana T3 nie zmienia prognoz T1 ani T2 (bitowo).
3. Każdy wiersz z prognozą z prefiksu jest późniejszy niż ostatni wiersz dopasowania. Sprawdzamy to po indeksach w
   każdej jednostce.
4. Hash walidacyjnej prognozy F0 jest równy we wszystkich ścieżkach (inaczej błąd). Hash wierszy `ctl6144` jest równy
   hashowi `prefix`, a obie korekty ścieżki używają tych samych tablic.

## 3. Artefakty

`data/results/featgen/v5_prefix_forecast/` (poza Git) zawiera: `plan.json`, `checks.json`, `bank/stage1.jsonl`,
`bank/stage2.jsonl` (jedna linia na realizację: rekordy 4 przypadki × 2 cechy × 3 ścieżki, sumy foldów,
diagnostyka modeli prefiksowych), `gate.json`, `costs.json`, `stageN_runs.json` (czas, szczyt RSS), `cache/`
(prognozy bazowe; klucz: sygnatura nauczyciela, BASE+, target treningowy, indeksy, podział, wersje) i `logs/`.
Zakończona jednostka nie jest liczona ponownie. Zmiana configu po zamrożeniu planu oznacza odmowę startu.

## 4. Granice

Wyniki dotyczą typu i siły sygnału z tej konstrukcji (wolny znak, stała amplituda) oraz jednej historii rynku.
Zmiana metryki w sterowniku, pilot selekcji i wybór metryki dla kolejnych Oracle'i wymagają osobnej decyzji
użytkownika.
