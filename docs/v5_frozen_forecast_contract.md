# Kontrakt: mała poprawka do zamrożonej prognozy BASE+ (`v5_frozen_forecast_v1`)

Instrukcja `TRILEVELOPTTRADER_TEST_ZAMROZONEJ_PROGNOZY_BASE.md`. Config `configs/v5_frozen_forecast_v1.json`
(zamrożony przed pierwszym wynikiem), kod `src/trilevel_v1/featgen/v5fz.py` (silnik) i `v5fz_run.py` (sterownik),
skrypt `scripts/run_v5_frozen_forecast.ps1`, testy `tests/test_v5_frozen_forecast.py`, wyniki
`data/results/featgen/v5_frozen_forecast/` (poza Gitem), tabele `reports/v5_frozen_forecast/`.

## 1. Pytanie i zakres

Czy cechę o znanym wkładzie da się wybrać częściej, gdy konkurują z nią niezależny szum i możliwość niedodawania
niczego. Porównujemy dwie kompletne procedury na tych samych losowaniach. Zakres nie obejmuje Studentów, nowych
targetów Oracle'a, TPE, kampanii 216 ani podmiany produkcyjnego sterownika v5. Reguły poniżej wydają budżet tej
próby; nie są bramką dla generatorów.

## 2. Wspólna referencja

Commit odniesienia `b81aaf9`, ścieżka `full`. BASE25 na `base-2.1-mc` (seed naprawy 37), τ = 0,001, W = 15, pięć
foldów, zapisane 8 192 minuty treningu i 2 048 walidacji na fold, ta sama maska, development do 2026-08-01. W każdym
foldzie zwykła referencja v5 (`mch.V5Fold`, czyli `metric5.Stage`) jest budowana raz na target treningowy:

- `F_ctrl = F0 + D_X`; trening `F0_tr + ctrl[9][-1]`, walidacja `F0_v + ctrl[10][-1]`; FLAT = 0, dwa logity.
- `FrozenFold` odtwarza sumy strat kontrolnych na treningu i walidacji i odmawia pracy, gdy nie są identyczne.
- Obie metody mają ten sam `L_control` (sprawdzane przy każdej ocenie) i tę samą prognozę pustego dodatku.

| Metoda | Kontrola | Z kandydatem |
|---|---|---|
| `v5` | F0 + D_X | F0 + korekta drzewiasta z X i Z (`mch.V5Fold.eval`, bez zmian) |
| `fz` | to samo F0 + D_X | F_ctrl + mała poprawka zależna od Z |

## 3. Mała poprawka (`v5fz-corr-1.0`) — jeden wariant, bez strojenia

1. **Skala.** Każda kolumna Z: `2 · (n_mniejszych + 0,5 · n_równych) / n_skończonych − 1` względem skończonych
   wartości treningu; ta sama mapa w walidacji i po przesunięciach; brak → 0. Gdy trening ma i braki, i wartości,
   dochodzi wskaźnik braku pomniejszony o treningowy udział braków. Składowe stałe w treningu są pomijane, identyczne
   liczone raz.
2. **Wejścia.** Dla każdej składowej `z`: `z` oraz `z · (p_LONG − p_SHORT)` z zamrożonego F_ctrl w minucie odbiorcy.
3. **Model.** Na każdy z dwóch logitów suma wejść razy współczynniki, bez wyrazu wolnego. Trening: średnia
   trzyklasowa CE miękkiego targetu dla `F_ctrl + poprawka` plus `0,01 / 2 · Σ w²`, przy `Σ |w| ≤ 0,25` na logit.
4. **Solver.** Przyspieszony gradient z rzutem na kulę L1, start z zera, krok 1 / L, restart gradientowy; stop, gdy
   `L · max |P(Y − G / L) − Y| ≤ 1e-11`; ponad 20 000 iteracji to błąd `FitNotConverged`. Jeden kernel Numby
   z sumami sekwencyjnymi (wynik nie zależy od liczby wątków BLAS).
5. **Wynik.** `s_j = (L_ctrl − L_j) / L_ctrl` z sum pięciu foldów, `score = s_0 − max(0, s_1, s_2, s_3)`
   (`mch.combine_v5`). Cały Z z brakami jest przesuwany w pełnym bloku walidacji przed wyborem ocenianych minut;
   prognoza BASE+ i `p_LONG − p_SHORT` zostają w minucie odbiorcy. Pusty i stały blok dają dokładnie prognozę
   kontrolną i wynik 0.

Szczegóły techniczne zapisane w configu jako wartości wykonawcze (nie decyzje użytkownika): wartości nieskończone
liczone jak braki; „stała” = minimum równe maksimum na treningu; „identyczne” = bajtowo równe przekształcone składowe
treningu (zostaje pierwsza); wskaźnik braku dostaje oba wejścia jak każda składowa.

## 4. Losowania, decyzje, reguła transferu

- Scenariusze z `mch` / `v5pf`: `N` (0 / 0), `Pw` (0,008), `Ps` (0,025), `Rs` (0,025 → −0,025). Dwie cechy: znaki
  niezależnych procesów AR(1) o półokresie doby. Strumień `v5fz-proc-1.0`, materiał `{rule, teacher, real, role}`;
  192 realizacje na nauczyciela; plan sprawdza brak powtórzeń względem 24 (`mchoice-proc-1.0`) i 96 × 2
  (`v5pf-proc-1.0`).
- **Ps / Pw:** wybór właściwej cechy = wynik zaszytej > wynik niezależnej **i** > 0. Dodatni remis liczony osobno,
  nie jest rozpoznaniem. **N:** co najmniej jedna z dwóch cech > 0. **Rs:** wynik zaszytej < 0 oraz „mimo
  odwrócenia pokonuje szum i pusty dodatek”.
- Przedziały: 10 000 replik losowania całych realizacji, 95% percentylowe, jedna macierz losowań na nauczyciela
  (`v5fz-pair-1.0`).
- **Transfer na `funl_h0` (`v5fz-transfer-1.0`):** dolna granica 95% sparowanej różnicy `fz − v5` odsetka wyboru
  właściwej cechy w `Ps` > 0 **oraz** liczba realizacji `N` z szumem ponad zero w `fz` ≤ w `v5`. W przeciwnym razie
  stop po `f0.25_h0` z podaniem powodu (rozpoznawanie sygnału / wybór szumu / precyzja).

## 5. Kontrole

- Przed nowymi losowaniami (`--checks`): ścieżka `full` poprzedniej próby na realizacjach 0–2 (sumy foldów, s_0..s_3,
  kara, wynik) i zapisane oceny v5 z `fdf62d6` na realizacjach 0–2 obu nauczycieli; podmiana samego targetu
  walidacji nie zmienia współczynników; zmiana Z nie zmienia F_ctrl; pusty i stały blok.
- Po etapie 1 (`--verify`): realizacje 0 i 101 z cache oraz 57 bez cache równe bankowi.
- `--real`: pierwsza w zapisanej kolejności konfiguracja MA, ADX i RP (28 kolumn) na oryginalnym targecie; v5 równe
  zapisanemu rekordowi `v5_base`; czasy obu metod. To sprawdzenie działania i kosztu, nie selekcja.

## 6. Cache i wznowienie

F0 jest zapisywane na parę (target treningowy, fold) w `cache/` (klucz `metric5.Stage`: target, hash q treningu,
indeksy treningu i walidacji, BASE+, parametry, wersje). Scenariusze o wspólnym treningu (`Ps` i `Rs`) dzielą
dopasowanie. Jednostka banku to nauczyciel × realizacja; gotowa nie jest liczona ponownie.
