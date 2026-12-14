# Meta-badanie v6: podsumowanie

**Status:** zatrzymane decyzją użytkownika 2026-12-14 o 20:17 (czas warszawski). Badanie liczyło się od 02:16 do 20:18.

- **Wykonano:** 71 z 100 zatwierdzonych prób (t00–t70). Próba t71 została zaproponowana, ale jej nie liczono:
  koordynator zatrzymano w trakcie przygotowania t71, przed startem przebiegów ziaren.
- **Sprawdzenia końcowego nie wykonano** (5 najlepszych prób × ziarna 39, 40, 41).
- **Dalszy plan:** 10 najlepszych prób ([meta6_top10.json](meta6_top10.json)) zostanie próbami startowymi
  następnego badania. Ma ono już mieć relaksację Lagrange'a w Wyroczni i budowę drzew na GPU, jeśli pomiary pokażą,
  że te zmiany przyspieszają.

## Przebieg

- **Pochodzenie prób:** 5 prób startowych z v5, 20 punktów LHS i 46 prób TPE.
- **Wynik próby:** średni SQN ziaren 37 i 38. Próba z niedopuszczalnym ziarnem dostaje −1. Takich prób było 11,
  w tym t70 z odrzuconymi etykietami.
- **Symulator:** odtwarzanie na krzywych wypełnień PPO (`exec_model curve`).
- **Przerwa:** laptop spał od 04:41 do 10:26 (polecenie uśpienia, a nie bezczynność). Koordynator po wybudzeniu
  liczył dalej; wyniki są deterministyczne.

## Poprawki planu (`plan_amendments.json`)

Każda poprawka obowiązywała od wskazanej propozycji. Przed każdą `--amend` sprawdził, że wszystkie wcześniejsze
propozycje TPE się odtwarzają.

| Od próby | Zmiana | Skutek |
|---|---|---|
| t42 | TPE `multivariate=True, group=True` | Brak. Optuna 5.0 przy jednym celu i tak używa TPE wielowymiarowego, a propozycja t42 była identyczna co do bitu. |
| t56 | Niedopuszczalna próba trafia do TPE jako najgorszy dopuszczalny wynik minus 1 (wcześniej stała −1, lepsza od 13 prawdziwych wyników). | t42–t49 dały od −1,0 do −1,6. Od t56 pojawiły się m.in. t57 (+0,486, 3. miejsce) i t67 (+0,06). |
| t68 | 9 wątków selekcji na przebieg ziarna zamiast 6 (poprawka techniczna, bez wpływu na wartości) | Pomiar przed zmianą: CPU średnio 37,5%. |

Przestoje przy poprawkach wyniosły od 30 s do 2,5 min. Tylko przy pierwszej poprawce przerwano liczącą się próbę
(t41), co kosztowało 2 minuty. Czasy prób są w [meta6_run_timing.csv](meta6_run_timing.csv), stan na t65.

## 10 najlepszych prób

| # | próba | pochodzenie | średni SQN | ziarno 37 | ziarno 38 | f | h_min | τ | W |
|---|---|---|---|---|---|---|---|---|---|
| 1 | t01 | t09 z v5 | +0,640 | +0,818 | +0,461 | 0,244 | 594 | 1,48e-03 | 52 |
| 2 | t00 | t70 z v5 | +0,545 | +0,530 | +0,559 | 59,02 | 6 | 6,58e-05 | 51 |
| 3 | t57 | TPE | +0,486 | +0,689 | +0,283 | 0,603 | 10 | 1,01e-05 | 42 |
| 4 | t14 | LHS | +0,321 | +0,393 | +0,250 | 1,670 | 239 | 1,25e-05 | 4 |
| 5 | t16 | LHS | +0,207 | +0,219 | +0,195 | 6,453 | 394 | 1,13e-04 | 48 |
| 6 | t04 | t55 z v5 | +0,158 | +1,042 | −0,726 | 487,8 | 3 | 2,53e-05 | 43 |
| 7 | t13 | LHS | +0,157 | +0,384 | −0,070 | 2,501 | 159 | 8,10e-03 | 19 |
| 8 | t29 | TPE | +0,142 | +0,271 | +0,012 | 5,101 | 97 | 6,16e-05 | 58 |
| 9 | t52 | TPE | +0,140 | +0,570 | −0,291 | 0,089 | 4 | 2,26e-05 | 22 |
| 10 | t17 | LHS | +0,094 | +0,285 | −0,097 | 0,283 | 711 | 1,98e-02 | 52 |

Wszystkie 10 prób mają tryb f skończony. Dokładne wartości (hex) i `teacher_id` są w `meta6_top10.json`.
