# Meta-badanie v7 (etap 1, cel SQN): plan

Status: URUCHOMIONE 2026-12-14 (decyzja użytkownika „Tak” 2026-12-14 22:01 czasu warszawskiego). Budżet: patrz niżej.

## Co to jest

Następne badanie etapu 1 po zatrzymanym v6 ([meta6_plan.md](meta6_plan.md), [reports/meta6_summary.md](../reports/meta6_summary.md)).
Sterownik `python -m trilevel_v1.extopt.meta7`, config `configs/meta7_v1.json`, katalog
`data/results/trilevel/trilevel_meta_v7`.

## Zmiany względem v6

| Część | v6 | v7 |
|---|---|---|
| Oracle | dokładny (`oracle_budget.solve_family`, pełny przebieg na każde otwarcie) | relaksacja Lagrange'a (`oracle_lagrange.solve_lagrange`): największa osiągalna liczba otwarć ≤ K; tryb bez limitu = przebieg z karą 0, czyli dokładne optimum bez limitu |
| Ścieżki Oracle'a | wspólne z v5 (`trilevel_meta_v5/references`) | osobno: `trilevel_meta_v7/references_lagrange`, te same sprawdzenia co dokładna ścieżka (replay = cel solvera, minimalne trzymanie, liczba ≤ K) i certyfikat Lagrange'a w rekordzie |
| Start | top 5 z v5 + 20 punktów LHS, potem TPE | **top 10 z v6** ([reports/meta6_top10.json](../reports/meta6_top10.json), parametry z księgi v6), potem 20 punktów LHS (ziarno 39), potem TPE |
| Wątki selekcji | 6, od t68 9 | 9 na przebieg ziarna, 2 przebiegi naraz (18 z 20 wątków) |
| Reguła TPE dla niedopuszczalnych prób | od t56: najgorszy dopuszczalny wynik minus 1 | od początku |

Bez zmian (decyzje v6): cel SQN (średnia ziaren 37 i 38, ziarno niedopuszczalne → −1), przestrzeń parametrów,
etykiety, selektor rund (drzewa na CPU; GPU odrzucone 2026-12-14), Student, odtwarzanie na krzywych wypełnień PPO,
sprawdzenie końcowe (top 5 × ziarna 39, 40, 41). Kod v6 (`meta6.py`) nie jest edytowany; `meta7.py` go konfiguruje.

## Decyzje użytkownika

- 2026-12-14 20:47 (karta decyzji): nowy Oracle wchodzi do następnego study w obecnej postaci; mniej otwarć niż K
  jest w porządku (20:18); różnice tylko z float32 akceptowalne, różnice z błędów kodu nigdy (19:37).
- 2026-12-14 20:37: drzewa zostają na CPU.
- 2026-12-14 22:01: start: top 10 jako próby startowe, nowy Oracle, 9 workerów na ziarno, obliczenia lokalnie.
- Budżet: start z `--total 10` objął tylko 10 prób startowych.
- 2026-12-14 22:32: po 10 próbach startowych **20 losowych punktów**, potem TPE, **łącznie 100 prób**. Punkty losowe
  to hiperkostka łacińska jak w v6, ze świeżym ziarnem 39, bo losowanie v6 (ziarno 38) zawiera 4 próby startowe.
  Dopisane do zapisanego planu poleceniem `--extend-startup` (t10–t29), a potem wznowienie z `--run --total 100`.
- 2026-12-15 11:48: 100/100 prób zakończone, lider t20 (punkt losowy) +0,834 (f 103,9, h_min 526, τ 9,64e-04, W 5).
- 2026-12-15 14:22: decyzja użytkownika: **jeszcze 25 prób TPE**, łącznie 125. Wznowienie z `--run --total 125`
  (log `meta7_run_20261215c.log`). Sprawdzenie końcowe (top 5 × ziarna 39–41) dopiero po nich.

## Ponowne użycie przebiegów v6

Przebieg ziarna jest czystą funkcją (etykiety, ziarno, kod). Klucz etykiet zawiera sha256 pliku ścieżki Oracle'a.
Gdy klucz etykiet próby v7 jest równy kluczowi v6 tego samego nauczyciela, przebiegi ziaren v6 są kopiowane
(`reused` w `result.json`), a nie liczone od nowa. Kod przebiegu ziarna jest ten sam.

Sprawdzenie przed startem (laptop, 2026-12-14): dla 9 z 10 prób startowych plik ścieżki Lagrange'a jest identyczny
co do bajtu z dokładną ścieżką v6 (sha256 równe). Wyjątek: t17 (f 0,283, h_min 711, K 166) – Lagrange daje 165 otwarć
(BELOW_TARGET, liczby 166 nie osiąga żadna kara), więc t17 liczy się od nowa. Czas Oracle'a: 0,3–7 s na próbę.
