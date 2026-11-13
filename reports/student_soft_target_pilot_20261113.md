# Pilotaż Studentów: twardy target vs miękki target pozycji (2026-11-13)

Protokół `student_soft_target_pilot_v1`. Instrukcja: `TRILEVELOPTTRADER_SOFT_TARGET_STUDENT_PILOT_20261113.md` w wersji 1, zgoda użytkownika z 2026-11-13.
- Kontrakt: [docs/student_soft_target_pilot_contract.md](../docs/student_soft_target_pilot_contract.md).
- Config: `configs/student_soft_target_pilot_v1.json`.
- Kod: `students/market_only/soft_pilot.py` i `soft_pilot_report.py` w commicie `7cb61bd`, zapisanym i wypchniętym przed pierwszym fitem.
- Wyniki: `data/results/students/soft_target_pilot/pilot_20261113/`, poza gitem.
- Tabela maszynowa: [student_soft_target_pilot_20261113_table.json](student_soft_target_pilot_20261113_table.json) / `.csv`.
- Wygenerowane tabele: [student_soft_target_pilot_20261113_tables.md](student_soft_target_pilot_20261113_tables.md).
- Wykresy: `student_soft_target_pilot_20261113_figs/`.

> **Kontynuacja (2026-11-13, instrukcja v2):** brakujące predykcje hard odtworzono (18 modeli, REPRODUCED 18/18), a porównanie sparowane z PnL jest w [student_soft_target_paired_comparison_20261113.md](student_soft_target_paired_comparison_20261113.md). Poniższy raport v1 zostaje jako historia.

## Status (osobno dla trzech części)

| Element | Status |
| --- | --- |
| Treningi soft | **COMPLETE**: 18/18 modeli (2 Oracle'e × 9 foldów), 117 nowych fold-epok z pułapu 270, 0 pominiętych kroków, 0 OOM |
| Porównanie J (hard vs soft) | **COMPLETE**: baseline hard porównywalny (sygnatury wejść i fitu, LR, seed, ponownie przeliczony wspólny stopping); J hard z rekordów wybranej wspólnej epoki |
| Porównanie ekonomii | **NIEKOMPLETNE**: ekonomia soft policzona dla 18/18 bloków; ekonomia hard **NOT_AVAILABLE** (powód niżej). Nie ma sparowanego porównania PnL. |

Nie zrobiono:
- końcowego refitu na całym developmencie;
- odczytu ani oceny holdoutu;
- hard fitów;
- strojenia τ, zakresu, cech, modelu ani wykonawcy.

## Ustawienia (bez zmian względem baseline'u poza targetem)

- **Nauczyciele:** f0.25_h0 (rzadki, około 9 zmian referencji na blok walidacji) i funl_h0 (gęsty, 3–7 tys. zmian na blok). Każdy ma własny zamrożony BASE+ z `d511f4fafd7e`: odpowiednio 45 i 54 kolumny, 2 013 395 i 2 062 643 parametry.
- **Receptura:** GRU W16, szerokość 456, 2 warstwy. AdamW z LR 3e-4, warm-up 5 %, cosine do 3e-6 na horyzoncie 15 epok. Batch efektywny 256, bf16, `device_fused`, clip 1, seed 37.
- **Foldy:** 9 foldów expanding (180d / 30d / 30d, `end_anchored`), takie same jak w `refit_20261112`. Preprocessing liczony na wierszach treningowych foldu.
- **Wiersze treningowe:** identyczne jak w baseline. Waga 1 na minutę, bez wag klas, oversamplingu, progów i histerezy.
- **Target soft:** zatwierdzony joint v2, czyli wspólny rozkład uporządkowanych przesunięć liczony forward–backward. Polityki `continuous_shift_score_v2` i `funding_boundary_adverse_order_v2`, gorsza z dwóch taryf, mtm_v2.
- **Zakres przesunięć i τ:** ±15 min oraz **τ = 0,001 wspólne. Obie wartości to nasze jawne decyzje planistyczne. τ nie było strojone i nie jest dowiedzionym optimum.** Skala jest jedna dla obu Oracle'i i wszystkich foldów.
- **Etykiety:** liczone **osobno dla każdego foldu**, na jego własnej referencji treningowej i na rynku [początek historii, koniec treningu). Eksport pełnego developmentu nie był cięty.
  - Wszystkie 18 przeszły bramkę COMPLETE.
  - Błąd masy ≤ 1e-9; float32 nieujemne.
  - Wyrównanie z `labels.reference_side` jest dokładne, a klasa źródła równa twardym y.
  - Udział minut z miękką etykietą: f0.25_h0 0,4 %, funl_h0 88–90 %.
- **Stopping:** wspólny dla 9 foldów danego Oracle'a, na średnim J walidacji liczonym względem twardej referencji walidacji, tą samą metryką co wcześniej. Reguła: min, patience 3, min_delta 0, pułap 15. Soft loss nie był kryterium.
- **Ekonomia:** ten sam wykonawca co baseline (`evaluate.evaluate_prediction`). Nieograniczone otwarcia, fizyczny hold 1 min, replay mtm_v2, każdy blok od FLAT / 10 000 USDC.
  - Polityki kosztów target engineering kształtują wyłącznie q; księgowania nie zmieniano.
  - Predykcje wybranej wspólnej epoki zapisano z sha256 przed wykonaniem i sprawdzono po nim.
  - J przeliczone z zapisanych predykcji jest **identyczne** z J zapisanym w kalibracji (18/18).

## Wyniki: J (niżej = lepiej)

| Oracle | wspólna epoka hard / soft | średnie J hard | średnie J soft | średnia Δ (sd) | foldy soft niżej / wyżej |
| --- | --- | ---: | ---: | ---: | --- |
| f0.25_h0 | 2 / 5 | 0,7712 | 0,7655 | −0,0056 (0,0181) | 5 / 4 |
| funl_h0 | 3 / 2 | 0,4711 | 0,4584 | −0,0127 (0,0060) | 9 / 0 |

![Wspólne krzywe J](student_soft_target_pilot_20261113_figs/j_curves.png)
![Sparowane J](student_soft_target_pilot_20261113_figs/paired_j.png)

**funl_h0:** soft ma niższe J we wszystkich 9 foldach, o 0,0065–0,0209. Spadek J wynika z wyższego F1_TOL5 (+0,029) i precyzji (+0,038). Model soft generuje mniej zmian pozycji: średnio −1 080 na blok, w tym −961 dodatkowych. Kosztem jest niższy recall (−0,028), więcej pominiętych zmian referencji (+119) i nieco gorsze L_position (+0,0035 w 8/9 foldów).

**f0.25_h0:** średnio J niższe o 0,0056, ale kierunek zmienia się między foldami (5 niżej, 4 wyżej), a rozrzut (sd 0,018) jest większy niż średnia różnica. F1_TOL5 jest bliskie zera w obu ramionach: trafionych zmian średnio 0,4 dla hard i 0,8 dla soft, przy 8–9 zmianach referencji na blok. Spadek J pochodzi głównie z L_position. **Soft daje więcej zmian pozycji w 8/9 foldów**: średnio 449 wobec 331 dla hard, około 50× więcej niż referencja. Przy 9 foldach i jednym seedzie różnica nie ma ustalonego kierunku.

![Dodatkowe zmiany](student_soft_target_pilot_20261113_figs/extra_changes.png)

Pełne tabele per fold (J, L_position, F1, precision/recall, trafione / pominięte / dodatkowe zmiany, J wykonane) są w [tabelach](student_soft_target_pilot_20261113_tables.md). J wykonane jest równe J surowemu w 18/18 blokach: zero odmów i różnic pozycji.

## Wyniki: ekonomia walidacji

| Oracle | soft: średni PnL bloku | soft: średnie opłaty bloku | soft: średnio otwarć | bloki z PnL > 0 | hard |
| --- | ---: | ---: | ---: | --- | --- |
| f0.25_h0 | −2 889 USDC | 3 006 USDC | 404 | 0/9 | NOT_AVAILABLE |
| funl_h0 | −9 994 USDC | 10 089 USDC | 9 180 | 0/9 | NOT_AVAILABLE |

![Ekonomia soft](student_soft_target_pilot_20261113_figs/economics_soft.png)

- **Bloki są niezależne.** Każdy z 9 bloków to osobny rachunek od 10 000 USDC. Suma ich PnL (f0.25_h0 −26 001, funl_h0 −89 950 USDC) jest sumą restartowanych rachunków, nie ciągłym portfelem.
- **funl_h0:** każdy blok traci praktycznie cały kapitał przez opłaty. Prawie każde otwarcie jest odwróceniem, MDD ≈ −100 %.
- **f0.25_h0:** opłaty wynoszą 1,8–5,5 tys. USDC na blok; referencja otwiera 7 pozycji na blok.
- **Ekonomia referencji walidacji** (to samo księgowanie, wiedza z przyszłości bloku) jest w tabeli maszynowej (`ref_pnl_usdc`). Ma inny charakter niż wynik przyczynowego Studenta.

**Powód NOT_AVAILABLE dla hard:**
- Kalibracja `refit_20261112` zapisała w każdym foldzie tylko `last.pt`, czyli stan po epoce 5 (f0.25_h0) i 6 (funl_h0).
- Brak checkpointu i predykcji wybranej wspólnej epoki: 2 dla f0.25_h0 i 3 dla funl_h0.
- `last.pt` innej epoki, indywidualnie najlepsza epoka foldu ani model końcowy całego developmentu (znający dane po walidacji) nie zastępują brakującego artefaktu.
- **Z tego pilotażu nie wynika więc, czy soft poprawia ekonomię względem hard.** Jednostronne liczby soft nie są dowodem poprawy ani pogorszenia.

## Interpretacja i ograniczenia

- **Porównanie dotyczy targetu przy ustalonych cechach.** Zestawy BASE+ wybrano wcześniej na developmencie zawierającym te walidacje, więc nie jest to niezależna walidacja całego procesu.
- **J pozostaje metryką z tolerancją TOL5** względem twardej referencji. Nie jest równoważne miękkiej etykiecie i nie było zmieniane.
- **Wartości treningowej hard CE i soft CE nie porównujemy**, bo dotyczą innych rozkładów docelowych.
- **To nie są losowe repliki.** Jeden seed i 9 foldów expanding na tym samym developmencie to 18 skorelowanych porównań. Raportujemy rozrzut i zgodność kierunku, bez testu istotności i bez progu sukcesu.
- **Mniej transakcji to nie przewaga.** Poprawa J w funl_h0 przy dalszej utracie kapitału przez opłaty oznacza poprawę imitacji, nie ekonomii.
- **Zmiana wybranej epoki** (f0.25_h0: 2 → 5, funl_h0: 3 → 2) wynika z tej samej reguły, nie z dobierania.

## Co byłoby potrzebne do uzupełnienia porównania ekonomii (wymaga osobnej decyzji)

Potrzebne są predykcje hard z wybranych wspólnych epok, tzn. 2 dla f0.25_h0 i 3 dla funl_h0, dla 18 foldów. Wymagałoby to ponownego treningu 18 modeli hard od zera tą samą recepturą do tych epok, z zapisem wag każdej epoki (`epoch_weights=True`).
- **Koszt:** szacunkowo 2 × 9 + 3 × 9 = 45 fold-epok, około 8 minut GPU.
- **Kontrola:** zgodność odtworzonego J z zapisanymi krzywymi hard.

To dodatkowe hard fity, wyłączone z obecnej zgody, więc nie były uruchamiane.

## Wydajność i odtwarzalność

- **Sprzęt i oprogramowanie:** RTX 4060 Laptop (sterownik 621.14), torch 2.14.1+cu130, `.venv-nn`, `device_fused` bf16, EcoQoS wyłączony (`high_qos`). Builder etykiet działał na CPU (Numba, 16 wątków) przed treningiem, nie równolegle z nim. GPU nie było używane do etykiet.

| Etap | Czas |
| --- | --- |
| plan (dane, audyt hard, 36 referencji z cache) | 35 s |
| 18 zestawów etykiet (joint 0,02 s / fold f0.25_h0; 0,55–1,21 s / fold funl_h0) | 44 s z wczytaniem danych |
| kalibracja soft f0.25_h0 (8 wspólnych epok, 72 fold-epoki) | 11,7 min |
| kalibracja soft funl_h0 (5 wspólnych epok, 45 fold-epok) | 7,3 min |
| fold-epoka (trening + pełna walidacja + zapis wag) | mediana 9,6 s (5,5–14,2 s), szczyt VRAM 1,34 GB |
| ocena 18 bloków (predykcje, J, replay) + raport | 49 s |

Plan zakładał 4–15 wspólnych epok na Oracle'a. Rzeczywista liczba to 8 i 5, czyli 117 fold-epok wobec scenariuszy 72 / 108 / 270.

Komendy:

```powershell
.\scripts\run_student_soft_target_pilot.ps1 -Tests
.\scripts\run_student_soft_target_pilot.ps1 -Plan
.\scripts\run_student_soft_target_pilot.ps1 -Labels
.\scripts\run_student_soft_target_pilot.ps1 -Fit
.\scripts\run_student_soft_target_pilot.ps1 -Evaluate
.\scripts\run_student_soft_target_pilot.ps1 -Report
```

## Testy

- `tests/test_student_soft_target_pilot.py`: 15 testów zaliczonych. Razem z testami refitu, expanding, market_only, target engineering (v1 i joint) oraz perf_policy: 154 zaliczone, 2 pominięte w testach spoza pilotażu (brak lokalnych danych).
- Pokrycie:
  - float q przez TrainData, micro-batch i loss;
  - one-hot = hard (strata, gradient, całe epoki);
  - waga 1;
  - wagi wybranej wspólnej epoki wszystkich foldów (różne od `last.pt`);
  - wznowienie w środku epoki daje wynik bitowo równy przebiegowi bez przerwy;
  - fit soft nie wznawia `last.pt` hard;
  - reguły artefaktów hard;
  - zakres 2 × 9 = 18 oraz τ i ±15 jako decyzje planistyczne;
  - brak ścieżki final / holdout;
  - zmiana rynku po train_end nie zmienia etykiet foldu.
- Pełnego zestawu repo w tym etapie nie uruchamiano. Wcześniejsze braki `optuna` / `pymoo` w `.venv-nn` i dwa nierozstrzygnięte testy `featgen_v4_campaign` pozostają bez zmian.

## Granica

Etap zakończony. Bez nowej decyzji użytkownika nie uruchamiam:
- dodatkowych hard fitów;
- końcowych refitów;
- holdoutu;
- innych Oracle'i;
- zmiany τ, zakresu ani wykonawcy.
