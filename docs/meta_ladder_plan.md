# Usprawnienie study etapu 1: drabinka ziaren, model gaussowski, ograniczenia w TPE

Stan: **projekt, nic nie uruchamiane** (decyzja użytkownika 2026-12-15 20:35 Warszawa: „Bierzemy t00 i idziemy
z nim dalej, ale przed tym chcę dopracować study tego etapu bez puszczania nowego”).
Podstawa: wyniki meta v7 ([meta7_plan.md](meta7_plan.md)), model gaussowski `scripts/meta7_gp_rank.py`
(`reports/meta7_gp_rank.json`) i jego objaśnienie (strona „Jak działa model gaussowski na danych meta v7”).

## Co pokazała v7

- Szum jednego ziarna ±0,69 SQN, średniej z 2 ziaren ±0,49; prawdziwe różnice między próbami ±0,57.
- Lider z 2 ziaren (t20 +0,834) załamał się na ziarnach 39–41; t00 (+0,640 → +0,364 na 5 ziarnach) utrzymał się.
- Model gaussowski zapisany przed sprawdzeniem przewidział oba wyniki (t20 miejsce 11, t00 miejsce 3).

## Decyzje użytkownika (2026-12-15 21:34 Warszawa)

1. **Drabinka ziaren 1 → 2 → 4** (pomysł użytkownika: start od 1 ziarna).
   - Każda próba zaczyna od 1 ziarna (37).
   - Drugie ziarno (38), gdy wynik z pierwszego jest w górnej połowie dotychczasowych prób.
   - Ziarna 3 i 4 (39, 40 — do potwierdzenia, patrz otwarte pytania), gdy średnia z 2 ziaren jest „blisko lidera”.
   - Niedopuszczalne ziarno kończy drabinkę od razu.
2. **Model gaussowski w dwóch miejscach, tylko jako ocena:**
   - w trakcie study: powiadomienie po każdej próbie pokazuje obok surowego wyniku wynik wygładzony;
   - po study: top N do końcowego sprawdzenia na nowych ziarnach wybiera model.
   TPE i drabinka działają na surowych średnich.
3. **Sampler zostaje TPE.** Sampler oparty na modelu gaussowskim — na przyszłość (lista poniżej).
4. **Niedopuszczalność jako ograniczenie TPE** (`constraints_func` Optuny) zamiast reguły „najgorszy dopuszczalny
   minus 1”: dopuszczalna próba zawsze ma pierwszeństwo, wśród niedopuszczalnych TPE widzi miarę naruszenia.
   Zapis wyniku (−1) i wybór lidera bez zmian.

## Symulacja drabinki na danych v7 (2026-12-15)

Symulacja `scripts/meta7_ladder_sim.py` na zapisanych wynikach v7 (kolejność prób jak w v7, TPE nie reaguje inaczej — to jej
ograniczenie). Lider = najlepsza bieżąca średnia. „Blisko lidera” = średnia z 2 ziaren ≥ lider − δ.
Ziarna 39/40 znane tylko dla t00, t20, t01; dla pozostałych prób na szczeblu 3 symulacja zostawia średnią z 2 ziaren.

| δ (× 0,49) | przebiegi ziaren (v7: 250) | próby na szczeblu 4 ziaren |
|---|---|---|
| 0 | 207 (83%) | 5 |
| 0,5 | 221 (88%) | 12 |
| 1,0 | 265 (106%) | 34 |
| 1,5 | 297 (119%) | 50 |
| 2,0 | 309 (124%) | 56 |

Około 53 ze 125 prób kończy na 1 ziarnie. W każdym wariancie t20 na 4 ziarnach spada do ok. −0,05 (ziarna 39, 40),
a t01 odpada (ziarno 40 niedopuszczalne).

## Otwarte pytania (czekają na użytkownika)

1. Próg „blisko lidera” (δ).
2. Które ziarna na szczeblu 4: 39 i 40 (wtedy końcowe sprawdzenie potrzebuje nowych ziaren, np. 41–43), czy nowe.
3. Równoległość: v7 liczyło 2 ziarna jednej próby naraz (2 × 9 workerów). Na szczeblu 1 jest jedno ziarno, więc
   oszczędność przebiegów nie przechodzi sama w oszczędność czasu. Możliwości: jedno ziarno z 18 workerami
   (wymaga pomiaru skalowania selektora) albo równoległe liczenie kolejnej próby (zmienia to, co TPE wie przy propozycji).
4. Miara naruszenia: przebieg ziarna przerywa się na pierwszym niedopuszczalnym foldzie, więc liczba foldów bez
   zamknięcia jest ucięta. Propozycja: 3 − liczba zaliczonych foldów w ziarnie, które zawiodło; odrzucone etykiety =
   maksymalne naruszenie.

## Na przyszłość

- Sampler oparty na modelu gaussowskim (Optuna `GPSampler`) zamiast TPE — naturalnie uwzględnia szum oceny.
