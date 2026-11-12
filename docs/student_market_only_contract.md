# Student z wejściami wyłącznie rynkowymi (kontrakt, 2026-11-12)

> **HISTORYCZNE (2026-11-12, instrukcja wersja 4):** wybór modelu / checkpointu na holdoucie, checkpointy 3/6/12, okna 256/1024, plan fitów i automatyczny etap rodziny tego protokołu są wycofane; run `8edf60dd31d5` zatrzymany (`STOPPED.json`). Następca: [student_expanding_v1](student_expanding_performance_contract.md). Wejścia wyłącznie rynkowe i separacja nauczyciel–Student obowiązują nadal.


Protokół `market_only_position_v1`. Instrukcja `TRILEVELOPTTRADER_NEURAL_STUDENTS_F4_H120_20261111 (2).md`
(wersja 2, 2026-11-12) — **zastępuje w całości** protokół z 2026-11-11 (kontekst konta, maski Oracle'a, ograniczenia
wykonania Studenta). Config: [`configs/student_market_only_20261112.json`](../configs/student_market_only_20261112.json).
Kod: `src/trilevel_v1/students/market_only/` — `inputs.py` (siatki, cechy, audyt wejść), `labels.py` (wsparcie,
etykiety pozycji), `references.py` (ścieżki referencji rodziny), `prep.py` (preprocessing), `nets.py` (sieci),
`train.py` (trening), `predict.py` (predykcja i zapis), `evaluate.py` (J, wykonanie, księgowanie), `lgbm.py`
(kontrola LightGBM-15), `campaign.py` (CLI), `report.py`. Testy `tests/test_student_market_only.py`. Skrypt
`scripts/run_student_market_only.ps1`. Środowisko `.venv-nn`. Wyniki (poza gitem)
`data/results/students/market_only/<run_id>/`. Raport
[`reports/student_market_only_repair_20261112.md`](../reports/student_market_only_repair_20261112.md).

## 1. Zasady wiążące

1. Żaden parametr Oracle'a ani jego pochodna (f, h_min, K, ε, zużycie slotów, pozostały czas, tempo budżetu, numer
   Oracle'a) nie jest wejściem, parametrem konfiguracji ani ograniczeniem Studenta.
2. Student dostaje wyłącznie przyczynowe cechy rynku. Nie dostaje własnego konta, konta nauczyciela, pozycji
   nauczyciela, wyniku pozycji ani własnej poprzedniej predykcji.
3. Oracle daje wyłącznie etykiety i referencje oceny.
4. **J na holdoucie wybiera model; PnL jest osobnym wynikiem ekonomicznym** i niczego nie rozstrzyga.
5. Jeden trening na konfigurację: bez listy seedów, wyboru losowania i ensemble (stała techniczna konfiguracja RNG 37).
6. Cały development po rozgrzewce jest treningiem; bez wewnętrznej walidacji.

## 2. Co zmieniono względem protokołu historycznego (`c4d3541dc211`)

| Miejsce | Historycznie | Teraz |
| --- | --- | --- |
| głowa sieci | concat(embedding, 8 kolumn konta) | tylko embedding; `forward(x)` bez argumentu kontekstu |
| zbiór uczący | stan konta referencji; tylko minuty z legalną alternatywą KEEP (443 778) | brak konta; wszystkie minuty [warm, L − 1] (671 831), także wymuszony KEEP nauczyciela |
| strata | CE maskowana stronami osiągalnymi | zwykła CE po trzech klasach |
| wykonanie | własny kontekst, h_min, K, maski akcji | predykcja całego szeregu bez konta; wykonawca bez K i h_min |
| J | z trajektorii filtrowanej ograniczeniami nauczyciela | z surowej serii docelowych pozycji, wyrównanej do open t + 1 |
| targety ocen / preferencji decyzji | uczone | **wstrzymane** (zdefiniowane w stanie konta nauczyciela) |

To jest naprawa protokołu w kilku miejscach jednocześnie — różnica wyników nie jest efektem jednego pola.
Status `COMPLETE_NO_SIGNAL` kampanii `c4d3541dc211` pozostaje, ale dotyczy historycznego protokołu zależnego od konta
i ograniczeń nauczyciela; jej ranking architektur nie jest przenoszony.

## 3. Granica nauczyciel–Student

    surowy rynek → cechy X (inputs.Features)          referencja → etykiety y (labels.position_labels)
    train(X, y, recepta) → model (train.fit)          predict(model, X) → score, pozycje (predict.predict_scores)
    compare(predykcje, referencja) → J (evaluate)     execute(predykcje, rynek) → PnL (evaluate.execute)

`train.fit`, `train.TrainData`, `predict.predict_scores`, `nets.MarketStudent.forward` i `evaluate.execute` nie
przyjmują obiektu Oracle'a, K, h_min, ε, konta ani masek; podanie takiego argumentu to `TypeError` (test 1). Id
Oracle'a występuje tylko w ścieżkach i tabelach wyników. Audyt wejść (`inputs.audit`) sprawdza nazwy kolumn i nazwy
parametrów generatorów (wzorce konta / nauczyciela / Oracle'a) i zapisuje pochodzenie każdej kolumny
(`inputs/<o>/inputs.json`). Maski uwagi, paddingu i dostępności rynku są dozwolone.

## 4. Okresy, etykiety, wsparcie

UTC, `[start, end)`: historia [2025-03-22 10:48, 2026-11-03); rozgrzewka cech = pierwsze 43 200 minut (poza stratą);
trening [2025-04-21 10:48, 2026-08-01); holdout [2026-08-01, 2026-11-03).

- Decyzja po close t: `X_t` = wiersze rynku [t − L + 1 .. t]; `y_t` = strona referencji po fillu na open t + 1.
- Referencja treningowa: dokładne optimum mtm_v2 (K_calibration, h_eff) na okresie calibration (przyszłość kończy się
  przed 1 sierpnia); referencja holdoutu: optimum (K_eval, h_eff) na samym holdoucie — tylko do oceny.
  h_eff = max(1, h_min), K = None → bez limitu. Reużyte z nauczyciela v2 (f0.5_h0, f4_h120, f16_h0, klucz
  sprawdzany), pozostałe liczone `students/teacher.reference` (ścieżka, bez tabel Q).
- Wsparcie: każdy wiersz [warm, L − 1]; żadnego wyłączenia (forced KEEP, legalność, osiągalność, K, hold nie są
  czytane); waga 1 na minutę; bez balansowania klas. Wiersze z niewykonalnym open t + 1 zostają (liczone).
- Okna sięgają przed początek treningu / holdoutu (bez resetu generatorów). Permutacja całych okien na przejście.
- Holdout był wcześniej oglądany; teraz z decyzji użytkownika jest kryterium wyboru — wybór jest eksploracyjny, nie
  niezależny ani ślepy.

## 5. Cechy i preprocessing

Porównanie: zamrożony BASE+ f4_h120 kampanii `d511f4fafd7e` (57 kolumn: 15 BASE, VP 36, ADX 5, KC 1). Rodzina:
własny zamrożony BASE+ każdego Oracle'a (bez refitu). Preprocessing na unikalnych wierszach treningowych [warm, L):
±inf → brak, mediana (kolumna pusta → 0), standaryzacja, skala 1 dla stałych; bez winsoryzacji, bfill i statystyk
holdoutu; hash zapisywany w sygnaturze danych modelu.

## 6. Porównanie architektur

MLP (L = 1), TCN / GRU / Transformer z fragmentami 16 min (L = 64 / 256 / 1024) × rozmiary S ≈ 0,5 mln i L ≈ 2 mln
(szerokość z liczby parametrów, ±25 %) = **20 fitów**, każdy na całym treningu. Enkodery bez zmian
(`students/neural/nets.py`). Głowa Linear(128,128) → GELU → Dropout(0,1) → Linear(128,3). AdamW lr 3e-4, wd 1e-4,
clip 1, 12 przejść, warm-up 5 % + cosine do 3e-6, batch 256 (mikrobatch wg VRAM), checkpointy 3 / 6 / 12, CE po trzech
klasach, bf16 autocast forwardu (strata w float32). Pierwszy fit TCN L64 L (liczy się do 20). Checkpoint/resume
sprawdza sygnaturę protokołu i danych (inna sygnatura = odmowa).

## 7. Predykcja, J, wybór

Predictor = model + rynek + preprocessing; eval, inference_mode, float32 bez TF32, partie okien. Reguła argmax,
remis FLAT → LONG → SHORT, bez progu / histerezy / cooldownu. Score i strony zapisywane z sha256 **przed** ledgerem;
po wykonaniu sha jest sprawdzane ponownie.

Seria surowa: `pos[r0] = FLAT`, `pos[r] = pred[r − 1]` gdy open r wykonalny, inaczej `pos[r − 1]` (reguła rynku;
nigdy pozycja Oracle'a; nic nie dopisujemy na końcu). Holdout r0 = 0 (oba konta startują FLAT), trening r0 = warm.
`J = 0,5·L_position + 0,5·(1 − F1_TOL5)` (`tp_metrics.imitation` bez zmian). J serii wykonanej i liczba różnych
wierszy raportowane osobno.

Zwycięzca = najmniejsze J holdoutu spośród 60 ocen; remisy: L_position, wyższe F1_TOL5, mniej parametrów, krótsze
okno, wcześniejszy checkpoint, id. Zapis `selection.json` z sha przed etapem rodziny. Kontrole: stałe FLAT / LONG /
SHORT i jeden LightGBM-15 (15 liści, głębokość 4, 500 drzew, lr 0,03, min_data_in_leaf 1000, λ2 10, max_bin 63) na
tym samym rynku, wsparciu i etykietach, bez masek.

## 8. Wykonanie i PnL

Te same zapisane predykcje → `tp_exec.run_position` z nieograniczonymi otwarciami i fizycznym minimum jednej minuty
(wyjście na późniejszym open niż wejście); interfejs `evaluate.execute(g, pred, r0)` nie przyjmuje K / h_min.
Własna strona → trzymaj, FLAT → zamknij, inna strona → otwarcie / odwrócenie; fill na open t + 1; start FLAT /
10 000 USDC; 1× przy otwarciu; q stałe; zaokrąglenia, minima, prowizje, funding, luki; bez resetów; mtm_v2. Odmowa
(niewykonalny open, zerowa ilość) zostawia poprzednią stronę z powodem; prognoza się nie zmienia. Raport: PnL netto,
equity, MDD, opłaty, funding, obrót, otwarcia / zamknięcia / odwrócenia, pozycja na końcu.

## 9. Rodzina

Zamrożona recepta zwycięzcy (rodzina, okno, szerokość, głębokość, checkpoint, optimizer, preprocessing, reguła
predykcji, RNG). Dla każdego Oracle'a manifestu (`v1 plan.json`: 24 + f0_h0): własne cechy, etykiety z jego
calibration, osobny Student (fit do zamrożonego przejścia; harmonogram 12 przejść), predykcje treningu i holdoutu, J i
PnL. f4_h120 reużywa fitu porównania; f0_h0 (etykieta stale FLAT) = kontrola FLAT bez fitu. Maks. 20 + 23 fity NN +
1 LightGBM. Front Pareto: X = zwrot netto referencji Oracle'a na holdoucie (z jego K / h_min), Y = zwrot wykonanych
predykcji Studenta (bez tych ograniczeń — asymetria zapisana), punkt FLAT, kolano `students/pareto.knee`
(min_distance 0,05).

## 10. Testy (`tests/test_student_market_only.py`)

1 interfejs (TypeError dla kontekstu / K / h_min; sygnatury bez zakazanych argumentów); 2 wsparcie, etykiety,
preprocessing i permutacja niezależne od metadanych nauczyciela, minuty wymuszonego KEEP w treningu; 3 fit funkcją
X / y / recepty (zmiana etykiet zmienia model); 4 CE z gradientem dla trzech klas każdego wiersza; 5 predykcja przy
niedostępnych modułach nauczyciela; 6 stan konta nie zmienia zapisanej prognozy; 7 FLAT→LONG→SHORT→FLAT w kolejnych
minutach wykonane (historyczny wykonawca z h = 120, K = 1 odmawia); 8 przyczynowość wszystkich rodzin i krata TCN;
9 wyrównanie close t → open t + 1 w etykiecie, serii, J i fillu; 10 etykiety kończą się przed holdoutem; 11 księgowość
= audytowany wykonawca + replay, mtm_v2; 12 zapis / odczyt i odmowa resume z inną sygnaturą; dodatkowo preprocessing
tylko z treningu i rozmiary w tolerancji. Historyczne 26 testów zostają dla historycznej ścieżki.
