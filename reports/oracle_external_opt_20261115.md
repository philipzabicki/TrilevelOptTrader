Przebieg nieukończony: 1/72 foldów, 0/8 pełnych ocen. Algorytm nie wybrał jeszcze konfiguracji; X/Y i propozycja TPE po ośmiu wynikach nie są dostępne.

Stan: **INCOMPLETE**, 0/8 pełnych ocen, 1/72 foldów. Ostatnia aktualizacja: 2026-11-15T13:28:36.357848+00:00.

Wynik jest wyborem na developmencie: walidacje zasilają optymalizator. Dane od 2026-08-01 nie były wczytywane. Archiwum 216 nie dostarcza kandydatów, wyników, priorytetów ani siatek. Modele zwycięzcy to dziewięć modeli foldowych, bez modelu końcowego do wdrożenia.

Domeny i budżety pochodzą z propozycji pierwszego przebiegu w instrukcji, zostały jawnie zapisane w configu przed wynikami; nie są dowiedzionym optimum. Seed 37; LHS 8; później TPE 2×max, rozruch 8; f warunkowe finite/unlimited, wartości float zachowane dokładnie. K przeliczane dla każdego horyzontu. h_min=1 reprezentuje alias 0/1.

BASE25 base-2.1-mc, naprawa seed 37; zwykła v5, 5 foldów wewnątrz treningu zewnętrznego foldu, próbka do 8192/2048, 3 przesunięcia, dwa przejścia × 9 generatorów × 64 poprawne konfiguracje. GRU W16 L, szerokość 456, 2 warstwy, 3 stałe epoki, horyzont LR 15. Własne preprocessing i model każdego foldu. K i h_min nauczyciela nie ograniczają wykonawcy Studenta.

Backend: Polars do selektywnego odczytu i tabel, NumPy i istniejące kernele Numba do Oracle'a, joint v2 i v5; PyTorch/CUDA do GRU. Nie deklarujemy nowego przyspieszenia względem starego pipeline'u. Istotne tolerancje i polityki księgowe zachowane z kontraktów. Czasy solve mogą obejmować trafienie w cache; teacher.json zachowuje również pierwotne czasy solvera. Zimnego JIT nie należy utożsamiać z czasem rozgrzanych etapów.

Ustawienia wykonawcze sesji: `oracle_external_opt/sessions.json`; plan i komenda odtworzenia: `oracle_external_opt/plan.json`, `scripts/run_oracle_external_opt.ps1`. Hash danych rynku jest sprawdzany z istniejącą kalibracją; loader Polars filtruje przed materializacją. Ścieżki sprawdzane replayem, q przez bramkę joint v2; kontrola TPE i wznowienia na taniej funkcji jest testem technicznym, nie wynikiem rynkowym.

Pierwszy rzeczywisty fold pierwszej próby (wchodzi do wyniku):

| Etap | Sekundy |
| --- | ---: |
| solve_s | 0.163 |
| soft_labels_s | 0.630 |
| feature_selection_wall_s | 399.068 |
| column_generation_cpu_s | 661.430 |
| v5_evaluation_cpu_s | 160.776 |
| v5_stage_prepare_s | 63.383 |
| gru_train_s | 19.340 |
| gru_predict_s | 0.542 |
| replay_s | 0.398 |
| student_inputs_s | 3.982 |

Szczyt RSS (GiB): {"teacher": 0.6954803466796875, "features": 2.9519500732421875, "student": 3.02825927734375}; VRAM 0.404 GB. Generowanie i ocena v5 to sumy czasu workerów, nie czasy ścienne. ETA i założenia zapisano w `oracle_external_opt/eta.json`.

| Próba | f | h_min | τ | W | X | Y | PnL Studenta USDC | Foldy | Stan |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| t00 | 1.0603 | 7 | 0.0049752 | 38 | — | — | — | 1/9 | RUNNING |
| t01 | 13.343 | 160 | 0.00026737 | 22 | — | — | — | 0/9 | RUNNING |
| t02 | unlimited | 194 | 0.0024426 | 31 | — | — | — | 0/9 | RUNNING |
| t03 | 5.2978 | 88 | 0.00012581 | 53 | — | — | — | 0/9 | RUNNING |
| t04 | 48.061 | 36 | 0.00060578 | 1 | — | — | — | 0/9 | RUNNING |
| t05 | 0.39508 | 131 | 0.0056257 | 12 | — | — | — | 0/9 | RUNNING |
| t06 | 5.9955 | 103 | 0.0013545 | 57 | — | — | — | 0/9 | RUNNING |
| t07 | 1.7065 | 220 | 0.00037945 | 46 | — | — | — | 0/9 | RUNNING |

Tabele: [próby](oracle_external_opt/trials.csv), [foldy](oracle_external_opt/folds.json), [kalendarz](oracle_external_opt/calendar.json), [wybór](oracle_external_opt/selection.json), [artefakty zwycięzcy](oracle_external_opt/winner.json). Wykresy pokazują rzeczywiste obserwacje; osiem punktów nie daje dokładnej mapy optimum.

Polecenia (z katalogu repo, PowerShell):

```powershell
scripts/run_oracle_external_opt.ps1                     # status
scripts/run_oracle_external_opt.ps1 -Run                # wznowienie w tym samym budżecie
scripts/run_oracle_external_opt.ps1 -Fold 0,0   # odtworzenie rachunków jednego foldu
scripts/run_oracle_external_opt.ps1 -CheckWinner -Report # ponowne sprawdzenie zwycięzcy
scripts/run_oracle_external_opt.ps1 -Continue 1         # dopiero po nowej jawnej decyzji: próba 9
```

Wznowienie treningu/sele­kcji od checkpointu: `-Run`. Brakujące foldy nie są zastępowane zerami. Duże artefakty pozostają w `data/results/extopt/` poza Git; małe pliki raportu zawierają ich adresy i hashe. Dodatkowy budżet nie został przyznany przez samo zapisanie powyższej komendy.
