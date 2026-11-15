Wszyscy ukończeni Studenci mają ujemne Y. Wybrana konfiguracja t06: f=5.995542783779131, h_min=103, τ=0.0013545232516754028, W=57; X=2.75473, Y=-0.902546. Student: suma PnL -53041.71 USDC na dziewięciu osobnych rachunkach po 10 000 USDC, dodatnie foldy 0/9; opłaty 53713.08 USDC, funding netto -26.58 USDC, otwarcia 9002. FLAT: X=Y=0, PnL=0.

Rozrzut Y po foldach zwycięzcy: min -1.30982, mediana -0.8231, max -0.764905; odchylenie standardowe 0.165158. Koszt etapów pełnej próby 114.49 min (suma czasów etapów, z częściowym współbieżnym wykonaniem). Reguła wyboru: knee; front t00, t02, t04, t06, t07.

Kolejna propozycja TPE jest zapisana jako PENDING, bez oceny: {"f_mode": "unlimited", "f": null, "f_hex": null, "h_min": 104, "tau": 0.0011477306994251864, "tau_hex": "0x1.2cdee7464b3cbp-10", "W": 58}.

Stan: **COMPLETE**, 8/8 pełnych ocen, 72/72 foldów. Ostatnia aktualizacja: 2026-11-15T17:34:57.352697+00:00.

Wynik jest wyborem na developmencie: walidacje zasilają optymalizator. Dane od 2026-08-01 nie były wczytywane. Archiwum 216 nie dostarcza kandydatów, wyników, priorytetów ani siatek. Modele zwycięzcy to dziewięć modeli foldowych, bez modelu końcowego do wdrożenia.

Domeny i budżety pochodzą z propozycji pierwszego przebiegu w instrukcji, zostały jawnie zapisane w configu przed wynikami; nie są dowiedzionym optimum. Seed 37; LHS 8; później TPE 2×max, rozruch 8; f warunkowe finite/unlimited, wartości float zachowane dokładnie. K przeliczane dla każdego horyzontu. h_min=1 reprezentuje alias 0/1.

BASE25 base-2.1-mc, naprawa seed 37; zwykła v5, 5 foldów wewnątrz treningu zewnętrznego foldu, próbka do 8192/2048, 3 przesunięcia, dwa przejścia × 9 generatorów × 64 poprawne konfiguracje. GRU W16 L, szerokość 456, 2 warstwy, 3 stałe epoki, horyzont LR 15. Własne preprocessing i model każdego foldu. K i h_min nauczyciela nie ograniczają wykonawcy Studenta.

Backend: Polars do selektywnego odczytu i tabel, NumPy i istniejące kernele Numba do Oracle'a, joint v2 i v5; PyTorch/CUDA do GRU. Nie deklarujemy nowego przyspieszenia względem starego pipeline'u. Istotne tolerancje i polityki księgowe zachowane z kontraktów. Czasy solve mogą obejmować trafienie w cache; teacher.json zachowuje również pierwotne czasy solvera. Zimnego JIT nie należy utożsamiać z czasem rozgrzanych etapów.

Ustawienia wykonawcze sesji: `oracle_external_opt/sessions.json`; plan i komenda odtworzenia: `oracle_external_opt/plan.json`, `scripts/run_oracle_external_opt.ps1`. Hash danych rynku jest sprawdzany z istniejącą kalibracją; loader Polars filtruje przed materializacją. Ścieżki sprawdzane replayem, q przez bramkę joint v2; kontrola TPE i wznowienia na taniej funkcji jest testem technicznym, nie wynikiem rynkowym.

Poprawiony protokół v1.1: zwykła v5 otrzymuje wyłącznie prefiks treningowy zewnętrznego foldu, także do hashowania BASE+ i ziarnowania study/przesunięć. Kolumny wybranych konfiguracji są rozszerzane przyczynowo na walidację dopiero po zamrożeniu wyboru; znany prefiks musi być identyczny. Wstępny przebieg v1 jest TECHNICAL_INVALID: hash całego developmentu wpływał na RNG. Jego 2 pełne próby / 21 ukończonych foldów to koszt błędu technicznego, nie obserwacje obecnego optymalizatora. Powtórzono dokładnie te same osiem propozycji LHS, bez zmiany domen, epok ani budżetów. Reużyte są tylko zgodne ścieżki Oracle'a i 62 artefakty miękkich targetów. Dowód błędu i wycofane wyniki: [archiwum](oracle_external_opt_invalid_20261115.md).

Zdarzenia techniczne poprawionego przebiegu: 3 (`oracle_external_opt/execution_events.json`). t05/fold1, t05/fold0, t05/fold2: Windows odmówił atomowego podmienienia checkpointu study (WinError 5). Automatyczne wznowienie użyło zachowanego stanu i tych samych parametrów; liczba obliczeń utraconych od ostatniego zapisu nie jest znana. Nie zwiększono budżetu unikalnych konfiguracji. Przyczyna blokady pliku nie została ustalona; te logi nie zgłaszają błędu CUDA. Dodano ograniczone ponowienie samego podmienienia pliku dla błędów blokady Windows (maks. 9 prób, łącznie 2,55 s oczekiwania); trwały błąd nadal jest zgłaszany, stary checkpoint pozostaje nienaruszony. Zmiana I/O i testy: `oracle_external_opt/persistence_amendment.json`; kod obliczeń bez zmian.

Użytkownik obniżył OC GPU podczas wstępnego wycofanego przebiegu, przed poprawionym v1.1 (czas odnotowania i dostępne dane w `oracle_external_opt/hardware_events.json`; wartości offsetów nie zostały podane). Wcześniej część workerów zgłosiła Windows fast-fail po zapisaniu wyników; rachunki sprawdzono niezależnym replayem. Zmieniono też zakończenie procesu przed zwalnianiem buforów CUDA. Obserwacje nie rozstrzygają, która zmiana usunęła błąd. Ponowna inferencja zapisanych modeli jest dodatkową kontrolą, bez fitów ani nowych X/Y.

Dodatkowa ponowna inferencja: 9/9 modeli odtwarza zapisane decyzje i score'y w uprzednio ustalonej tolerancji 1e−5 + 1e−5·|score|; decyzje muszą być identyczne. Bitowa równość score'ów: 9/9. Wyniki w `oracle_external_opt/model_verifications.json`.

Końcowy audyt: 72 foldy, 1296 study i 82944 poprawne oceny konfiguracji; 1260 rozszerzeń cech z dokładną zgodnością znanego prefiksu. Trwała Optuna zawiera osiem zakończonych par, a dziewiąta propozycja ma zero obliczonych etapów; jej odtworzenie z ledgeru jest identyczne. Dowód: [audyt](oracle_external_opt/final_audit.json).

Próbkowanie zasobów od 2026-11-15T15:04:59.713399+00:00: szczyt sumy RSS procesów 10.75 GiB, najmniej wolnego RAM hosta 42.93 GiB, szczyt zajętości całego GPU 1593 MiB (łącznie z pulpitem/innymi aplikacjami). RSS co 2 s, VRAM co 10 s; wcześniejsze piki nie są odtwarzane. Szczyty alokacji CUDA treningu/predykcji zapisano też w tabeli foldów; brak historycznego pola oznacza brak pomiaru.

Pierwszy rzeczywisty fold pierwszej próby (wchodzi do wyniku):

| Etap | Sekundy |
| --- | ---: |
| solve_s | 0.164 |
| soft_labels_s | 0.049 |
| feature_selection_wall_s | 287.076 |
| column_generation_cpu_s | 296.417 |
| v5_evaluation_cpu_s | 131.727 |
| v5_stage_prepare_s | 63.328 |
| gru_train_s | 18.205 |
| gru_predict_s | 0.512 |
| replay_s | 0.129 |
| student_inputs_s | 12.692 |

Szczyt RSS (GiB): {"teacher": 0.4618797302246094, "features": 1.5166511535644531, "student": 3.292194366455078}; VRAM treningu allocated 0.404 GB, przez koniec predykcji allocated/reserved 1.156/1.208 GB. Generowanie i ocena v5 to sumy czasu workerów, nie czasy ścienne. ETA i założenia zapisano w `oracle_external_opt/eta.json`.

Pełny poprawiony przebieg: 2.395 h czasu ściennego od startu pierwszego foldu do przekazania ósmej pary X/Y (2026-11-15T15:05:00.351051+00:00 → 2026-11-15T17:28:40.822850+00:00), ze wznowieniem i współbieżną pracą. Suma czasów etapów wszystkich ośmiu ocen: 14.261 h; nie jest czasem ściennym. Wznowione selekcje zapisują czas ostatniej sesji; dodatkowo trzy przerwane sesje workerów trwały łącznie 750 s (zaokrąglone czasy z logu koordynatora, w tym start procesów). Ich koszt jest osobną kolumną tabel prób/foldów; pełny czas ścienny powyżej obejmuje także te awarie i wznowienia. Maksimum CUDA allocated/reserved pojedynczego modelu przez predykcję: 1.401/1.441 GB. Koszt wycofanego v1 i wcześniejszego obliczenia reużytych ścieżek/etykiet jest opisany osobno; nie wchodzi w powyższy przedział v1.1.

| Próba | f | h_min | τ | W | X | Y | PnL Studenta USDC | Foldy | Stan |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| t00 | 1.0603 | 7 | 0.0049752 | 38 | 1.3042 | -0.46539 | -32808 | 9/9 | COMPLETE |
| t01 | 13.343 | 160 | 0.00026737 | 22 | 2.5623 | -1.3097 | -65113 | 9/9 | COMPLETE |
| t02 | unlimited | 194 | 0.0024426 | 31 | 2.3542 | -0.90187 | -52896 | 9/9 | COMPLETE |
| t03 | 5.2978 | 88 | 0.00012581 | 53 | 2.6827 | -1.2171 | -62875 | 9/9 | COMPLETE |
| t04 | 48.061 | 36 | 0.00060578 | 1 | 4.6511 | -3.17 | -86156 | 9/9 | COMPLETE |
| t05 | 0.39508 | 131 | 0.0056257 | 12 | 0.76599 | -0.53052 | -36792 | 9/9 | COMPLETE |
| t06 | 5.9955 | 103 | 0.0013545 | 57 | 2.7547 | -0.90255 | -53042 | 9/9 | COMPLETE |
| t07 | 1.7065 | 220 | 0.00037945 | 46 | 1.6045 | -0.82142 | -49216 | 9/9 | COMPLETE |
| t08 | unlimited | 104 | 0.0011477 | 58 | — | — | — | 0/9 | PENDING |

Tabele: [próby](oracle_external_opt/trials.csv), [foldy](oracle_external_opt/folds.json), [kalendarz](oracle_external_opt/calendar.json), [wybór](oracle_external_opt/selection.json), [artefakty zwycięzcy](oracle_external_opt/winner.json). Wykresy pokazują rzeczywiste obserwacje; osiem punktów nie daje dokładnej mapy optimum.

![pareto.png](oracle_external_opt/pareto.png)

![parameters_Y.png](oracle_external_opt/parameters_Y.png)

Polecenia (z katalogu repo, PowerShell):

```powershell
scripts/run_oracle_external_opt.ps1                     # status
scripts/run_oracle_external_opt.ps1 -Run                # wznowienie w tym samym budżecie
scripts/run_oracle_external_opt.ps1 -Fold 6,0   # odtworzenie rachunków jednego foldu
scripts/run_oracle_external_opt.ps1 -CheckWinner -Report # ponowne sprawdzenie zwycięzcy
.venv/Scripts/python.exe scripts/audit_oracle_external_opt.py # audyt budżetu pierwszych 8 ocen
scripts/run_oracle_external_opt.ps1 -Continue 1         # dopiero po nowej jawnej decyzji: próba 9
```

Wznowienie treningu/sele­kcji od checkpointu: `-Run`. Brakujące foldy nie są zastępowane zerami. Duże artefakty pozostają w `data/results/extopt/` poza Git; małe pliki raportu zawierają ich adresy i hashe. Dodatkowy budżet nie został przyznany przez samo zapisanie powyższej komendy.
