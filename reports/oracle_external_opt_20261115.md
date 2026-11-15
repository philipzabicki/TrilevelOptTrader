Przebieg nieukończony: 0/72 foldów, 0/8 pełnych ocen. Końcowy wybór konfiguracji nie jest jeszcze dostępny.

Stan: **INCOMPLETE**, 0/8 pełnych ocen, 0/72 foldów. Ostatnia aktualizacja: 2026-11-15T15:09:36.367663+00:00.

Wynik jest wyborem na developmencie: walidacje zasilają optymalizator. Dane od 2026-08-01 nie były wczytywane. Archiwum 216 nie dostarcza kandydatów, wyników, priorytetów ani siatek. Modele zwycięzcy to dziewięć modeli foldowych, bez modelu końcowego do wdrożenia.

Domeny i budżety pochodzą z propozycji pierwszego przebiegu w instrukcji, zostały jawnie zapisane w configu przed wynikami; nie są dowiedzionym optimum. Seed 37; LHS 8; później TPE 2×max, rozruch 8; f warunkowe finite/unlimited, wartości float zachowane dokładnie. K przeliczane dla każdego horyzontu. h_min=1 reprezentuje alias 0/1.

BASE25 base-2.1-mc, naprawa seed 37; zwykła v5, 5 foldów wewnątrz treningu zewnętrznego foldu, próbka do 8192/2048, 3 przesunięcia, dwa przejścia × 9 generatorów × 64 poprawne konfiguracje. GRU W16 L, szerokość 456, 2 warstwy, 3 stałe epoki, horyzont LR 15. Własne preprocessing i model każdego foldu. K i h_min nauczyciela nie ograniczają wykonawcy Studenta.

Backend: Polars do selektywnego odczytu i tabel, NumPy i istniejące kernele Numba do Oracle'a, joint v2 i v5; PyTorch/CUDA do GRU. Nie deklarujemy nowego przyspieszenia względem starego pipeline'u. Istotne tolerancje i polityki księgowe zachowane z kontraktów. Czasy solve mogą obejmować trafienie w cache; teacher.json zachowuje również pierwotne czasy solvera. Zimnego JIT nie należy utożsamiać z czasem rozgrzanych etapów.

Ustawienia wykonawcze sesji: `oracle_external_opt/sessions.json`; plan i komenda odtworzenia: `oracle_external_opt/plan.json`, `scripts/run_oracle_external_opt.ps1`. Hash danych rynku jest sprawdzany z istniejącą kalibracją; loader Polars filtruje przed materializacją. Ścieżki sprawdzane replayem, q przez bramkę joint v2; kontrola TPE i wznowienia na taniej funkcji jest testem technicznym, nie wynikiem rynkowym.

Poprawiony protokół v1.1: zwykła v5 otrzymuje wyłącznie prefiks treningowy zewnętrznego foldu, także do hashowania BASE+ i ziarnowania study/przesunięć. Kolumny wybranych konfiguracji są rozszerzane przyczynowo na walidację dopiero po zamrożeniu wyboru; znany prefiks musi być identyczny. Wstępny przebieg v1 jest TECHNICAL_INVALID: hash całego developmentu wpływał na RNG. Jego 2 pełne próby / 21 ukończonych foldów to koszt błędu technicznego, nie obserwacje obecnego optymalizatora. Powtórzono dokładnie te same osiem propozycji LHS, bez zmiany domen, epok ani budżetów. Reużyte są tylko zgodne ścieżki Oracle'a i 62 artefakty miękkich targetów. Dowód błędu i wycofane wyniki: [archiwum](oracle_external_opt_invalid_20261115.md).

Użytkownik obniżył OC GPU podczas wstępnego wycofanego przebiegu, przed poprawionym v1.1 (czas odnotowania i dostępne dane w `oracle_external_opt/hardware_events.json`; wartości offsetów nie zostały podane). Wcześniej część workerów zgłosiła Windows fast-fail po zapisaniu wyników; rachunki sprawdzono niezależnym replayem. Zmieniono też zakończenie procesu przed zwalnianiem buforów CUDA. Obserwacje nie rozstrzygają, która zmiana usunęła błąd. Ponowna inferencja zapisanych modeli jest dodatkową kontrolą, bez fitów ani nowych X/Y.

Próbkowanie zasobów od 2026-11-15T15:04:59.713399+00:00: szczyt sumy RSS procesów 1.35 GiB, najmniej wolnego RAM hosta 51.91 GiB, szczyt zajętości całego GPU 802 MiB (łącznie z pulpitem/innymi aplikacjami). RSS co 2 s, VRAM co 10 s; wcześniejsze piki nie są odtwarzane. Szczyty alokacji CUDA treningu/predykcji zapisano też w tabeli foldów; brak historycznego pola oznacza brak pomiaru.

| Próba | f | h_min | τ | W | X | Y | PnL Studenta USDC | Foldy | Stan |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| t00 | 1.0603 | 7 | 0.0049752 | 38 | — | — | — | 0/9 | RUNNING |
| t01 | 13.343 | 160 | 0.00026737 | 22 | — | — | — | 0/9 | PENDING |
| t02 | unlimited | 194 | 0.0024426 | 31 | — | — | — | 0/9 | PENDING |
| t03 | 5.2978 | 88 | 0.00012581 | 53 | — | — | — | 0/9 | PENDING |
| t04 | 48.061 | 36 | 0.00060578 | 1 | — | — | — | 0/9 | PENDING |
| t05 | 0.39508 | 131 | 0.0056257 | 12 | — | — | — | 0/9 | PENDING |
| t06 | 5.9955 | 103 | 0.0013545 | 57 | — | — | — | 0/9 | PENDING |
| t07 | 1.7065 | 220 | 0.00037945 | 46 | — | — | — | 0/9 | PENDING |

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
