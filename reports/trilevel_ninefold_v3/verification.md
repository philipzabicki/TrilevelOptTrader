# Weryfikacja startu v3 — 2026-11-17

**10/10 nowych ocen, 90/90 modeli i replayów, 20 480 poprawnych unikalnych ocen generatorów.**
Budżet wyczerpany. t10 (jedenasta propozycja) PENDING, 0 kosztownych etapów; dalsze wyszukiwanie otwarte.
Kod i plan: `4ce8b70752a6d722168f5b54a24af8eeb87e6ba2`; audyt dodany osobnym commitem `fceb989`.
Pierwsza i jedyna sesja rozpoczęta z czystym kodem. Zamrożone silniki/configi nadal zgadzają się z planem.
Stary pilot pozostaje przy 37 ukończonych próbach, SHA ledgeru identyczny z kopią `source_pilot.json`.
Pierwsze pięć parametrów pochodzi z t19/t30/t31/t27/t05; w nowej Optunie są wyłącznie ich nowe wyniki.

## Kontrole wykonane

- Dokładny przydział 1024, odtworzenie wag przy 8450, budżety dowolnej wielkości, stabilny remis KC/BB.
- Rzeczywista syntetyczna v5: niepełne partie 21 i 7 przy startupie 32/partii 8; zgodne wznowienie inną
  liczbą workerów, odmowa zmienionego budżetu. Istniejące testy obejmują restart wewnątrz partii.
- Plan odzyskuje ledger po przerwaniu między zapisami; propozycje nie są przelosowywane.
- Nowy start 5 pilot_recomputed → 5 random; brak przeniesionych wyników i starych wag.
- Wspólny stopping J, osobne stany foldów, soft targety, odtworzenie wybranej epoki i resume.
- Każdy z 90 realnych modeli przed ekonomią odtworzył dokładnie zapisane J wspólnej epoki.
- 90 zapisanych predykcji ma zgodne hashe i odtwarza dokładnie oba rachunki mtm_v2.
- Brak foldu/właściwej epoki blokuje agregat; zero equity daje -inf; ujemne/NaN/inf są błędem.
- Niezależny agregat z kapitałów: fsum/9 zgodne z Y; stała tolerancja 2e-15 wyłącznie dla odmiennego
  sumowania dziewięciu floatów. Replay zapisanych rachunków wymaga zgodności dokładnej.
- Optuna ma 10 pojedynczych obserwacji MAXIMIZE. TPE t10 używa tych 10; random_calls=0.
- Odtworzenie t10 identyczne. Dowolna zmiana porównawczego X Oracle’a nie zmienia rankingu ani propozycji.
- Brak refitów oraz wyników foldu 9; holdout od 2026-08-01 nie uczestniczy.
- AST performance policy zaliczona: brak nowych pandas, masowych callbacków i nieskompresowanych NPZ.

## Testy i polecenia

CPU: **67 passed / 2 skipped**, 25,63 s. Torch: **35 passed**, 24,57 s (w tym faktyczne CUDA).
CPU skip dotyczy opcjonalnego Torch; testy odtworzenia wag i backendu wykonane osobno w `.venv-nn`.
Nie instalowano Optuny w środowisku GPU: optymalizatory/testy TPE są w `.venv`, trening w `.venv-nn`.

```powershell
$env:PYTHONPATH='src'; $env:PYTHONIOENCODING='utf-8'
$env:NUMBA_NUM_THREADS='4'; $env:OPENBLAS_NUM_THREADS='1'
.venv/Scripts/python.exe -m pytest tests/test_trilevel_ninefold.py tests/test_trilevel_meta.py tests/test_trilevel_student_objective.py tests/test_feature_generators_soft_v5.py tests/test_oracle_external_opt.py tests/test_atomic_io.py tests/test_perf_policy.py -q
.venv-nn/Scripts/python.exe -m pytest tests/test_student_soft_target_pilot.py tests/test_student_family_refit.py tests/test_trilevel_ninefold.py::test_selected_common_epoch_restored_before_economic_aggregate tests/test_oracle_external_opt_nn.py -q
.venv/Scripts/python.exe scripts/audit_trilevel_ninefold.py
scripts/run_trilevel_ninefold.ps1 -Report
scripts/run_trilevel_ninefold.ps1 -Status
```

Komendy z worktree `D:\Cloud\filips19\github\TrilevelOptTrader-ninefold`, gałąź `study/nine-fold-v3`.
Git checkout z konwersją końców linii może zmienić hashe bajtowe mimo identycznego JSON; bieżący worktree
zachowuje oryginalne bajty niezmienionych plików, w tym polityki opłat. Nie omijać odmowy niezgodnego planu/cache.

## Wynik i koszt

Lider t05: f=0.7281765728006747, h_min=140, tau=0.0017384748823921017, W=42,
Y=-0.3812452794759209, geometryczny średni zwrot -31.6989659346%, wspólna epoka 4, 0/9 dodatnich foldów.
Suma PnL **dziewięciu osobnych rachunków** t05: -28 002,642141916207 USDC.
Wszystkie 90 foldów wszystkich prób ujemne. Jest to wybór na developmencie przy współdzieleniu walidacji ES/celu.

t10: f=7.019774658558147, h_min=133, tau=0.0007827122489469972, W=58. PENDING, bez oceny.
Bez przyznawania dalszego budżetu. Komenda po przyszłej jawnej decyzji:
`scripts/run_trilevel_ninefold.ps1 -Continue N`.

Jedna sesja 00:59:33.827–03:49:02.364 UTC: **10 168,537 s = 2 h 49 min 28,537 s**.
Szczyt sumy RSS 7,161 GiB; całe urządzenie GPU 2901 MiB; PyTorch allocated/reserved maks. 1,690/1,898 GB.
Próbkowanie RSS 2 s, urządzenia GPU 10 s; VRAM zawiera pulpit i inne aplikacje. Opis backendu i wersje
w `environment.json`. Bez porównania speedupu z innym protokołem ani dodatkowej kampanii treningowej.
