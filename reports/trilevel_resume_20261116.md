# Wznowienie meta-study v2 — 2026-11-16

Decyzja użytkownika: dokończyć osiem początkowych prób i wykonać osiem
kolejnych propozycji samplera. Łączny budżet: 16 pełnych ocen v2.
Historyczne v1.1 nie jest częścią tego wznowienia.

Przed wznowieniem t00–t04 COMPLETE, t05 przerwana podczas selekcji cech
przez ENOSPC, t06–t07 PENDING. Zachowano parametry, wyniki, checkpointy
i oryginalny plan. Lokalna poprawka storage była już obecna; nie zmieniano
jej w tym zadaniu. Na D: było około 66 GiB wolnego.

Sterownik korzysta teraz z trwałych grantów budżetu zamiast ograniczenia
do pierwszych ośmiu wpisów. TPE otrzymuje wyniki w kolejności prób, zapisuje
propozycję przed obliczeniami i kontynuuje ją po restarcie. Po budżecie
następna propozycja zostaje PENDING. Powtórzenie `-TotalEvaluations 16`
nie zwiększa ponownie budżetu. Pozostałe parametry obliczeń bez zmian.

Dokładne SHA starego i nowego sterownika:
`trilevel_resume_20261116_driver_amendment.json` (kopia runtime
`data/results/trilevel/trilevel_single_selection_v2/driver_amendment.json`).
Sprawdzono zgodność wszystkich pozostałych pól planu i zachowanie jego
oryginalnej treści. Samo sprawdzenie nie zmieniło ledgera.

Walidacja: 63 passed, 1 skipped, 188,10 s. Polecenie:

```powershell
$env:PYTHONPATH='src'
.venv/Scripts/python.exe -m pytest tests/test_storage.py tests/test_feature_generators_soft_v5.py tests/test_oracle_external_opt.py tests/test_trilevel_meta.py tests/test_atomic_io.py tests/test_perf_policy.py -q -p no:cacheprovider
```

Pominięcie: Torch nieobecny w środowisku CPU. Osobny rzeczywisty test
CUDA w `.venv-nn`: tensor na NVIDIA GeForce RTX 4060 Laptop GPU,
suma czterech jedynek = 4. `git diff --check` zaliczony.
Zmiana dotyczy sterowania; nie deklaruje przyspieszenia obliczeń.

Uruchomiono w tle 16 listopada 2026 o 03:26 CET (02:26 UTC),
proces PowerShell PID 19156:

```powershell
.\scripts\run_trilevel_study.ps1 -TotalEvaluations 16
```

Logi: `logs/trilevel/resume16_20261116_032628.out.log` oraz `.err.log`.
Log potwierdza zapis budżetu 16 (5 ocen już ukończonych), ledger ma
granty 8 + 8. Trwający przebieg nie jest raportowany jako ukończony.
Status: `scripts/run_trilevel_study.ps1 -Status`.
Wznowienie po zatrzymaniu: `scripts/run_trilevel_study.ps1`.

Potwierdzenie rzeczywistego postępu: o 03:28 CET t05 zakończyła
`g2_MACD` (CONFIG, +2 kolumny), po czym rozpoczęła następny etap
na 141 kolumnach. Log błędów pusty. Jest to kontynuacja drugiego
przejścia selekcji od checkpointu, bez ponownego liczenia t00–t04.
