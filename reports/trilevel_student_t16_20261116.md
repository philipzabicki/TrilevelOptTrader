# Migracja celu studenta i próba t16 — 2026-11-16

## Zabezpieczenie i merge

Początkowo aktywny był merge `19345d1` z `4e3e093`, wspólny przodek
`1187b58`. Rebase nie trwał, stash był pusty, study nie działało.
Konflikty dotyczyły `AGENTS.md` i `scripts/run_trilevel_study.ps1`.

Kopia poza repo: `D:/Cloud/filips19/github/TrilevelOptTrader_backup_20261116_112113`.
Obejmuje bieżące treści pięciu zmienionych/dodanych plików, indeks i metadane Git,
wszystkie trzy wersje indeksowe konfliktów, ledger, rejestr konfiguracji, plan,
amendment i dawną bazę Optuny. Manifest 1231 plików zapisuje rozmiary i czasy
modyfikacji historycznych artefaktów oraz SHA-256 końcowych wag i manifestów refitu;
zawiera również 286 bloków cech wskazanych przez ukończone selekcje.

Merge zakończony commitem `d8308e8`. Zachowano lokalny `meta.py` bez zmian,
idempotentny `-TotalEvaluations`, trwałe granty budżetu, wznowienia, amendment
zamrożonego planu, konfigurację zasobów, ścieżki danych oraz poprawki kompresji
i retencji cache'ów. Skrypt uruchamia `student_objective`, który deleguje
selekcję, kalibrację i trening do dotychczasowego `meta`.
`-Continue N` dodaje N ocen, zwykły start korzysta z zapisanego limitu.
Nie dołączono niezwiązanych zmian użytkownika i nie wykonano push.

Rzeczywisty test Optuny wykrył blokadę SQLite na Windows przy sprzątaniu
katalogu testowego. Koordynator i test jawnie zwalniają sesję oraz pulę połączeń.

## Migracja

W `.venv` wykonano:

```powershell
$env:PYTHONPATH = 'src'
.\.venv\Scripts\python.exe -m pytest tests/test_trilevel_student_objective.py tests/test_trilevel_meta.py tests/test_perf_policy.py -q -p no:cacheprovider
.\scripts\run_trilevel_study.ps1 -Migrate
.\scripts\run_trilevel_study.ps1 -Status
```

Testy: **15 passed**, w tym rzeczywista Optuna i test przerwania/wznowienia
t16 przy grantach 8 + 8 + 1. Cel samplera: wyłącznie `Y`, kierunek `MAXIMIZE`.
Wynik `X` pozostaje w raporcie. Ranking: największe Y, remis rozstrzyga kolejność prób.

Po migracji potwierdzono:

- 16/16 ukończonych ocen; lider t05: Y = −0.20349966027698152, zwrot −18,41%, PnL −1841,30 USDC.
- Dokładną równość całych 16 rekordów ledgeru i 16 rekordów konfiguracji względem kopii:
  parametry Oracle'a, X/Y, generatory i ich parametry, kolejność/decyzje selekcji,
  kolumny, epoki i ścieżki wag zachowane.
- Wszystkie 1231 plików manifestu bez zmian; brak ponownej selekcji, treningu i replayu t00–t15.
- W `student_objective.db` jeden kierunek MAXIMIZE, 16 wartości dokładnie równych Y
  i parametry dokładnie zgodne z zapisanymi próbami; poprzednia `optuna.db` bez zmian.
- Powtórzenie migracji/publikacji zachowuje ledger i nową propozycję.
- Zamrożony plan nadal przechodzi walidację z lokalnym `driver_amendment.json`.

Stara nieuruchomiona t16 jest zachowana w `objective_change.superseded_pending`:
f = 6.2545166908826655, h_min = 147, τ = 0.002629012839392681, W = 33,
teacher `xo_3c420e11a3375809`.

Nowa t16 została wyznaczona z 16 wyników Y:
f = 0.2552652124282015, h_min = 97, τ = 0.0030094405763046606, W = 38,
teacher `xo_3b7727b836175976`; Optuna 5.0.0, seed 1298991773, n_told = 16.

## Wykonanie t16

Jednorazowe przyznanie jednej oceny: `scripts/run_trilevel_study.ps1 -Continue 1`,
2026-11-16 11:24:36 CET. Budżet zapisany jako 17.
Logi: `logs/trilevel/student_t16_20261116.out.log` i `.err.log`.

Zakończenie: **2026-11-16 11:44:28 CET**, około 19 min 52 s od uruchomienia.
Bez przerwania i bez ponownego przyznawania budżetu.

- Jedna selekcja od BASE25: dwa przejścia × dziewięć generatorów, 18 study,
  1152 poprawne oceny konfiguracji, 0 błędnych, 17 przyjętych konfiguracji,
  143 kolumny; czas selekcji 554,65 s.
- Dziewięć modeli kroczących GRU W16 L na wspólnym zestawie cech, miękkie targety,
  rzeczywisty backend CUDA na RTX 4060. Pięć wspólnych epok (45 fold-epok).
  Średnie J: 0.781796320114145, 0.7792790416534117, 0.7815814672336984,
  0.780747345316628, 0.7797480201759844. Cierpliwość 3 wyczerpana;
  **wybrano epokę 2**.
- Końcowy model od zera na całym treningu do 2026-07-02 00:00 UTC:
  dwie epoki, niezmieniony horyzont LR 15, czas treningu 28,49 s.
  Wagi: `data/results/trilevel/trilevel_single_selection_v2/teachers/xo_3b7727b836175976/fold9/student/model/ep2_model.pt`.
  SHA-256: `6c1bcffcfe7e7053663d6864a953b2c338a2bbe736def77ff2ea2d17d1116883`.
- Replay rozwojowy 2026-07-02 … 2026-08-01, po kosztach, mtm_v2.
  Predykcje i wagi sprawdzone hashami; ponowne odtworzenie rachunków **wyłącznie t16**
  daje dokładnie zapisane wyniki Oracle'a i studenta.

| Próba | Y | Zwrot studenta | PnL studenta USDC | Kapitał końcowy USDC |
| --- | --- | --- | --- | --- |
| t05 | −0.20349966027698152 | −18,412952% | −1841,30 | 8158,70 |
| t16 | −0.2493999798295529 | −22,073178% | −2207,32 | 7792,68 |

t16 jest słabsza o **3,660226 p.p. i 366,02 USDC**. Liderem pozostaje t05.
Oracle t16: X = 0.40020676284926654, zwrot +49,213318%, PnL +4921,33 USDC.
To porównanie na developmencie, bez oceny holdoutu i wdrożenia.

## Stan końcowy i audyt

**17/17 COMPLETE**, granty 8 + 8 + 1. Koordynator i worker zakończyły pracę,
log błędów jest pusty. t17 pozostaje **PENDING**, bez selekcji, treningu i replayu:
f = 0.2501649488710779, h_min = 96, τ = 0.0027489875058805597, W = 35.
Nie uruchamiano jej i nie przyznano dalszego budżetu.

Po ukończeniu t16 ponownie potwierdzono dokładną zgodność wszystkich rekordów
t00–t15 i brak zmian w 1231 historycznych plikach. Stary plan i stara baza
Optuny są niezmienione. W bazie jednocelowej jest 17 obserwacji dokładnie równych Y;
odtworzono dokładnie wszystkie 10 aktywnych propozycji TPE z właściwej historii
(dawny cel t08–t15, nowy t16–t17). Szczegóły:
[trilevel_student_t16_20261116.json](trilevel_student_t16_20261116.json).

Nie zmieniano obliczeń selekcji, treningu ani księgowania i nie deklaruje się
przyspieszenia. `git diff --check` i kontrola pustego indeksu konfliktów zaliczone.
Bez push.
