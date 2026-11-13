# Rodzina miękkich nauczycieli — 216 konfiguracji (protokół `soft_oracle_family_v1`, 2026-11-13)

Config [`configs/soft_oracle_family_v1.json`](../configs/soft_oracle_family_v1.json); kod
`src/trilevel_v1/target_eng/family.py` (sterownik), `soft_targets.py` (wspólny loader / rejestr), `family_report.py`
(raport), `src/trilevel_v1/featgen/soft_guard.py` (granica starej ścieżki generatora); skrypt
`scripts/run_soft_oracle_family.ps1`; testy `tests/test_soft_oracle_family.py`; wyniki
`data/results/target_engineering/soft_oracle_family_v1/family_20261113/` (poza gitem); raport
[reports/soft_oracle_family_216_20261113.md](../reports/soft_oracle_family_216_20261113.md). Instrukcja
`TRILEVELOPTTRADER_SOFT_ORACLE_FAMILY_216_20261113.md` v1 (zgoda użytkownika 2026-11-13).

## 1. Decyzja i kierunek

- Zatwierdzona siatka: 24 istniejące źródła (f, h_min) × τ ∈ {0,0003; 0,001; 0,003} (log growth) × W ∈ {5; 15; 30}
  minut (przesunięcia −W…+W na siatce 1 min, zero zawsze) = **216** logicznych konfiguracji. f0_h0 (CONST_FLAT) i
  W = 0 nie należą do rodziny (216, nie 240).
- **τ i W to nasze decyzje planistyczne** (`provenance = user_approved_planning_grid`, `approved_on = 2026-11-13`,
  `tuned = false`, `selected_optimum = false`) — nie stałe teoretyczne, nie wynik strojenia, nie optimum. Siatka nie
  wybiera najlepszej konfiguracji; wykresy / entropia / udział soft nie są kryterium.
- **Dalszy nadzór = soft**: `default_target_kind = soft_position_probabilities`, `downstream_intent =
  feature_generation_then_student`, `hard_role = source_archive_and_diagnostics`, `scope = development_only`. Twarde
  ścieżki i etykiety zostają źródłami, archiwum i diagnostyką; brak obsługi soft nigdy nie powoduje powrotu do hard.
- Ta rodzina zastępuje ograniczenie do jednego τ = 0,001 / W = 15 tylko dla NOWEJ rodziny. Historyczny jednopunktowy
  CLI `target_eng/run.py` (APPROVED_TAU / APPROVED_SHIFT) jest niezmieniony; rodzina ma własny wersjonowany tryb z
  zatwierdzoną listą wartości i źródeł (`family.APPROVED_FAMILY`, `validate_family`: pełny iloczyn kartezjański, inne
  wartości / źródła / brak pola = odmowa, exit 2).
- Nowe decyzje planistyczne poza tym zakresem wymagają uzgodnienia; implementacja, porcjowanie i zasoby to decyzje
  techniczne, jeśli zachowują semantykę.

## 2. Źródła

Lista 24 `source_oracle_id` zamrożona w configu (zgodna z refitem `refit_20261112`). Dokładne f / h_min z rejestru
`data/results/students/v1/40994b2729a1/plan.json` (f = null → tryb `unlimited`, bez JSON Infinity / NaN). Ścieżka
developmentu [2025-03-22 10:48, 2026-08-01) z `refit_20261112/oracles/<id>/references.json`; rekord `source:
computed` (f97.4_h0) adresowany nazwą cache expanding pełnego developmentu `ref_train_20250322T104800Z_20260801T000000Z_<id>`.
Kontrole przed użyciem: klucz nauczyciela `6216a67952f4dea9`, complete, EXACT, mtm_v2, K / h_eff = rejestr = rekord
refitu, obiektyw i liczba transakcji = rekord refitu, replay zapisanych transakcji na siatce developmentu = obiektyw
(rel ≤ 1e-9), sha256 pliku. Bez ponownego solve; brak źródła = 9 konfiguracji BLOCKED z powodem (nie COMPLETE).
Metadane historycznego wykonawcy (loty, wyłączone minuty settlementu / taryfy) zapisywane osobno od polityki soft.

## 3. Semantyka (niezmieniona — target engineering v2)

Kontrakt [target_engineering_soft_position_contract.md](target_engineering_soft_position_contract.md) §3–§6: rodzina
harmonogramów zachowuje rodzaje, liczbę i kolejność zmian źródła (odwrócenie = jedna zmiana), T_1 < … < T_M w domenach
u_k ± W z danych (exe_ok), P(T) ∝ exp[(G(T) − G_source)/τ], G w `continuous_shift_score_v2` +
`funding_boundary_adverse_order_v2` + `fee_tier0_taker_uncertain_worst_of_two_v1` + `mtm_v2`; marginały i q z
forward–backward (float64, bez fastmath, suma po wszystkich harmonogramach). Jedno wywołanie `JS.joint_inference`
na konfigurację z jawnym τ i d_min = −W, d_max = +W. Bez Viterbiego, niezależnych profili, Gaussa, cięcia dodatniego
dG, renormalizacji / potęgowania zapisanych marginałów, przycinania q z W = 30 do mniejszego W. f / h_min / K
identyfikują źródło i wybierają ścieżkę — nie wchodzą do kernela ani kluczy treści. Student nadal tylko `forward(x)`;
id / f / h_min / τ / W to adresowanie, nie cechy.

## 4. Identyfikatory i klucze

- `soft_teacher_id = <source>__tau<τ kanoniczne>__W<W>__tev2` (τ: najkrótszy round-trip repr bez wykładnika,
  `soft_targets.canon_tau`; różne floaty nigdy nie mają tego samego tekstu).
- `source_key` (niezależny od τ / W): source id, sha256 ścieżki, klucz nauczyciela, status, terminal, zakres, data_key,
  minuta terminalna.
- `content_key`: source_key, data_key, horyzont źródła i `label_dependency_end`, minuta terminalna, τ, W, zakres,
  hash polityki, metoda, wersja etykiet, polityki, klasy, indeksowanie, klucz kodu (`run.CODE_FILES_JOINT`).
- Manifest konfiguracji zapisuje osobno: źródło z proweniencją, wymiary rodziny, klucz treści, rejestr decyzji,
  rewizję kodu (git).

## 5. Eksport

Na konfigurację `configs/<soft_teacher_id>__<content_key>/`: `labels.parquet` (row, decision_ns, label_minute_ns,
in_support, q_flat, q_long, q_short; wiersze [0, L), q[t] = pozycja po open t + 1, in_support = row ≥ 43 200),
`event_marginals.parquet` (event_id, delta, c_row, c_ns, domain_status, rho float64), `events.parquet` (moment i
rodzaj zmiany źródła + diagnostyka zdarzeń), `manifest.json` (ostatni, z sha256 i rozmiarami plików). Klasa źródła
osobno, raz na źródło: `sources/<id>/source_reference_only.parquet` (rola `source_reference_only`). Kontrole
(tolerancje TE v2): masa ρ 1e-9, masa q float64 1e-9, marginały par vs ρ 1e-9, log Z przód / tył 1e-8, konwersja
float32 1e-7, masa po float32 1e-6; skończoność, nieujemność, zero poza domeną, świadek przesunięcia 0, brak błędów
wyceny, rosnące zdarzenia, zgodne indeksy i horyzont. Niezaliczonych kontroli nie naprawia się clippingiem ani
renormalizacją. Cache hit tylko przy kompletnym manifeście z tym samym kluczem treści, statusie COMPLETE i zgodnych
hashach wszystkich plików; wznowienie przelicza wyłącznie brakujące / uszkodzone. Tensory par nie są zapisywane.

Reużycie: eksporty TE v2 τ = 0,001 / W = 15 dla f0.25_h0 i funl_h0 (`soft_position_v2/joint_labels`, c8340ee)
wchodzą jako `reused`, gdy klucz `run.joint_key` przeliczony teraz jest równy i manifest jest COMPLETE; ich pliki i
manifesty pozostają nietknięte (rodzina zapisuje hashe w `reused/<id>/reuse.json`), weryfikacja przelicza je teraz i
porównuje bitowo. Identyczne q dwóch wariantów: oba wpisy logiczne zostają (`alias_groups`).

## 6. Wykonanie

Grupowanie po źródle: rynek, koszty i siatka zgodności raz na proces; ścieżka i zgodność `labels.reference_side` raz
na źródło; dla każdego W trzy τ. Jeden proces, Numba prange w kernelu par; forward / backward sekwencyjne w łańcuchu.
Bez cache czynników par między τ (kernel par ≤ 20% czasu; każda para (τ, W) to pełna nowa inferencja). Porcjowanie
technicznie dostępne (bitowo zgodne), wybór z pomiaru (`--bench`). Status per konfiguracja w `status.json`, błąd
jednej konfiguracji nie jest pomijany w wyniku. EcoQoS wyłączany (`high_qos`). Holdout nieczytany (DevMarket kroi
development przed materializacją).

## 7. Rejestr

`registry.json`: 216 wpisów (także przy aliasach) — konfiguracja → źródło → okres → artefakt → kontrole → hash
(`soft_teacher_id`, wymiary, `target_kind`, status, `label_dependency_end`, horyzont, źródło z sha256, origin,
katalog, content_key, sha256 manifestu i plików, plik klasy źródła). `complete` tylko przy 216 COMPLETE.
`verify.json`: odczyt loaderem wszystkich 216, kontrole plików, porównanie centralnych reużyć, hashe historyczne.
Status rodziny COMPLETE wymaga wszystkich 216.

## 8. Kontrakt odczytu (`target_eng/soft_targets.py`)

- `load(soft_teacher_id, label_dependency_end=..., rows=None)` → q float32 (N, 3) FLAT / LONG / SHORT, wiersze i
  minuty decyzji, minuty etykiet, maska wsparcia, zweryfikowany manifest, `target_kind = soft_position_probabilities`.
  Bez int64 / argmax / średniej −1/0/+1 / target_delta_log. Inny `target_kind`, brak artefaktu, niezgodny hash,
  niekompletny manifest = błąd (`UnsupportedTargetKind`, `NotAvailable`, `IntegrityError`) — nigdy fallback do hard / Q.
- **Ochrona horyzontu**: `label_dependency_end` jest wymagane i musi być równe końcowi zależności artefaktu. Pełny
  eksport (2026-08-01) nie może być przycięty i użyty jako targety treningu kończącego się wcześniej; fold potrzebuje tej
  samej czwórki (źródło, τ, W, semantyka) na referencji rozwiązanej na własnym prefiksie i soft policzonego na tym
  prefiksie. `find` / `required_artifact` wskazują artefakt albo jawnie zgłaszają brak ze specyfikacją; nic nie liczą
  przy odczycie. Podzbiór wierszy (`rows`) tylko w roli tego samego pełnego horyzontu (diagnostyka / proces z tym
  nadzorem) — nie zmienia końca zależności. Horyzont lub minuty w holdoucie = `HorizonError`.
- Klasa źródła wyłącznie jawnie: `load_source_class_diagnostic` (rola `source_reference_only`).
- `signature(st)` (target_kind, soft_teacher_id, label_dependency_end, content_key, labels_sha256, rows) musi wejść do
  kluczy przyszłej selekcji cech, preprocessingów zależnych od targetu, eksperymentów i treningów. Wynik dopasowany do
  innego τ / W / horyzontu nie jest wynikiem tej konfiguracji; wartości wskaźników niezależne od targetu można dzielić.

## 9. Generator cech — granica (migracja NIE wykonana w tym zakresie)

Metryka v4 (score_v4, strata adv-sq-minute-1.0 na przewagach Q_log(a) − Q_log(KEEP) z maskami legalności) to inny
obiekt niż q. Stara ścieżka jawnie odmawia soft: `featgen/soft_guard.py` instalowany na `featgen.data.load_targets` z
`featgen/__init__.py` (poza hashowanymi modułami score v4 — hashe kampanii bez zmian); id soft albo `target_kind` inny
niż `oracle_action_delta_log_v1` → `UnsupportedTargetSemantics` (bez Q, one-hot, argmax(q)). Miejsca migracji (wejścia /
wyjścia) opisuje raport. Nowej straty / metryki generatora nie wybiera się w tym zadaniu; nie uruchamia się feature-fit;
stare zestawy cech `d511f4fafd7e` zostają historyczne (nie były selekcjonowane pod soft). Obsługa soft CE w Studentach
istnieje, ale treningi nie są uruchamiane.

Stan końcowy zadania może być jednocześnie: generation COMPLETE, loader soft READY, migracja metryki generatora
NOT_PERFORMED_IN_THIS_SCOPE.

## 10. Granice

Bez treningów Studentów i predykcji, kampanii selekcji / generatorów, nowych (f, h_min) / h_max / cooldown / ε, tabel
Q, exact global regret, holdoutu, refitów, handlu, ponownego solve źródeł, automatycznych eksportów 216 × 9 foldów.
Po obliczeniu i udostępnieniu rodziny etap jest zamknięty; wynik nie rozszerza zgody.
