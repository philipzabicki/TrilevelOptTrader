# Target engineering — miękkie targety pozycji (v2, 2026-11-13: wspólny rozkład przesunięć, τ, funding)

Protokół `target_engineering_soft_position_v2` (v1 = etap `d55a216`, historia w §10); config
`configs/target_engineering_soft_position_v1.json` (wersja 2.0); kod `src/trilevel_v1/target_eng/` (`costs_v1`,
`sources`, `shift_profiles`, `joint_shift`, `soft_labels`, `soft_ce`, `run`, `report`); skrypt
`scripts/run_target_engineering.ps1`; testy `tests/test_target_engineering_joint.py` (v2) i
`tests/test_target_engineering_soft_position.py` (v1 + wspólne); raport
[reports/target_engineering_soft_position_joint_20261113.md](../reports/target_engineering_soft_position_joint_20261113.md)
(v1: [reports/target_engineering_soft_position_20261113.md](../reports/target_engineering_soft_position_20261113.md));
wyniki `data/results/target_engineering/soft_position_v2/` (v1: `soft_position_v1/`; poza gitem). Instrukcja
`TRILEVELOPTTRADER_TARGET_ENGINEERING_SOFT_POSITION_20261113.md` wersja 2.

## 1. Zasada decyzji

Użytkownik **zabrania samodzielnego podejmowania nowych decyzji planistycznych** (we wszystkich projektach). Trzy
rozwiązania przedstawione po etapie v1 zostały **zatwierdzone przez użytkownika 2026-11-13** (§2). Inne wybory
badawcze nadal wymagają uzgodnienia. Zgoda na tę warstwę nie jest zgodą na trening, nową kampanię Studentów, strojenie
τ, nowe Oracle'e, feature-fit, solver Oracle'a, tabele Q ani ocenę holdoutu. Lokalna inferencja rozkładu przesunięć
jest częścią target engineering, nie wznowieniem optymalizacji Oracle'a.

## 2. Rejestr decyzji planistycznych

**τ = 0,001 oraz ±15 minut są naszymi jawnymi decyzjami planistycznymi. τ nie było strojone i nie jest udowodnionym
optimum. Wspólna wartość może później zostać zmieniona po uzgodnieniu z użytkownikiem.**

| Ustawienie | Wartość i pochodzenie |
| --- | --- |
| τ | 0,001 w jednostce logarytmicznej zmiany wyniku (`log_growth`) |
| Zakres τ | wspólne dla wszystkich Oracle'ów (`common_fixed`); wykonano dwa zatwierdzone źródła |
| Pochodzenie τ | jawna decyzja planistyczna użytkownika, zatwierdzona 2026-11-13 (`user_approved_planning_decision`) |
| Strojenie τ | nie wykonano (`tuned: false`); wartość nie jest wynikiem HPO ani walidacji |
| Znaczenie τ | ekonomiczna miękkość rozkładu: harmonogram tracący R log ma wagę exp(−R/τ) wariantu bez straty (R = 0,001 → 0,368 przed normalizacją); nie stała teoretyczna, nie wynik danych, nie optimum |
| Zmiana τ | możliwa później po uzgodnieniu; nowa wartość = nowy klucz etykiet |
| Zakres przesunięć | −15…+15 min na siatce 1-min, z zerem |
| Pochodzenie ±15 | wcześniejsze robocze założenie planistyczne (`user_planning_assumption`), nie właściwość metody |
| Kolizje | wspólny rozkład po uporządkowanych przesunięciach wszystkich zmian, forward–backward (`joint_ordered_shift_forward_backward_v1`) |
| Graniczny funding | niekorzystna kolejność settlementu i wykonania (`funding_boundary_adverse_order_v2`, §3) |

Config zapisuje τ z proweniencją (`tau.value/scope/units/provenance/approved_on/tuned/revision_requires_user_agreement`);
`run.validate_decisions` porównuje go z zatwierdzonym zapisem w kodzie — brak pola lub rozbieżność **odmawia**
(exit 2), bez zastępczej skali. Kernele przyjmują τ jawnie (bez wartości domyślnej). Bez normalizacji profili per
Oracle / zdarzenie / medianę / zmienność / rozpiętość i bez osobnych τ: ta sama strata dostaje tę samą względną wagę.

Ustalenia v1 bez zmian: target = pozycja FLAT/LONG/SHORT; target engineering nie dostaje f, K, h_min, ε, konta, budżetu
ani masek (oracle_id tylko adresuje pliki); wycena ciągła 1× przy wejściu, q stałe, bez lotów, slippage 0, mtm_v2;
Student widzi tylko rynek (`forward(x)`), waga minuty 1.

## 3. Polityka kosztów `continuous_shift_score_v2` (nowa; v1 zachowana)

- **Wykonanie**: fill na open minuty i ≥ 1, gdy `valid[i]` i `valid[i−1]`, skończona cena i stawka; **minuty
  settlementu i okna niepewnej taryfy dostępne**.
- **Taryfa** `fee_tier0_taker_uncertain_worst_of_two_v1` (bez zmian): w oknie niepewności większa stawka ze znakiem z
  dwóch granicznych (2025-05-05 02:00–06:00 → 0,00045), ta sama w rezerwie sizingu. Bez tierów, stakingu, referral.
- **Funding wewnątrz trzymania**: F[x] = Σ ref_px·rate settlementów minuty x; pozycja strony s dostaje −s·q·F[x] ze
  znakiem (wpływy podczas trzymania zostają). Brak ceny → status / błąd, nigdy 0.
- **Granica** `funding_boundary_adverse_order_v2` (zatwierdzona): na każdej granicy transakcji składnik na jednostkę
  min(−s·F, 0) — obciążenie księgowane, potencjalny wpływ nieprzyznany. Odwrócenie: jedna płatność strony płacącej
  według jej q; stara strona płaci **przed** sizingiem nowej (składnik w czynniku starej transakcji), nowa strona
  **po** swoim sizingu (w czynniku nowej transakcji); bez kompensaty, bez podwójnej płatności.

  | Zmiana | Stawka | Płatnik i ilość | Kolejność wobec nowego sizingu |
  | --- | --- | --- | --- |
  | LONG→SHORT | dodatnia | stary LONG, q_old | przed |
  | SHORT→LONG | dodatnia | nowy LONG, q_new | po |
  | LONG→SHORT | ujemna | nowy SHORT, q_new | po |
  | SHORT→LONG | ujemna | stary SHORT, q_old | przed |

  Arytmetyka = dawny diagnostyczny wariant D3 v1 (sprawdzone: matematyka i kolejność sizingu zgodne z tabelą; test
  niezależną symulacją gotówki, która stosuje kolejność jawnie, oraz wzorem ręcznym dla czterech przypadków). Brak
  statusu PENDING. Reguła jest na settlement; kernel liczy na minutę — eksport odmawia, jeśli minuta ma > 1
  settlement (development: maks. 1).
- **Terminal** mtm_v2: wycena close[L] bez prowizji wyjścia, horyzont źródła bez zmian.
- Solver, replay i stare runy bez zmian; `source_reference_policy` (stara ścieżka z lotami) i `scoring_policy`
  zapisywane osobno; źródło nie jest certyfikowanym optimum nowej polityki.

## 4. Rodzina harmonogramów

Zachowujemy kolejność i rodzaje zmian źródła (OPEN / CLOSE / REVERSAL; odwrócenie = jedna zmiana, dwa fille na
jednym open). Zmiana k przesuwa się do T_k ∈ D_k = {u_k−15, …, u_k+15} ∩ [1, L] ∩ minuty wykonywalne, przy
T_1 < … < T_M (bez sklejania dwóch zmian na jednym open). **Domeny tworzone od nowa z danych** — dawne
ORDER_CONFLICT profili v1 nie wykluczają momentów. Źródło (wszystkie przesunięcia 0) musi być poprawnym członkiem
rodziny; inaczej konkretny błąd (`JointFamilyError`), nigdy fallback. Bez masek K / h_min / ε i minimum holdu.

## 5. Rozkład i inferencja (`joint_shift.joint_inference`)

G(T) = Σ log m transakcji; transakcja między zmianami k i k+1 strony s_k ≠ 0 to czynnik parowy g_k(T_k, T_{k+1})
(obie prowizje raz, funding §3), odcinek FLAT = 0, start FLAT, otwarta pozycja po ostatniej zmianie = wycena mtm_v2.
P(T) = exp[(G(T) − G_source)/τ]/Z po wszystkich poprawnych harmonogramach; dG > 0 zachowane.

Forward–backward po łańcuchu (stan warstwy = moment T_k, przejście a→b tylko przy a < b i poprawnej wycenie, waga
(g − g_source)/τ): marginały ρ_k(c) = P(T_k = c) i pary ξ_k(a, b) — suma po wszystkich harmonogramach, nie Viterbi.
Log-sum-exp z normalizacją warstw, skumulowane normalizatory sumą Neumaiera, float64, bez fastmath. Koszt
O(M·B² + N), B = 31; tensory par porcjami (`chunk_layers`, ponowne liczenie w przebiegu wstecz) lub w całości —
wynik bitowo identyczny dla każdej porcji, liczby wątków i powtórzenia (test). `restrict_domain` służy wyłącznie
testom / diagnostyce (zamrożenie pozostałych momentów → rozkład warunkowy = softmax pojedynczych dG/τ v2).

## 6. Etykiety

Wiersz decyzji t → pozycja po open t+1 (p = t+1):
q_p(c) = Σ_k [klasa(s_k) = c]·P(T_k ≤ p < T_{k+1}) = onehot(s_0) + Σ_k F_k(p)·(onehot(s_k) − onehot(s_{k−1})).
P(T_k ≤ p < T_{k+1}) liczone z ξ wyłącznie sumami nieujemnych składników (nieujemne z konstrukcji), w O(N + M·B²).
Klasy FLAT 0, LONG 1, SHORT 2; mieszanka LONG/SHORT nie tworzy FLAT. Eksport: wszystkie wiersze [0, L) z
`in_support` (wsparcie = dotychczasowe [warm, L−1], warm = 43 200), float32 po kontroli konwersji. Soft CE bez zmian:
loss_t = −Σ_c q[t,c]·log_softmax(logits[t])[c], waga 1, bez wygładzania, wag klas, focal, progów, histerezy.

**Kontrole (tolerancje ustalone przed eksportem, config `joint.checks`)**: masa ρ i q |Σ − 1| ≤ 1e-9; log Z przód /
tył ≤ 1e-8; Σ_b ξ = ρ i Σ_a ξ = ρ ≤ 1e-9; masa poza domenami = 0; rosnące nośniki marginałów; skończoność,
nieujemność; float32: błąd konwersji ≤ 1e-7, masa ≤ 1e-6. **COMPLETE** tylko przy zerze błędów wyceny (brak ceny
fundingu, m ≤ 0, nieskończone) i spełnionych kontrolach; inaczej `INCOMPLETE` z powodami, bez normalizacji / clippingu.

## 7. Zapis i klucz

`<root>/joint_labels/<oracle>__<range>__<key>/{labels,event_marginals,events}.parquet` + `manifest.json` (pliki
atomowo, manifest na końcu z `complete`). Klucz: hash danych, sha256 ścieżki, zakres, L i terminal, polityka v2 z
hashem, polityki fee / funding, hash kodu (`costs_v1`, `shift_profiles`, `soft_labels`, `joint_shift`), ±15 i pełne
domeny, siatka, metoda i wersja etykiet, τ z zakresem `common_fixed`, proweniencja decyzji. Manifest: rejestr decyzji,
źródło, kontrole, `export_status`, diagnostyka, czasy. Tensory par nie są zapisywane (odtwarzalne z pól klucza).
oracle_id = adresowanie; mutacja metadanych f / K / h_min / ε przy tej samej ścieżce nie zmienia wyniku.

## 8. Źródła

Gotowe ścieżki z manifestu refitu `refit_20261112` (`development_reference`, klucz `6216a67952f4dea9`), sha256 w
manifeście; loader nie czyta f / K / h_min. Foldy: `sources.fold_source` (wiedza do końca własnego treningu). Holdout
[2026-08-01, 2026-11-03) nie jest czytany. Wykonane źródła: f0.25_h0 i funl_h0 (te same co w v1).

## 9. Granica dalszej pracy

Etykiety są gotowe dla dwóch źródeł developmentu. Przyszły eksperyment Studentów (Oracle'e, foldy, epoki, budżet,
kryterium wyboru) wymaga osobnego uzgodnienia; zmiana targetu nie dowodzi poprawy imitacji ani wyniku ekonomicznego.
Nowy score nie jest globalnym regretem modelu z lotami.

## 10. Historia — etap v1 (`d55a216`)

Surowe profile pojedynczych przesunięć przy zamrożonych sąsiadach w polityce `continuous_shift_score_v1`
(`funding_boundary_never_avoided_v1`: wpływy na granicy i każdy settlement na odwróceniu = PENDING; diagnostyka
D1/D2/D3), statusy ORDER_CONFLICT względem starych minut sąsiadów, etykiety per zdarzenie z wierszami PENDING przy
kolizjach. Wyniki w `soft_position_v1/raw_profiles` zostają; **nie są finalnym targetem**. Odtworzenie:
`run --profiles-v1` (`build_profiles(..., "continuous_shift_score_v1")`; klucz zawiera hash kodu, więc nowy przebieg
tworzy nowy katalog). W v2 `build_profiles(..., "continuous_shift_score_v2")` daje warunkowy widok pojedynczej zmiany
(diagnostyka „profil lokalny vs wspólny marginał”).

## Użycie w pilotażu Studentów (2026-11-13)

Pilotaż `student_soft_target_pilot_v1` ([kontrakt](student_soft_target_pilot_contract.md)) buduje etykiety tym samym
builderem joint v2 osobno dla każdej referencji treningowej foldu (rynek do końca treningu foldu); eksporty
developmentu z tego etapu nie są etykietami foldów. τ / ±15 / polityki bez zmian.

## Rodzina 216 miękkich nauczycieli (2026-11-13, protokół `soft_oracle_family_v1`)

Instrukcja `TRILEVELOPTTRADER_SOFT_ORACLE_FAMILY_216_20261113.md` v1: użytkownik zatwierdził siatkę 24 źródeł × τ ∈
{0,0003; 0,001; 0,003} × W ∈ {5; 15; 30} = 216 konfiguracji (kontrakt
[soft_oracle_family_contract.md](soft_oracle_family_contract.md)) oraz **soft jako dalszy rodzaj nadzoru** w kierunku
generator cech → Student; hard pozostaje źródłem, archiwum i diagnostyką. τ i W to nasze decyzje planistyczne (siatka
zatwierdzona, nie strojona, bez wybranego optimum). Rodzina używa tej samej semantyki v2 (§3–§6) przez osobny,
wersjonowany tryb (`target_eng/family.py`, `APPROVED_FAMILY`); jednopunktowy rejestr §2 (τ = 0,001, ±15) i strażnik
`run.validate_decisions` dla historycznego CLI pozostają bez zmian, a eksporty §7 (f0.25_h0, funl_h0) wchodzą do
rodziny jako `reused` bez modyfikacji plików. Wspólny odczyt dla kolejnych etapów: `target_eng/soft_targets.py`
(ochrona horyzontu i holdoutu, bez fallbacku do hard / Q). To zadanie nie uruchamia feature-fit, migracji metryki
generatora ani treningów.
