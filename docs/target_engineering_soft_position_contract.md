# Target engineering — miękkie targety pozycji z kosztu przesunięcia zmian (v1, 2026-11-13)

Protokół `target_engineering_soft_position_v1`; config `configs/target_engineering_soft_position_v1.json`; kod
`src/trilevel_v1/target_eng/` (`costs_v1`, `sources`, `shift_profiles`, `soft_labels`, `soft_ce`, `run`, `report`);
skrypt `scripts/run_target_engineering.ps1`; testy `tests/test_target_engineering_soft_position.py`; raport
[reports/target_engineering_soft_position_20261113.md](../reports/target_engineering_soft_position_20261113.md);
wyniki `data/results/target_engineering/soft_position_v1/` (poza gitem). Instrukcja
`TRILEVELOPTTRADER_TARGET_ENGINEERING_SOFT_POSITION_20261113.md` (v1).

## 1. Zasada decyzji

Użytkownik **zabrania samodzielnego podejmowania nowych decyzji planistycznych** (we wszystkich projektach).
Ustalenia z §2 są wiążące; szczegóły techniczne ich wykonania są opisane niżej; wybory badawcze nieuzgodnione (§7)
mają w configu `null`, a kod nie ma dla nich wartości domyślnych. Zgoda na tę warstwę nie jest zgodą na kampanię
treningową, refity, strojenie τ, nowe Oracle'e, feature-fit ani ponowne liczenie optimum / Q.

## 2. Ustalenia użytkownika (2026-11-12/13)

| Obszar | Ustalenie |
| --- | --- |
| Target | pozycja FLAT/LONG/SHORT w każdej minucie; miękkość dotyczy czasu zmiany pozycji |
| Przesunięcia | −15…+15 min na siatce 1-min, z zerem — **robocze założenie planistyczne**, zmiana wymaga uzgodnienia |
| Kształt chmury | z ekonomicznej oceny przesunięć; bez symetrii i bez Gaussa |
| Parametry nauczyciela | target engineering nie dostaje f, K, h_min, ε, budżetu ani masek |
| Wycena | znormalizowana, 1× przy wejściu, ciągłe q stałe w transakcji, prowizje i funding, bez lotów |
| Dokładność | bez globalnego regretu z lotami i propagacji kapitału przez dalszą historię |
| Funding na granicy | minuta settlementu dozwolona; „zakładamy zawsze, że nie udało się uniknąć fundingu” |
| Niepewna taryfa | okno dozwolone; dwie graniczne taryfy, wybór gorszej dla danego wykonania |
| Odwrócenie | jedna zmiana, dwa wykonania na tym samym open, oba koszty, przesuwane razem |
| Granica Studenta | model widzi wyłącznie rynek (`forward(x)`), bez konta, poprzedniej predykcji, parametrów Oracle'a |
| Próbki | waga każdej kwalifikującej się minuty = 1; wagi momentów są częścią etykiety |

## 3. Polityka kosztów `continuous_shift_score_v1` (nowa, osobna od solvera / replayu)

- **Wykonanie**: fill na open minuty i ≥ 1, gdy `valid[i]` i `valid[i−1]` (dotychczasowy kontrakt decyzji po close
  i−1, bez przenoszenia przez lukę) oraz skończona cena i stawka. **Minuty settlementu i okna niepewnej taryfy nie są
  wyłączane** (stara maska `horizon().exe` i stare X/Y nie są dziedziną buildera; tablice budowane z `Market`).
- **Taryfa** `fee_tier0_taker_uncertain_worst_of_two_v1`: tier-0 taker wersji obowiązującej w chwili filla; w oknie
  niepewności obie graniczne wersje, wybór większej stawki ze znakiem (mniejszy rebate = gorszy) — jak
  `FeeResolver(on_uncertain="max")`. Ta sama stawka wejścia w sizingu. Źródło i niepewność w
  `fee_schedule_history.json` bez zmian. Na developmencie: 2025-05-05 02:00–06:00 → 0,00045 (zamiast 0,00035/0,00045).
- **Funding**: F[x] = Σ ref_px·rate settlementów minuty x (NaN bez ceny → status, nigdy 0). Pozycja strony s trzymana
  przez minutę x dostaje −s·q·F[x]. Wnętrze transakcji (minuty ściśle między wejściem a wyjściem; do L włącznie przy
  wycenie mtm_v2) z prefiksu.
- **Granica** `funding_boundary_never_avoided_v1` (fill na open minuty z settlementem, kolejność nieznana):
  obciążenie strony zaangażowanej (wyjście: strona zamykana, wejście: strona otwierana) jest **zawsze księgowane**.
  **PENDING** (brak produkcyjnego score, blokada semantyki — nie niedopuszczalność minuty): potencjalny **wpływ** przy
  zwykłym wejściu / wyjściu oraz **każdy niezerowy settlement przy odwróceniu** (nierozstrzygnięte: którą ilość q
  obciążyć i kolejność względem sizingu nowej strony). Odwrócenie = jedno zdarzenie settlementu, nigdy dwa niezależne
  naliczenia ani automatyczna kompensata. Scenariusze **tylko diagnostyczne**: D1 settlement przed fillem, D2 po
  fillu, D3 tylko obciążenia (jedna strona płacąca, jej q).
- **Terminal** mtm_v2: wycena close[L] bez prowizji wyjścia; koniec nie jest zdarzeniem ani zleceniem.
- Brak L2, spreadu, głębokości, impactu, limitów wolumenu; slippage 0; „fill” = wykonanie w modelu.

## 4. Score i profile

q = E/(P_j(1+f_j)), m = 1 + r/(P_j(1+f_j)), G = Σ log m_k (r: cena, obie prowizje, funding). Zdarzenie = zmiana strony
(OPEN, CLOSE, REVERSAL); kandydat u+δ przy zamrożonych pozostałych momentach; dG(δ) = G(przesunięty) − G(źródło), obie
strony w nowej polityce. Zwykłe przesunięcie zmienia jeden czynnik, odwrócenie dwa sąsiednie; reszta się skraca (dG
niezależne od kapitału). Koszt O(N + M·B), kernel Numba nopython `parallel` po zdarzeniach, float64, bez fastmath.

Statusy kandydata: `OK`, `OUT_OF_HORIZON`, `NO_DATA`, `ORDER_CONFLICT_COINCIDENT` (ten sam open co sąsiednie
zdarzenie — nie sklejamy w nowy typ operacji), `ORDER_CONFLICT_CROSSING`, `PENDING_FUNDING_SEMANTICS`,
`NO_FUNDING_PRICE`, `NONPOSITIVE_MULTIPLIER`, `NONFINITE`, `BASE_UNSCORABLE`; poza OK dG = NaN. Brak filtrów h_min /
K / ε / forced KEEP. **dG > 0 nie jest obcinane**: źródło nie jest optimum nowego score; dG nie jest certyfikowanym
regretem. `source_reference_policy` (stara ścieżka z lotami i dawną maską) i `scoring_policy` są zapisywane osobno;
niezgodność polityk **nie** uruchamia regeneracji nauczyciela.

Źródła: istniejące ścieżki z manifestu refitu `refit_20261112` (`oracles/<id>/references.json` →
`development_reference`, klucz `6216a67952f4dea9`), sha256 pliku w manifeście; loader nie czyta f / K / h_min.
Foldy: `sources.fold_source` (ścieżka z wiedzą do własnego końca); nic nie jest wycinane z późniejszej ścieżki full.
Holdout nie jest czytany.

## 5. Etykiety i loss (kod gotowy, eksport zablokowany)

w_k(δ) = softmax po kandydatach OK jednego zdarzenia (odjęcie maksimum), F_k(p) = Σ w(T ≤ p),
q_t = (1−F_k(t+1))·onehot(a) + F_k(t+1)·onehot(b), klasy FLAT/LONG/SHORT; poza obszarem niepewności one-hot strony
źródła. Kandydaci bez score nie dostają wagi (raportowane). Zdarzenie z kandydatem PENDING → wiersze PENDING (NaN).
Kolizja sąsiednich chmur (cmin_{k+1} ≤ cmax_k po kandydatach OK/PENDING) → wiersze PENDING (NaN); brak domyślnej
polityki (`collision_policy` ≠ None → `NotImplementedError`). Soft CE: `soft_ce.soft_loss_rows` =
−Σ q·log_softmax, średnia po minutach z wagą 1; one-hot = dotychczasowa CE (test na PyTorch 2.14.1). Bez dodatkowego
label smoothing, class weights, focal, filtrowania minut. `run --export-labels` odmawia, dopóki config ma `null`.

## 6. Zapis i klucz

`raw_profiles/<oracle>__<range>__<key>/{profiles,events,shift_curves}.parquet` + `manifest.json` (atomowo, nowy
katalog). Klucz: hash danych, sha256 ścieżki, granice, L, hash kodu `costs_v1`+`shift_profiles`, polityka i jej hash,
terminal, zakres ±15, siatka. oracle_id = adresowanie / proweniencja. Surowe profile nie zależą od τ ani polityki
kolizji. Stare runy, etykiety, modele, predykcje i `frozen_manifest` nie są zmieniane; `market.horizon`,
`oracle_solver`, `replay` bez zmian (historyczne runy odtwarzalne w swojej polityce).

## 7. Decyzje użytkownika (otwarte)

1. **τ**: wartość, skala między Oracle'ami (wspólna / per Oracle), sposób doboru (bez HPO, bez holdoutu).
2. **Kolizje chmur**: sposób złożenia profili sąsiednich zmian (funl_h0: 97% zdarzeń w kolizjach).
3. **Graniczny funding**: wpływy przy zwykłym wejściu / wyjściu oraz odwrócenie (ilość q, kolejność wobec sizingu).

Po decyzjach: eksport etykiet z zatwierdzonym τ i polityką kolizji dopisanymi do klucza. Nowy eksperyment
treningowy (Oracle'e, foldy, epoki, budżet, kryterium) wymaga osobnej zgody; dawna kalibracja epok nie jest
zwalidowana dla nowego targetu.
