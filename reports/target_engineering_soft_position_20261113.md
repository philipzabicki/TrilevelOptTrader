# Target engineering: miękkie targety pozycji z kosztu przesunięcia zmian — raport etapu (2026-11-13)

> **Aktualizacja 2026-11-13 (etap v2):** użytkownik zatwierdził trzy decyzje z §7 (wspólne τ = 0,001 jako jawna
> decyzja planistyczna bez strojenia, wspólny rozkład po uporządkowanych przesunięciach z forward–backward, graniczny
> funding według niekorzystnej kolejności). Etykiety wyeksportowano dla obu źródeł —
> [raport v2](target_engineering_soft_position_joint_20261113.md). Poniższy tekst opisuje etap v1 i jest historyczny;
> surowe profile v1 nie są finalnym targetem.


Kontrakt: [docs/target_engineering_soft_position_contract.md](../docs/target_engineering_soft_position_contract.md);
config `configs/target_engineering_soft_position_v1.json`; kod `src/trilevel_v1/target_eng/`. Dane: tylko
development [2025-03-22 10:48, 2026-08-01); holdout nie był czytany. Żadnego treningu, solvera, tabel Q ani
regeneracji referencji.

## 1. Status

| Element | Stan |
| --- | --- |
| Kod (polityka kosztów, loader, kernel profili, etykiety, soft CE, CLI, raport) | **gotowy, przetestowany** (23 testy warstwy + strażnik wydajności) |
| Pokrycie score kandydatów | f0.25_h0: 98,5% OK; funl_h0: 44,2% OK (reszta głównie konflikty kolejności); szczegóły §3 |
| Finalne etykiety | **NIEGOTOWE — czekają na decyzje użytkownika** (τ, kolizje chmur, graniczny funding); eksport odmawia |
| Przyszły trening | **niezatwierdzony**; nic nie uruchomiono |

„Surowe profile gotowe” nie oznacza „target zatwierdzony”. Samo wygładzenie nie obiecuje poprawy J ani PnL.

## 2. Co zbudowano

- **Polityka `continuous_shift_score_v1`** (osobna od solvera / replayu, wersjonowana, hash `5f9df1b312925702`):
  wykonanie na open, gdy minuta i poprzednia są ważne; minuty settlementu i okno niepewnej taryfy **nie są
  wyłączane** (development: +11 912 minut settlementu i +240 minut taryfy wobec starej maski); w oknie 2025-05-05
  02:00–06:00 stawka 0,00045 (gorsza z 0,00035 / 0,00045); funding prefiksami, granica wg „nie udało się uniknąć”.
- **Builder** O(N + M·B): zdarzenia OPEN / CLOSE / REVERSAL, 31 kandydatów (±15), jeden czynnik transakcji na
  przesunięcie (dwa przy odwróceniu), statusy zamiast zer, dG > 0 zachowane.
- **Etykiety**: softmax po momentach jednego zdarzenia (τ wymagane jawnie, bez wartości domyślnej), CDF pozycji,
  q (N, 3) FLAT/LONG/SHORT, wykrywanie kolizji, wiersze PENDING jako NaN. **Soft CE** zgodna z dotychczasową CE dla
  one-hot (strata i gradient, PyTorch 2.14.1+cu130).
- Kontrola spójności nowej wyceny: G źródła w nowej polityce = 10,136579 (f0.25_h0) i 128,035307 (funl_h0) wobec
  log_opt nauczyciela z lotami 10,136528 i 128,035266 (różnica = zaokrąglanie q do lota, oczekiwana).
- Zgodność indeksów: seria strony z listy transakcji = `labels.reference_side` istniejącego pipeline'u (oba źródła).

## 3. Benchmark na developmencie (rzadkie i gęste źródło)

Źródła (ścieżki z manifestu refitu `refit_20261112`, klucz `6216a67952f4dea9`; wybór tylko jako reprezentatywne
obciążenie, nie wybór nauczycieli): `f0.25_h0` (124 transakcje, 131 zdarzeń) i `funl_h0` (73 595 transakcji,
73 715 zdarzeń). Liczności z developmentu, nie z holdoutu.

Sprzęt / wersje: Intel i7-13650HX (14 rdzeni / 20 wątków), 63,7 GB RAM, Windows 11 Pro 10.0.26300; Python 3.14.5
(`.venv-nn`), NumPy 2.5.4, Numba 0.68.1 (16 wątków), Polars 2.1.0. Backend: **Numba CPU** (nopython, parallel po
zdarzeniach); GPU nieużyte — kernel trwa < 0,1 s, transfer nie może się zwrócić (nie testowano na GPU). Kod mierzony
na drzewie roboczym nad `42137f2` (przed commitem tej zmiany). Komenda:
`powershell -File scripts\run_target_engineering.ps1 -Bench [-ColdJit]`; rekordy `bench_20261113T123831.json`
(zimny JIT) i `bench_20261113T123837.json` (cache Numby).

| Etap | f0.25_h0 | funl_h0 |
| --- | --- | --- |
| odczyt źródła (Parquet + sha256) | 0,013 s | 0,022 s |
| tablice kosztów (715 032 min) | 0,041 s | 0,040 s |
| zdarzenia | 0,0002 s | 0,003 s |
| kernel — 1. wywołanie na danych | 0,0004 s | 0,075 s |
| kernel rozgrzany, 7 powtórzeń: mediana [min–max] | 0,15 ms [0,15–0,25] | 92,6 ms [80,4–93,9] |
| oceny kandydatów / s (rozgrzany) | ~27 mln | ~24,7 mln |
| tabele Polars / diagnostyka | 0,001 / 0,007 s | 0,19 / 0,19 s |
| kontrola wyrównania indeksów (ob.prepare + reference_side) | 0,30 s | 0,28 s |
| zapis Parquet + manifest | 0,07 s | 1,33 s |

Wspólne: wczytanie rynku 0,87 s; pierwsze wywołanie kerneli (synteza) **2,69 s z kompilacją** / 0,32 s z cache;
całość obu źródeł **6,95 s (zimny JIT) / 4,65 s (cache)**; szczyt RSS procesu 1,8–2,0 GB. Wyniki powtórzeń kernela
identyczne bitowo; liczba wątków Numby (1 vs 16) nie zmienia wyników (test).

Pokrycie (31 przesunięć każdego zdarzenia, wszystkie statusy):

| Status | f0.25_h0 | funl_h0 |
| --- | --- | --- |
| kandydaci | 4 061 | 2 285 165 |
| OK | 3 999 (98,5%) | 1 009 057 (44,2%) |
| PENDING_FUNDING_SEMANTICS | 60 | 18 004 |
| ORDER_CONFLICT_CROSSING / COINCIDENT | 0 / 0 | 1 135 892 / 121 836 |
| NO_DATA (luki) / OUT_OF_HORIZON | 2 / 0 | 369 / 7 |
| NO_FUNDING_PRICE, NONPOSITIVE, NONFINITE, BASE_UNSCORABLE | 0 | 0 |
| zdarzenia z kandydatem PENDING | 60 / 131 (46%) | 18 004 / 73 715 (24%) |
| OK na minucie settlementu / niepewnej taryfy | 3 / 0 | 11 / 28 |

Kontrole na danych: dG(0) = 0 dokładnie; f0.25_h0 — moment źródła jest maksimum wszystkich 131 zdarzeń; funl_h0 —
13 kandydatów z dG > 0 w 3 zdarzeniach (maks. 0,0059 log), zachowane bez obcinania (nowa polityka ≠ polityka
nauczyciela; to nie jest certyfikat optimum).

## 4. Surowe dG(δ) — kształt i asymetria (bez τ)

![f0.25_h0](target_engineering_soft_position_20261113_figs/dG_by_shift_f0.25_h0.png)
![funl_h0](target_engineering_soft_position_20261113_figs/dG_by_shift_funl_h0.png)
![przykłady f0.25_h0](target_engineering_soft_position_20261113_figs/examples_f0.25_h0.png)
![przykłady funl_h0](target_engineering_soft_position_20261113_figs/examples_funl_h0.png)
![asymetria](target_engineering_soft_position_20261113_figs/asymmetry.png)

Tabele kwantyli dG po (rodzaj, δ): `target_engineering_soft_position_20261113_figs/shift_curves_<oracle>.csv`;
podsumowanie maszynowe: `.../summary.json`.

- Skala: mediana |dG| kandydatów OK (δ ≠ 0) = 0,0065 log (f0.25_h0) i 0,0020 log (funl_h0); rozpiętość dG w
  zdarzeniu (maks − min) mediana 0,0135 / 0,0042, q90 0,032 / 0,0094. dG(±1): mediana ≈ −0,0017…−0,0021 (f0.25_h0),
  ≈ −0,0009 (funl_h0).
- Profile są **asymetryczne**: dG(+k) ≠ dG(−k) w 98–100% zdarzeń; mediana dG(+k) − dG(−k) > 0 (późniejsze wykonanie
  średnio tańsze) — 0,15–1,0·10⁻³ (f0.25_h0), ~0,1·10⁻³ (funl_h0). Profile pojedynczych zdarzeń są nieregularne
  (nie Gauss, nie monotoniczne).
- Konsekwencja skali dla τ (do decyzji, nic nie wybrano): przy τ rzędu 10⁻⁴ log wagi skupią się prawie wyłącznie
  na momencie źródła (etykieta ≈ twarda); przy τ rzędu 10⁻² chmury f0.25_h0 obejmą znaczną część ±15 min, a dla
  funl_h0 będą prawie płaskie. Ta sama liczba τ działa więc różnie na rzadkie i gęste źródła (różna skala dG) — stąd
  pytanie o wspólną vs per-Oracle skalę.

## 5. Kolizje chmur

- f0.25_h0: **0 kolizji** (najmniejszy odstęp sąsiednich zdarzeń 128 min).
- funl_h0: **97,2% zdarzeń** w kolizjach (63 511 par, 8 160 grup, maks. grupa 101 zdarzeń, mediana grupy 14);
  mediana odstępu sąsiednich zmian 6 min. Przykład (manifest `examples`): odwrócenia 12:02 / 12:16 / 12:36 / 12:52
  (2025-03-22) — zakresy kandydatów [59, 87], [75, 103], [93, 123], [109, 139] nachodzą parami.
- Bez polityki kolizji etykiety gęstego źródła byłyby prawie w całości PENDING; nic nie zostało podzielone, skrócone,
  utwardzone ani usunięte.

## 6. Graniczny funding — liczność i wielkość niejednoznaczności

Zasada „nie udało się uniknąć fundingu” rozstrzyga obciążenia (księgowane: f0.25_h0 3, funl_h0 11 kandydatów OK na
minucie settlementu). Nierozstrzygnięte przypadki (status PENDING, każde zdarzenie ma najwyżej 1 takiego kandydata):

| Przypadek | f0.25_h0 | funl_h0 |
| --- | --- | --- |
| odwrócenie SHORT→LONG na minucie settlementu | 30 | 8 964 |
| odwrócenie LONG→SHORT | 27 | 9 003 |
| zwykłe wejście z potencjalnym wpływem | 2 | 19 |
| zwykłe wyjście z potencjalnym wpływem | 1 | 18 |

Rozrzut scenariuszy diagnostycznych (D1 przed fillem / D2 po fillu / D3 tylko obciążenia) na tych kandydatach:
mediana 2,3·10⁻⁵, q90 2,7·10⁻⁵, maks. 1,1·10⁻⁴ log (f0.25_h0); 2,5·10⁻⁵ / 2,5·10⁻⁵ / 4,6·10⁻⁴ (funl_h0) — około
1% typowego |dG|. Mały wpływ liczbowy, ale bez decyzji blokuje wagi 46% / 24% zdarzeń (blokada semantyki).

Tabela przypadków (kwota na jednostkę dla strony s: a = −s·F, F = ref·rate; F > 0: LONG płaci, SHORT dostaje):

| Wykonanie na minucie settlementu | F > 0 | F < 0 |
| --- | --- | --- |
| FLAT → LONG (wejście) | LONG płaci → **obciążenie księgowane** | LONG dostaje → **PENDING** |
| FLAT → SHORT (wejście) | SHORT dostaje → **PENDING** | SHORT płaci → **obciążenie księgowane** |
| LONG → FLAT (wyjście) | LONG płaci → **obciążenie księgowane** | LONG dostaje → **PENDING** |
| SHORT → FLAT (wyjście) | SHORT dostaje → **PENDING** | SHORT płaci → **obciążenie księgowane** |
| LONG ↔ SHORT (odwrócenie) | jedna strona płaci, druga dostaje → **PENDING** (które q, kolejność wobec sizingu) | j.w. |

## 7. Decyzje do podjęcia przez użytkownika

1. **τ** — wartość, wspólna czy per Oracle (skala dG różni się ~3× między źródłami), sposób doboru (bez HPO, bez
   holdoutu).
2. **Nakładające się chmury** — jak złożyć profile sąsiednich zmian (dotyczy praktycznie całego gęstego źródła, 0%
   rzadkiego).
3. **Graniczny funding** — (a) czy przy zwykłym wejściu / wyjściu potencjalny wpływ jest przyznawany, zerowany czy
   inny; (b) przy odwróceniu na minucie settlementu: obciążenie której ilości (q starej strony, q nowej, tylko strony
   płacącej) i czy rozliczenie następuje przed czy po sizingu nowej pozycji.

Po decyzjach: eksport etykiet (τ i polityka kolizji w kluczu) z istniejących surowych profili, bez ich przeliczania
(chyba że decyzja 3 zmieni wycenę — wtedy nowa wersja polityki i ~5 s przeliczenia na źródło).

## 8. Ograniczenia

- Score ciągły bez lotów, nie jest bitowo równy replayowi; przy przyszłym wdrożeniu wspólnych zasad do solvera /
  replayu potrzebna będzie zgodność obu implementacji.
- Źródłowe ścieżki są optimum starej polityki (loty, wyłączone settlementy / okno taryfy); nie regenerowano ich.
- Kandydaci bez score (luki, granice, konflikty) nie dostaną wagi w softmaxie — raportowane per zdarzenie.
- Etap obejmował 2 źródła developmentu; pozostałe źródła i foldy mają API (`sources.fold_source`), ale nie były
  liczone.
- GPU nietestowane (brak potrzeby przy obecnym czasie kernela).
