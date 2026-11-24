# RL BTC-PERP: okno historii × architektura × PPO na ciągłym replayu Hyperliquid

Polecenia użytkownika z 2026-11-24 (badanie okna i architektury; potem zmiana budżetu trwającej kampanii). Gałąź `rl/hyperliquid-env`, worktree `TrilevelOptTrader-rl`. Duże pliki (fragmenty, tabela cech, checkpointy, krzywe) w `data/rl/` worktree na D:. Kod: `src/trilevel_v1/rl/{features2,densemark,hpo_*}.py`, configi `configs/rl_window_hpo_v1.json` (środowisko, cechy, modele, PPO, metryka) i `configs/rl_window_hpo_v2.json` (zmniejszony budżet).

**Werdykt.** Kampania v2 WSTRZYMANA 2026-11-24 na polecenie użytkownika (przejście do modelu wykonania taker, reports/rl_exec_depth_btc_perp.md) po przesiewie s00–s09 i lutym s10; awans, finał, trening końcowy i holdout nie zostały uruchomione. Ostatnie zapisy: v2/runs/s10/apr_s37/ckpt_0049.pt, v2/runs/s11/feb_s37/ckpt_0049.pt (wznawialne, nieocenione).


## 1. Naprawa deduplikacji transakcji

Starsze rekordy `node_trades` mają pusty `tid` (i numer bloku). `unique(tid)` zostawiało z całego zakresu jedną taką transakcję. Wspólne `rl.data.order_trades` (używane przez `data.load_trades` i `execmodel.load_trades_any`) zachowuje każdy rekord bez `tid` w kolejności pliku, deduplikuje tylko prawdziwe `tid` i zachowuje porządek (blok, seq, tid) + stabilne sortowanie po czasie. Test: `tests/test_rl_trades_dedup.py` (rekordy bez `tid` z tym samym czasem, powtórzony niepusty `tid`).

| fragment | transakcje przed | po | minuty bez transakcji przed | po | z 10 080 |
|---|---:|---:|---:|---:|---:|
| btc_20250506_7d | 1 | 2,432,506 | 10,079 | 3 | 10,080 |
| btc_20250513_7d | 1 | 2,110,309 | 10,079 | 4 | 10,080 |
| btc_20250520_7d | 553,199 | 3,489,940 | 8,074 | 35 | 10,080 |

Pozostałe 68 fragmentów: identyczne tablice transakcji przed i po. Dni kalibracji i kontroli modelu wykonania (13): identyczne wiersze i kolejność — poprawka nie zmieniła danych kalibracji (wszystkie te dni pochodzą z `node_fills` / `node_fills_by_block`, które mają `tid`). Trzy fragmenty przebudowano (`reports/rl_trades_dedup/rebuild.json`). Wcześniejsze badania RL trenowały na tych trzech tygodniach z pustym przepływem transakcji.

## 2. Triale, naprawa MC v2 i wspólny zestaw cech

Ranking Studenta (`Y` = log stosunku kapitału Studenta w lipcowym replayu po kosztach, ta sama podstawa dla wszystkich triali) po odrzuceniu 16 triali z dokładnie zerowym zwrotem Oracle'a (t05, t29, t48, t49, t51, t53, t56, t57, t64, t179, t223, t240, t243, t258, t283, t286):

| miejsce | trial | wynik Studenta Y | zwrot Oracle'a X |
|---:|---|---:|---:|
| 1 | t221 | -0.07486 | +0.64761 |
| 2 | t68 | -0.08962 | +0.59175 |

Ustalone przed budową cech (2026-11-24T17:58:30 UTC, `reports/rl_window_hpo_v1/trials_top2.json`).

Tabela cech `rl-features-2.0`: 850,392 minut × **354 kolumn** (2025-03-22 10:48 → 2026-11-02 23:59): BASE25 `base-2.2-mc` raz (25), t221: 137, t68: 192. Konfiguracji wspólnych dla obu triali: 0 (każdy generator ma w t221 i t68 inne parametry, więc zachowano obie wersje). Naprawa `market_feature_repair_mc_v2` (widok `68bc6c84d21affdd`), flagi `synthetic` w tabeli i diagnostyce (362 minut), nigdy na wejściu polityki. Kontrole: prefiks developmentu BASE25 identyczny z zapisanym `base-2.2-mc`; każda kolumna generatora na pełnym zakresie ma prefiks identyczny z przebiegiem tylko na developmencie; ten sam potok odtwarza bitowo wszystkie 33 kolumny v1 obu Studentów. Manifest z kolejnością i pochodzeniem każdej kolumny: `reports/rl_window_hpo_v1/features_manifest.json`. Standaryzacja: osobny skaler na danych treningowych każdego bloku, w treningu końcowym na całym okresie przed holdoutem (`data/rl/runs/window_hpo_v1/scalers/`).

## 3. Obserwacja i ciągły replay

- Wejście polityki: okno `W` kolejnych minut gotowych cech (wiersze r−W+1…r tabeli, r = ostatni wiersz dostępny w chwili obserwacji, decyzja − 200 ms) + 24 pola własnego konta, pozycji i SL/TP. `episode_progress` usunięte. Okno budowane po indeksie na GPU z jednej kopii tabeli; rollout zapisuje tylko r. Okno sięga przed start epizodu i przed początek fragmentu.
- Testy (`tests/test_rl_window_hpo.py`): kolejne minuty od najstarszej do najnowszej; ta sama chwila w fragmencie tygodniowym i w fragmencie ciągłej oceny daje identyczne okno i konto; wejście i wszystkie maski identyczne w wariantach wykonania central / adverse / simple; pozycja otwarta przed północą (granica pliku dziennego i godzinowego `l2Book`) zamyka się przez SL/TP po niej na jednym rachunku.
- Ocena: jeden rachunek od 100 USDC na wspólny odcinek bloku, kapitał, pozycja, dźwignia i SL/TP przechodzą przez granice godzin, dni i plików; koniec odcinka = wycena mtm_v2. Zlecenie, którego dane nie pozwalają wykonać, nie jest wykonane i jest liczone (`data_limit_continue`), rachunek trwa. Trening: epizody 1 h (bieżąca konfiguracja, wspólna dla wszystkich triali).

Wspólne odcinki (z samego pokrycia mark/oracle, przed oceną polityk; reguła: doba z luką mark > 1 h lub bez mark na brzegu doby jest wyłączona):

- feb: 2026-02-01 → 2026-03-01 (28 dni); wyłączone: brak
- apr: 2026-04-01 → 2026-05-01 (30 dni); wyłączone: brak
- jul: 2026-07-01 → 2026-07-08, 2026-07-09 → 2026-08-01 (30 dni); wyłączone: ['2026-07-08']
- holdout: 2026-08-01 → 2026-08-08, 2026-08-10 → 2026-08-27, 2026-08-28 → 2026-08-30, 2026-08-31 → 2026-09-15, 2026-09-17 → 2026-09-18, 2026-09-19 → 2026-09-22, 2026-10-03 → 2026-10-04 (46 z 94 dni; pliki `asset_ctxs` od połowy września są w archiwum obcięte, więc mark brakuje przez większość doby)

Luki S3 `l2Book` (np. 16–17 lipca 2026) nie dzielą odcinków: model wykonania wycenia wtedy z ostatniej transakcji (migawka starsza niż 1 s), a reszta poza najlepszym poziomem jest anulowana jako brak danych o głębokości. Odcinek zaczynający się w luce dostaje jako stan początkowy arkusza ostatnią wcześniejszą migawkę.

## 4. SL/TP na gęstszym mark (Tardis `derivative_ticker`)

Pobrano 19 bezpłatnych dni (1. dzień miesiąca 2025-05 … 2026-11; dni holdoutu tylko do testu końcowego). Weryfikacja na 14 dniach developmentu: `timestamp` = `local_timestamp` (czas odbioru, wiadomość activeAssetCtx nie ma czasu giełdy), mediana odstępu wierszy 1.09 s, mark zmienia się średnio co 3.2 s (mediana), 100% poprawnych wartości, maks. luka 338 s. Minutowy mark archiwum równa się pierwszej wartości Tardis po hh:mm:00 w 88% minut (ostatniej przed: 73%), czyli migawka archiwum jest robiona chwilę po pełnej minucie.

Porównanie (25,200 epizodów: starty co 30 min, 6 h, long i short, 5 × 5 progów SL/TP, dźwignia 5, 100% siły nabywczej; te same pozycje, progi, arkusz, transakcje i model wykonania; różni się tylko seria mark — gęsta Tardis vs ta sama seria odczytana raz na minutę):

| wyjście | gęsty: wyjścia | minutowy ta sama noga | pominięte | druga noga | opóźnienie mediana / średnia [s] | cena wyjścia minutowy − gęsty [bp, na korzyść pozycji] | Δ PnL / epizod [USD] |
|---|---:|---:|---:|---:|---:|---:|---:|
| SL_long | 4743 | 4607 | 59 | 77 | 41 / 325 | -2.67 | -0.0184 |
| TP_long | 4668 | 4491 | 103 | 74 | 40 / 221 | +2.94 | +0.0014 |
| SL_short | 4668 | 4491 | 103 | 74 | 40 / 221 | -2.90 | +0.0129 |
| TP_short | 4743 | 4607 | 59 | 77 | 41 / 325 | +2.71 | +0.0270 |

Łącznie Δ PnL (minutowy − gęsty) +0.0042 USD na epizod; udział epizodów z wyjściem 74.7% vs 73.4%. Siatka jest symetryczna (long z SL=a, TP=b ↔ short z SL=b, TP=a), stąd lustrzane wiersze. Mark archiwum vs Tardis co minutę: ten sam rodzaj wyjścia w 99.4% epizodów. Pełna historia ma tylko minutowy mark, więc HPO liczono na nim; finalistów porównano też na dniach z gęstym mark, a w holdoucie wariant `dense_mixed` podstawia gęsty mark w dostępnych dniach.

## 5. Przepustowość i VRAM przed startem (W = 128, najcięższe ustawienia)

| rodzina | W | wariant | decyzje/s | VRAM maks. [GB] |
|---|---:|---|---:|---:|
| transformer | 128 | fp32  | 998 | 5.05 |
| transformer | 128 | tf32  | 997 | 5.05 |
| transformer | 128 | bf16  | 1,805 | 3.60 |
| transformer | 128 | bf16 last block: newest token only | 1,997 | – |
| gru | 128 | bf16  | 2,330 | 3.87 |
| tcn | 128 | bf16  | 880 | 3.87 |
| tcn | 128 | bf16 cudnn.benchmark | 978 | – |
| tcn | 128 | bf16 pruned to the output's positions (stride-2 grid) | 3,656 | – |
| mlp | 128 | bf16  | 7,676 | 3.29 |
| transformer | 16 | bf16  | 11,711 | 2.47 |
| gru | 16 | bf16  | 16,482 | 2.58 |
| mlp | 1 | fp32  | 58,589 | 1.20 |

fp32 vs bf16 on the same run (transformer W128): critic loss 1.200 vs 1.191, explained variance 0.068 vs 0.065 after 2 iterations: same learning signal; bf16 1.8x faster micro-batch 2048 at W 128 exceeded the 8 GB card (Windows spills to system memory, ~5x slower): heavy configurations start at 1024 and halve on out-of-memory continuous evaluation: 10 080 decisions (7 days) for a W128 transformer + FLAT in 32 s

## 6. Zmiana budżetu: zatrzymanie kampanii v1

Kampania v1 (32 × 12 M + dogrywka 8 × 24 M) zatrzymana na polecenie użytkownika: sterownik zabity przed kolejnym etapem (dogrywka nigdy nie wystartowała), przebieg s02/kwiecień zatrzymany zaraz po zapisie checkpointu 12 M, przebieg s03/luty (MLP W128) bez checkpointu przerwany (dwa procesy przepełniły kartę i do pierwszego zapisu zostało kilka godzin; v2 i tak nie mógł go użyć). Wyniki, logi i checkpointy v1 zachowane w `data/rl/runs/window_hpo_v1/screening/`. Żaden checkpoint v1 nie odpowiada budżetowi 3 M ani harmonogramowi danych v2, więc v2 zaczyna od zera.

Wyniki v1 przy 12 M decyzji (porównywalne tylko między sobą):

| konfiguracja | luty | kwiecień |
|---|---:|---:|
| s00 | +0.00130 (+3.72 USDC) | -0.00847 (-22.43 USDC) |
| s01 | -0.01369 (-31.83 USDC) | +0.00285 (+8.91 USDC) |
| s02 | -0.00155 (-4.24 USDC) | +0.00126 (+3.87 USDC) |

## 7. Przesiew v2 (16 konfiguracji, seed 37, 3.01 M decyzji na blok, luty + kwiecień)

Konfiguracje z zamrożonego planu v1 (4 na rodzinę, krótkie i długie okna, ustawienia PPO rozłożone po zakresach losowaniem z seedem 37, MLP W=1 = obecne MLP). Bez prób TPE. Harmonogram: jedna iteracja na fragment, przejście przez wszystkie fragmenty bloku w kolejności o niskiej rozbieżności, więc do pierwszego checkpointu model widzi cały okres treningowy bloku. Wynik = średnie dzienne tempo wzrostu kapitału netto ciągłego rachunku, FLAT = 0.

| konfiguracja | rodzina | W | szer. | warstwy / jądro / bloki | lr | γ | entropia | luty | kwiecień | wynik |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| s00 | mlp | 1 | 128 | 2 | 3.00e-04 | 0.999 | 0.01 | +0.00409 | -0.00191 | +0.00109 |
| s01 | mlp | 8 | 64 | 1 | 2.29e-04 | 0.999 | 0.001 | -0.00212 | +0.00090 | -0.00061 |
| s02 | mlp | 32 | 256 | 2 | 1.04e-04 | 0.999 | 0.01 | -0.13726 | +0.00372 | -0.06677 |
| s03 | mlp | 128 | 256 | 1 | 5.80e-05 | 0.999 | 0.001 | -0.08770 | -0.01102 | -0.04936 |
| s04 | gru | 8 | 128 | 2 | 3.53e-04 | 0.99 | 0.01 | -0.01651 | -0.00278 | -0.00964 |
| s05 | gru | 16 | 256 | 2 | 6.73e-05 | 0.99 | 0.01 | -0.10939 | -0.00744 | -0.05842 |
| s06 | gru | 64 | 256 | 2 | 9.58e-05 | 0.99 | 0.001 | -0.16447 | -0.00766 | -0.08606 |
| s07 | gru | 128 | 128 | 2 | 1.02e-04 | 0.99 | 0.001 | -0.08710 | +0.00298 | -0.04206 |
| s08 | tcn | 8 | 64 | 5 | 1.25e-04 | 0.995 | 0.001 | -0.16447 | -0.02448 | -0.09448 |
| s09 | tcn | 32 | 128 | 3 | 5.06e-05 | 0.999 | 0.01 | -0.06935 | -0.00426 | -0.03681 |
| s10 | tcn | 64 | 128 | 3 | 3.48e-04 | 0.99 | 0.001 | -0.00166 | +0.00013 | -0.00077 |
| s11 | tcn | 128 | 128 | 3 | 3.12e-04 | 0.995 | 0.01 | -0.00294 | – | – |
| s12 | transformer | 16 | 64 | 1 | 9.12e-05 | 0.99 | 0.01 | – | – | – |
| s13 | transformer | 32 | 128 | 2 | 2.92e-04 | 0.995 | 0.01 | – | – | – |
| s14 | transformer | 64 | 64 | 1 | 3.52e-04 | 0.99 | 0.01 | – | – | – |
| s15 | transformer | 128 | 128 | 1 | 8.51e-05 | 0.999 | 0.01 | – | – | – |

Architektura × okno (wynik przesiewu):

| rodzina \ W | 1 | 8 | 16 | 32 | 64 | 128 |
|---|---:|---:|---:|---:|---:|---:|
| mlp | +0.00109 | -0.00061 | – | -0.06677 | – | -0.04936 |
| gru | – | -0.00964 | -0.05842 | – | -0.08606 | -0.04206 |
| tcn | – | -0.09448 | – | -0.03681 | -0.00077 | – |
| transformer | – | – | – | – | – | – |

Faktyczne pokrycie danych do pierwszego checkpointu (z metryk iteracji):

| konfiguracja | blok | fragmenty | dni treningu | zakres |
|---|---|---:|---:|---|
| s00 | feb | 38 / 38 | 264 / 264 | 2025-05-06 → 2026-02-01 |
| s00 | apr | 47 / 47 | 323 / 323 | 2025-05-06 → 2026-04-01 |
| s01 | feb | 38 / 38 | 264 / 264 | 2025-05-06 → 2026-02-01 |
| s01 | apr | 47 / 47 | 323 / 323 | 2025-05-06 → 2026-04-01 |
| s02 | feb | 38 / 38 | 264 / 264 | 2025-05-06 → 2026-02-01 |
| s02 | apr | 47 / 47 | 323 / 323 | 2025-05-06 → 2026-04-01 |
| s03 | feb | 38 / 38 | 264 / 264 | 2025-05-06 → 2026-02-01 |
| s03 | apr | 47 / 47 | 323 / 323 | 2025-05-06 → 2026-04-01 |
| s04 | feb | 38 / 38 | 264 / 264 | 2025-05-06 → 2026-02-01 |
| s04 | apr | 47 / 47 | 323 / 323 | 2025-05-06 → 2026-04-01 |
| s05 | feb | 38 / 38 | 264 / 264 | 2025-05-06 → 2026-02-01 |
| s05 | apr | 47 / 47 | 323 / 323 | 2025-05-06 → 2026-04-01 |
| s06 | feb | 38 / 38 | 264 / 264 | 2025-05-06 → 2026-02-01 |
| s06 | apr | 47 / 47 | 323 / 323 | 2025-05-06 → 2026-04-01 |
| s07 | feb | 38 / 38 | 264 / 264 | 2025-05-06 → 2026-02-01 |
| s07 | apr | 47 / 47 | 323 / 323 | 2025-05-06 → 2026-04-01 |
| s08 | feb | 38 / 38 | 264 / 264 | 2025-05-06 → 2026-02-01 |
| s08 | apr | 47 / 47 | 323 / 323 | 2025-05-06 → 2026-04-01 |
| s09 | feb | 38 / 38 | 264 / 264 | 2025-05-06 → 2026-02-01 |
| s09 | apr | 47 / 47 | 323 / 323 | 2025-05-06 → 2026-04-01 |
| s10 | feb | 38 / 38 | 264 / 264 | 2025-05-06 → 2026-02-01 |
| s10 | apr | 47 / 47 | 323 / 323 | 2025-05-06 → 2026-04-01 |
| s11 | feb | 38 / 38 | 264 / 264 | 2025-05-06 → 2026-02-01 |

## 11. Odtworzenie, testy, ścieżki

```powershell
$env:PYTHONPATH='src'
.venv-rl\Scripts\python.exe -m trilevel_v1.rl.dedup_audit fragments; python -m trilevel_v1.rl.dedup_audit rebuild
.venv-rl\Scripts\python.exe -m trilevel_v1.rl.history download-l2 --holdout; python -m trilevel_v1.rl.history parse-l2
.venv-rl\Scripts\python.exe -m trilevel_v1.rl.features2 rank; python -m trilevel_v1.rl.features2 build
.venv-rl\Scripts\python.exe -m trilevel_v1.rl.densemark verify; python -m trilevel_v1.rl.densemark compare
.venv-rl\Scripts\python.exe -m trilevel_v1.rl.hpo fragments; python -m trilevel_v1.rl.hpo freeze --bench reports\rl_window_hpo_v1\bench.json
scripts\run_rl_window_hpo_v2.ps1          # freeze v2, przesiew, awans, finał, adverse, gęsty mark, trening końcowy, holdout, raport
```

- Manifest danych: `reports/rl_window_hpo_v1/features_manifest.json`, `plan.json` (v1: fragmenty z sha256, odcinki, wyłączone dni), `plan_v2.json`; audyt transakcji `reports/rl_trades_dedup/`.
- Checkpointy: `data/rl/runs/window_hpo_v1/v2/runs/<konfiguracja>/<blok>_s<seed>/ckpt_XXXX.pt` (pełny stan), polityki końcowe `data/rl/runs/window_hpo_v1/v2/final/<konfiguracja>/final_s<seed>/`, krzywe holdoutu `.../v2/holdout/curves_*.npz`; v1: `data/rl/runs/window_hpo_v1/screening/`.
- Testy: `tests/test_rl_window_hpo.py`, `tests/test_rl_trades_dedup.py` (nowe), `tests/test_rl_env.py`, `tests/test_rl_taker_tpsl.py`, `tests/test_rl_reward_scale.py`, `tests/test_repair_mc_v2.py`, Rust `cargo test` (wyniki w sekcji testów poniżej).

