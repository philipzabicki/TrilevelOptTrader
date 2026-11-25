# Meta-uczona funkcja nagrody dla PPO s00 — pilot (rl_meta_reward_v1)

Gałąź `rl/hyperliquid-env`, worktree `TrilevelOptTrader-rl`. Config `configs/rl_meta_reward_v1.json`. Plan `data/rl/runs/meta_reward_v1/plan.json` zamrożono przed treningiem (podział, budżet, parametry techniczne, reguła rozstrzygnięcia). Kopie małych plików są w `reports/rl_meta_reward_v1/`. Holdout od 2026-08-01 nie był czytany. Porównanie s00 (`rl_s00_budget_v1`) i runy v2 były tylko czytane; wszystko nowe jest w osobnym katalogu `data/rl/runs/meta_reward_v1`.

**Rozstrzygnięcie: nie.** Agenci uczeni z zamrożoną siecią nagrody nie przebijają powtarzalnie obu prostych nagród. Po 6 M decyzji wygrywają z obiema w 2 z 4 par blok × seed (obie lutowe), po 3 M w 1 z 4. Zamrożony próg wymagał 4 z 4. Zysk w lutym ma prostą przyczynę: sieć nauczyła się nagradzać trzymanie shortu. BTC spadał w styczniu, czyli w okresie meta-uczenia (−10 %), i spadał w lutym (−15 %). W kwietniu wzrósł (+11,8 %) i wszystkie cztery agenty z siecią tracą identyczne −12,01 USDC.

## 1. Co zbudowano

**Sieć nagrody** (`src/trilevel_v1/rl/meta_reward.py`, `RewardNet`): MLP 473 → 32 → 32 → 1, tanh, 16 257 wag, wszystkie trenowalne. Wyjście jest całą nagrodą PPO; nie ma zdefiniowanych z góry kar za obrót, drawdown ani ekspozycję. Wejście:
- **rynek:** wiersz 354 cech features2 dostępny przy decyzji (ten sam co u polityki), skalowany własnym, zamrożonym skalerem sieci (2025-05-06 … 2026-01-01);
- **konto:** 24 pola konta / pozycji / SL-TP przed krokiem i po nim, plus equity przed / po (względem 100 i log z progiem 1 USDC);
- **akcja:** one-hot czterech głowic s00 (31);
- **wykonanie:** prowizje, funding, obrót, zrealizowany PnL, bad debt, zmiana pozycji i pozycje przed / po (nominał / equity), udział wypełnienia, fille / odrzuty, likwidacja, zmiana / odrzut dźwigni, limit danych, wyjścia SL / TP i ich prowizje, prowizje likwidacji, kody statusu i powodu (one-hot), zakończenie.

Standaryzacja wejścia to średnia / odchylenie z przejść inicjalizacji. Zapisano je jako bufory: to statystyki, nie wagi, i po inicjalizacji się nie zmieniają.

**Krok meta** (jeden na iterację PPO i przebieg):
1. Rollout bieżącej polityki s00: 1024 × 60 = 61 440 przejść, jak w s00.
2. Nagrody `r_φ` dla wszystkich przejść. GAE z odłączonymi wartościami krytyka liczy własna różniczkowalna funkcja `gae`. W `hpo_train` GAE (TorchRL) działa pod `no_grad`, a rollout odłącza tensory, więc na ścieżce próbnej je zastąpiono. Przewagi są standaryzowane na całej partii (`average_gae`). Test: wynik jest równy TorchRL GAE (z normalizacją i bez), a gradient do nagród jest skończony i niezerowy.
3. **Próbny krok aktora** `θ' = θ − α ∇θ L`. L to strata aktora s00 przy polityce rolloutu: `−mean(A·ratio) − c_ent·mean(H)`, te same głowice, maski i log-prawdopodobieństwa. Graf jest zachowany (`create_graph`). `θ'` to osobny słownik; właściwy aktor i jego Adam się nie zmieniają.
4. **Świeże stochastyczne trajektorie** `θ'` w styczniu 2026: 1024 ciągłe rachunki po 4 h od 100 USDC, starty losowane jednostajnie z minut, dla których cały rachunek mieści się w segmencie. Wynik rachunku to `ln(max(E_end, 1)/100)`. Wyczerpanie daje `ln(1/100)`, jak w ocenie s00, a limity danych nie przerywają rachunku (jak w ocenie).
5. Gradient policy-gradient średniego wyniku po `θ'`: reward-to-go minutowych zmian log-equity z progiem, które sumują się do wyniku rachunku, baseline = średnia po żywych rachunkach w danej minucie.
6. `(dθ'/dφ)ᵀ g` przez autograd przez krok próbny. Symulator Rust jest poza grafem.
7. Właściwa iteracja PPO aktora i krytyka (`hpo_train._update`, bez zmian) na tej samej partii wewnętrznej. Nagrody liczy już zaktualizowana sieć (no_grad), nic nie jest do nich dodawane.

Dwa przebiegi PPO są inicjalizowane osobno (seedy 101 i 102, różne od seedów transferu 37 / 38). Na rundę liczy się meta-gradient każdego z nich, a ich średnia daje jedną aktualizację wspólnej sieci (Adam, lr 1e-3). Każdy przebieg uczestniczy więc w 49 aktualizacjach.

**α** wyznaczono regułą zapisaną w planie, na partii rundy 0, przed pierwszą aktualizacją meta. α to iloraz przesunięcia aktora po jednej prawdziwej iteracji PPO s00 i normy gradientu próbnego na pełnej partii; po pomiarze stan przywrócono. Wynik: α = 7,93 (8,25 i 7,60; `meta/calibration.json`). Krok próbny jest zwykłym krokiem gradientowym. Pierwszy krok Adama to krok znaku, którego pochodna po gradiencie znika.

## 2. Sprawdzenie mechanizmu (środowisko z dwiema akcjami)

`tests/test_rl_meta_reward.py` (5 testów, wszystkie przechodzą) korzysta z tych samych funkcji co pilot (`meta_gradient`, `trial_step`, `outer_gradient`, `dist_of`). Akcja 1 daje +0,01 log-equity, akcja 0 daje −0,01. Sieć nagrody celowo zainicjalizowano tak, by nagradzała gorszą akcję. Wynik (`reports/rl_meta_reward_v1/toy.json`):

| | p(lepsza akcja) |
|---|---:|
| polityka przed krokiem | 0,562 |
| po kroku próbnym z siecią początkową | 0,333 |
| po kroku próbnym z siecią po 30 aktualizacjach meta | **0,780** |

Pierwszy meta-gradient jest skończony i niezerowy (norma 2,4e-4). Pojedynczy mały krok wzdłuż niego podnosi p(lepsza) po kroku próbnym.

Brak lossu odtwarzania ΔE sprawdzają dwa testy:
- zamiana zapisanego ΔE partii na szum ×1000 daje bitowo ten sam meta-gradient;
- statyczny test `Meta.run`: gradient sieci pochodzi wyłącznie z `meta_gradient`, nie ma w nim MSE ani ΔE.

W każdym wierszu `rounds.jsonl` jest `reconstruction_loss_terms: 0`.

## 3. Podział, inicjalizacja, budżet

- **Wewnętrzne PPO:** 34 fragmenty tygodniowe 2025-05-06 … 2026-01-01 według reguł v2. Dni z lukami marka wypadają (w tym okresie nie ma takich dni). Fragment bez dnia S3 (`btc_20251118_7d`) wypada. Ostatni fragment przycięto do 2026-01-01 (`btc_20251230_2d`, nowy). Skaler aktora i sieci liczono na tych samych wierszach (sha `a33add7071a4042d`).
- **Zewnętrzne:** styczeń 2026 jako jeden ciągły segment `eval_meta_0` (31 dni). Reguły pokrycia oceny nie wykluczyły żadnego dnia.
- **Inicjalizacja z ΔE: użyta**, jako osobny etap (`init/init.json`). Dane: 491 520 przejść z okresu wewnętrznego, zebrane przez losowo zainicjalizowane polityki s00 (seedy 201 i 202). MSE do `equity_after − equity_before`, 10 epok. Walidacja: R² 0,985, korelacja 0,992. Od pierwszej aktualizacji meta lossu ΔE nie ma.
- **Budżet:** 49 rund × 2 przebiegi = 98 iteracji PPO, czyli 6,0 M decyzji wewnętrznych, oraz 98 partii zewnętrznych po 1024 rachunki × 4 h, czyli 24,1 M decyzji. Czas: 342 s rund, ~7 s na rundę. GPU do 3,6 GB.

**Przebieg meta-uczenia** (średnie z dwóch przebiegów; `reports/rl_meta_reward_v1/meta_summary.json`):

| rundy | wynik zewn. / rachunek 4 h | prowizje / rachunek USD | śr. nagroda | odch. nagrody | korelacja z ΔE | norma meta-grad. | EV krytyka |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | −0,4567 | 35,62 | −0,26 | 0,74 | 0,993 | 6,05 | 0,00 |
| 1–9 | −0,1639 | 13,41 | +0,65 | 1,57 | 0,47 | 2,00 | 0,05 |
| 10–19 | −0,0075 | 0,72 | +3,74 | 2,10 | 0,31 | 0,52 | −0,14 |
| 20–29 | −0,0059 | 0,74 | +5,87 | 1,73 | 0,25 | 0,57 | −0,05 |
| 30–39 | −0,0065 | 0,72 | +6,32 | 1,78 | 0,19 | 0,60 | −0,02 |
| 40–48 | −0,0028 | 0,52 | +6,58 | 1,72 | 0,17 | 0,42 | −0,01 |

Wynik zewnętrzny poprawia się głównie przez spadek prowizji: polityka przestaje handlować. W meta-fazie nie było przebiegu kontrolnego z ΔE na tych samych rachunkach, więc tej poprawy nie można przypisać sieci. Odpowiada na to dopiero transfer niżej. Żaden rachunek zewnętrzny się nie wyczerpał. Wyjście sieci szybko odchodzi od ΔE: korelacja spada z 0,99 do 0,17, a średnia rośnie do +6,6 na minutę. Krytyk tej nagrody praktycznie nie przewiduje (EV ≈ 0).

## 4. Transfer: nowi agenci z zamrożoną siecią

Sieć zamrożono przed pierwszym przebiegiem transferu: `reward_net_frozen.pt`, sha256 `8bd2266adaf4c3e1…`, 2026-11-25 02:11 UTC. Transfer to s00 od zera, konfiguracja v2 (lowdisc, 1 iteracja na odwiedziny, fragmenty sprzed bloku, skaler bloku), te same wagi startowe i kolejność fragmentów dla każdej nagrody. Checkpointy po 49 i 98 iteracjach (3,0 / 6,0 M). Ocena to ten sam ciągły replay po kosztach (central hyb + replay_depth, 100 USDC, mtm_v2), FLAT = 0.

Wyniki ΔE wzięto z `rl_s00_budget_v1` po sprawdzeniu zgodności (`reuse_delta_usd.json`): parametry, cechy, segmenty, precyzja, budżety, decyzje na iterację, sha configu bazowego, seedy i bloki są zgodne. Skalery nowych przebiegów są identyczne z przebiegami ΔE (luty `0caa5473…`, kwiecień `bcd3336a…`). Zastrzeżenie: punkt 49 seedu 37 to checkpoint przesiewu v2, a 98 wznowiono z jego pełnego stanu. Seed 38 trenowano od zera.

Wynik w komórce: dzienny log-wzrost / PnL netto USDC / obrót USD. FLAT = 0 / 0,00 / 0.

| decyzje | blok | seed | ΔE USDC | minutowy log-zwrot | zamrożona sieć | sieć > obie? |
|---|---|---:|---|---|---|:---:|
| 3 M | luty | 37 | +0,00409 / +12,12 / 4 846 | +0,00179 / +5,14 / 5 019 | +0,00268 / +7,78 / 149 | nie |
| 3 M | kwiecień | 37 | −0,00191 / −5,56 / 129 | −0,00916 / −24,03 / 7 670 | −0,00426 / −12,01 / 101 | nie |
| 3 M | luty | 38 | −0,04481 / −71,49 / 53 842 | +0,00379 / +11,19 / 3 014 | +0,01142 / +37,69 / 354 | tak |
| 3 M | kwiecień | 38 | −0,00015 / −0,44 / 1 994 | −0,00426 / −12,00 / 21 511 | −0,00426 / −12,01 / 101 | nie |
| 6 M | luty | 37 | −0,01942 / −41,94 / 70 478 | −0,00022 / −0,60 / 5 374 | +0,01162 / +38,47 / 301 | tak |
| 6 M | kwiecień | 37 | −0,00141 / −4,15 / 299 | +0,00004 / +0,12 / 1 620 | −0,00426 / −12,01 / 101 | nie |
| 6 M | luty | 38 | −0,00289 / −7,78 / 2 521 | −0,00151 / −4,14 / 13 648 | +0,00508 / +15,28 / 100 | tak |
| 6 M | kwiecień | 38 | −0,00084 / −2,48 / 277 | −0,00213 / −6,18 / 3 617 | −0,00426 / −12,01 / 101 | nie |

Średni dzienny log-wzrost po 4 parach:

| decyzje | ΔE | log-zwrot | sieć | sieć > obie | powyżej FLAT (ΔE / log / sieć) |
|---|---:|---:|---:|---:|---|
| 3 M | −0,01070 | −0,00196 | +0,00139 | 1 / 4 | 1 / 2 / 2 |
| 6 M | −0,00614 | −0,00095 | +0,00204 | 2 / 4 | 0 / 1 / 2 |

**Co robią agenci z siecią.** Każdy otwiera jedną pozycję i trzyma ją prawie cały blok:
- w kwietniu 43 200 / 43 200 minut w pozycji;
- w lutym ok. 40 320 minut, czyli cały segment;
- obrót 100–350 USD przy kapitale 100.

Pozycja to short. BTC spadł w lutym o 15 % (agenci +15 … +38 USDC) i wzrósł w kwietniu o 11,8 %. W kwietniu wszystkie cztery agenty z siecią, przy obu seedach i obu budżetach, kończą identycznie: −12,01 USDC, czyli trwały short ok. 1×. Średnia przewaga sieci nad prostymi nagrodami jest w całości lutowa. W kwietniu sieć jest gorsza od obu prostych nagród w 2 z 4 par, gorsza od ΔE w 4 z 4, a od log-zwrotu lepsza tylko raz (3 M s37); raz z nim remisuje (−12,01 wobec −12,00).

Źródło tego zachowania: w styczniu 2026, jedynym okresie, z którego sieć uczyła się wyniku, BTC spadł o 10 %. Spadek trwał też w IV kwartale 2025 (−23 %). Meta-gradient z 4-godzinnych rachunków stycznia nagradzał więc stały short, a sieć przeniosła ten kierunek na nowych agentów. To kierunkowy zakład, a nie lepsze decyzje handlowe. Nie jest powtarzalny, bo zależy od znaku trendu w bloku.

Prawdą jest natomiast, że przy obu prostych nagrodach polityki dużo handlują i tracą na prowizjach: ΔE luty s37 6 M ma obrót 70 tys. USD, log-zwrot kwiecień s38 3 M ma 21,5 tys. Sieć eliminuje ten handel. Robi to jednak przez trzymanie jednej pozycji, a nie przez selektywne wejścia.

## 5. Ograniczenia pilota

- Meta-uczenie widziało jeden miesiąc z wyraźnym trendem spadkowym. Wynik zewnętrzny 4-godzinnych rachunków nie odróżnia umiejętności od kierunku rynku.
- W meta-fazie nie było przebiegu kontrolnego (ΔE na tych samych rachunkach zewnętrznych), więc krzywą z §3 trzeba czytać łącznie z transferem.
- Wyjście sieci po meta-uczeniu ma dodatnią średnią (+6,6 na minutę) i słabo przewidywalną strukturę (EV krytyka ≈ 0).
- Luty i kwiecień były już używane do wyboru s00 w v2.
- Parametry techniczne zapisano w planie przed wynikami: α, lr meta, 1024 rachunki, seedy 101 / 102, uśrednianie meta-gradientów dwóch przebiegów, inicjalizacja z ΔE. To nie są Twoje decyzje i nie były strojone. Nie sprawdzano wariantów bez inicjalizacji ani innych długości rachunku.

## 6. Artefakty

Wszystkie ścieżki względem `D:\Cloud\filips19\github\TrilevelOptTrader-rl`:
- kod: `src/trilevel_v1/rl/meta_reward.py` (sieć, wejścia, GAE, krok próbny, próbnik zewnętrzny, `RewardTrainer` z nagrodami `delta_usd` / `log_return` / `net` / `meta`) i `src/trilevel_v1/rl/meta_reward_run.py` (etapy);
- launcher: `scripts/run_rl_meta_reward.ps1 [-From freeze|init|meta|freeze-net|reuse-check|transfer|table]`;
- testy: `tests/test_rl_meta_reward.py`;
- config: `configs/rl_meta_reward_v1.json`;
- checkpoint zamrożonej sieci (kopia w repo): `reports/rl_meta_reward_v1/reward_net_frozen.pt` (sha jak wyżej);
- dane: `data/rl/runs/meta_reward_v1/` (`plan.json`, `init/`, `meta/` ze stanem, `calibration.json`, `rounds.jsonl` i `phi/phi_000…049.pt`, `reward_net_frozen.pt` + `.json`, `transfer/{log_return,net}/{feb,apr}_s{37,38}/` z checkpointami 49 / 98, krzywymi equity i `run.json`, `table.json`, `meta_summary.json`, `logs/`);
- nowe fragmenty rynku: `data/rl/fragments/btc_20251230_2d`, `data/rl/fragments/eval_meta_0`.

Zgodność `RewardTrainer` z nagrodą ΔE: dwie iteracje na lutym, seed 37, dają wagi aktora bitowo równe `hpo_train.Trainer`.

Czas: inicjalizacja 16 s, meta-uczenie 6 min, transfer 36 min (2 workery; trening ~155 s, ocena ~128 s na checkpoint).

Testy: `test_rl_meta_reward` (5), `test_rl_env`, `test_rl_taker_tpsl` i `test_rl_taker_target` przechodzą (32 łącznie). `test_perf_policy::test_row_iteration_not_growing` nie przechodzi tak samo jak na commicie bazowym (`execdepth_report.py`, `features2.py`; tu niezmieniane).
