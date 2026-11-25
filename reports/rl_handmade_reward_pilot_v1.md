# Pilot ręcznie zdefiniowanych nagród RL (rl_handmade_reward_pilot_v1, 2026-11-25)

Trzy nagrody PPO porównano z kontrolą ΔE na ośmiu parach z meta reward v2: luty, kwiecień, maj i czerwiec 2026 × seedy 37 i 38. Warianty to premia do prowizji, log-wzrost equity i kara za pogłębianie obsunięcia. Model s00, PPO, bf16, cechy, przestrzeń akcji, SL/TP i egzekucja `central` są takie jak w transferze v2. Checkpoint 98 iteracji to 6 021 120 decyzji. Ocena odpowiada warunkowi B: deterministyczny wybór akcji i ciągły rachunek od 100 USDC. Dane obejmują wyłącznie development, holdout od 2026-08-01 pozostał zamknięty.

- **Plan i prognozy:** `configs/rl_handmade_reward_pilot_v1.json` oraz `reports/rl_handmade_reward_pilot_v1/plan.json`, zapisane przed pierwszym treningiem.
- **Wyniki:** `data/rl/runs/handmade_reward_pilot_v1/` oraz `reports/rl_handmade_reward_pilot_v1/table.json`. Pełne tabele par są w `pairs.md`.

## Odpowiedzi na prognozy

Główne porównanie obejmuje maj i czerwiec, czyli 4 pary. Wynik to ‰ log-wzrostu dziennie, a FLAT = 0.

| Prognoza | Werdykt | Powód |
|---|---|---|
| **Premia do prowizji:** ≥ 25% spadku obrotu w medianie sparowanych zmian i lepszy wynik netto niż ΔE w ≥ 3 z 4 par maja i czerwca; najwyższa średnia poprawa netto | **odrzucona** | Mediana zmiany obrotu wynosi **+205%**: obrót wzrósł w 3 z 4 par, spadł tylko w czerwcu s37 (−75%). Wynik netto był lepszy w **0 z 4** par. Średnia różnica względem ΔE to **−2,30‰** dziennie, najgorsza z trzech wariantów. Najwyższą średnią poprawę, choć nadal ujemną, ma log-wzrost. |
| **Log-wzrost:** mniejsze maksymalne obsunięcie w ≥ 3 z 4 par; średnia poprawa netto słabsza niż dla premii do prowizji | **odrzucona** | Pierwszy warunek jest spełniony: mniejsze obsunięcie w **3 z 4** par (maj s37, maj s38, czerwiec s37). Drugi nie jest spełniony: średnia różnica względem ΔE wynosi **−0,66‰** wobec −2,30‰ dla premii, czyli jest wyższa, a nie słabsza. W czerwcu s38 obsunięcie wyniosło 52,2% wobec 3,1% u ΔE, przy średniej ekspozycji 3,13. |
| **Kara za obsunięcie:** mniejsze maksymalne obsunięcie w ≥ 3 z 4 par i niższa średnia bezwzględna ekspozycja w głównym porównaniu | **potwierdzona** | Mniejsze obsunięcie w **3 z 4** par (maj s37, maj s38, czerwiec s37). Średnia bezwzględna ekspozycja wynosi **0,223** wobec 0,370 u ΔE. Mniejsze ryzyko idzie w parze z niższym wynikiem: wariant wygrywa z ΔE tylko w 1 z 4 par, średnio −1,11‰. |

**Czy któryś wariant poprawia ΔE?** Kryterium to wygrana w ≥ 3 z 4 głównych par i wyższa średnia. **Żaden go nie spełnia.**

| | wygrane z ΔE (maj/cze) | śr. wynik ‰ | śr. −ΔE ‰ | śr. −FLAT maj ‰ | śr. −FLAT czerwiec ‰ | sygnał ekonomiczny |
|---|---:|---:|---:|---:|---:|---|
| ΔE (kontrola) | – | 1,838 | – | 0,301 | 3,376 | (tak) |
| premia do prowizji | 0 / 4 | −0,464 | −2,303 | −0,320 | −0,608 | nie |
| log-wzrost | 1 / 4 | 1,178 | −0,660 | 0,242 | 2,114 | tak |
| kara za obsunięcie | 1 / 4 | 0,728 | −1,111 | 0,483 | 0,973 | tak |

Log-wzrost i kara za obsunięcie mają dodatni średni wynik względem FLAT osobno w maju i w czerwcu. Spełniają więc dodatkowy warunek sygnału ekonomicznego. Kontrola ΔE też go spełnia i ma wyższe średnie, więc ten sygnał nie wynika ze zmiany nagrody.

**Prowizje a wynik przed prowizjami** (różnica względem ΔE w USD, średnia z 4 głównych par):

| | zaoszczędzone prowizje | zmiana PnL przed prowizjami | zmiana PnL netto |
|---|---:|---:|---:|
| premia do prowizji | −0,15 (płaci więcej) | −6,73 | −6,88 |
| log-wzrost | −0,48 | −1,62 | −2,11 |
| kara za obsunięcie | +0,66 | −4,23 | −3,57 |

W głównych parach żaden wariant nie zarobił na niższych prowizjach. Straty wobec ΔE powstają przed prowizjami, czyli w kierunku i wielkości pozycji. W lutym i kwietniu jest odwrotnie: wszystkie trzy warianty wygrywają z ΔE w 3–4 z 4 par. Wynika to głównie z tego, że ΔE w lutym s37 obraca 70 tys. USD i płaci 31,7 USD prowizji. Premia zaoszczędziła tam 31,3 USD, a log-wzrost zyskał dodatkowo 48,5 USD przed prowizjami. Przy tak małej próbie miesiące diagnostyczne i główne dają przeciwny obraz.

## Wyniki par

Wyczerpań rachunku nie było w żadnej parze, a aktywność rachunku wynosiła 100% wszędzie. Zmianę obrotu podano względną. Obrót ΔE nigdzie nie był zerowy, więc różnica bezwzględna nie była potrzebna, jest jednak w `table.json`. PnL przed prowizjami = PnL netto + prowizje. Funding jest wliczony w PnL przed prowizjami tak jak w equity i podany osobno. Maksymalne obsunięcie to maksimum po odcinkach bloku z `1 − E / max(100, E)`. Ekspozycja to |pozycja × mark| / equity, średnio po aktywnych minutach.

**Główne pary (maj, czerwiec)**

| para | polityka | ‰/dzień | −ΔE ‰ | PnL netto | PnL przed prow. | prowizje | funding | obrót USD | zmiana obrotu | śr. abs. ekspozycja | maks. obsunięcie |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| maj s37 | ΔE | 0,898 | | 2,73 | 2,79 | 0,06 | 0,120 | 126 | | 0,473 | 3,3% |
| | premia prowizji | 0,546 | −0,352 | 1,65 | 1,76 | 0,11 | 0,058 | 249 | +97% | 0,273 | 2,3% |
| | log-wzrost | 0,166 | −0,732 | 0,50 | 0,80 | 0,30 | 0,055 | 663 | +426% | 0,256 | 2,1% |
| | kara obsunięcia | 0,458 | −0,440 | 1,38 | 1,47 | 0,09 | 0,056 | 203 | +61% | 0,230 | 2,0% |
| maj s38 | ΔE | −0,296 | | −0,89 | −0,75 | 0,14 | −0,059 | 303 | | 0,252 | 3,3% |
| | premia prowizji | −1,186 | −0,890 | −3,50 | −2,93 | 0,56 | −0,014 | 1 248 | +312% | 0,273 | 4,2% |
| | log-wzrost | 0,318 | +0,614 | 0,96 | 1,00 | 0,05 | 0,060 | 101 | −67% | 0,245 | 2,1% |
| | kara obsunięcia | 0,508 | +0,804 | 1,54 | 1,55 | 0,01 | 0,057 | 25 | −92% | 0,238 | 1,6% |
| czerwiec s37 | ΔE | 3,474 | | 10,98 | 14,34 | 3,36 | 0,202 | 7 467 | | 0,412 | 6,0% |
| | premia prowizji | 2,942 | −0,532 | 9,23 | 10,07 | 0,84 | 0,195 | 1 865 | −75% | 0,410 | 4,1% |
| | log-wzrost | 3,455 | −0,019 | 10,92 | 11,70 | 0,77 | 0,083 | 1 722 | −77% | 0,376 | 5,7% |
| | kara obsunięcia | 1,620 | −1,854 | 4,98 | 4,99 | 0,01 | 0,103 | 25 | −99,7% | 0,206 | 2,6% |
| czerwiec s38 | ΔE | 3,278 | | 10,33 | 10,54 | 0,21 | 0,145 | 458 | | 0,343 | 3,1% |
| | premia prowizji | −4,159 | −7,437 | −11,73 | −8,89 | 2,84 | −0,084 | 6 319 | +1 281% | 0,217 | 12,0% |
| | log-wzrost | 0,774 | −2,504 | 2,35 | 6,92 | 4,57 | −0,441 | 10 166 | +2 121% | 3,128 | 52,2% |
| | kara obsunięcia | 0,325 | −2,953 | 0,98 | 1,97 | 0,99 | 0,061 | 2 196 | +380% | 0,218 | 3,7% |

W ‰ dziennie różnica względem FLAT jest równa samemu wynikowi, bo FLAT = 0 (PnL 0, prowizje 0, obsunięcie 0%). FLAT pokrywa się z bazą FLAT v2 we wszystkich 8 parach.

**Pary diagnostyczne (luty, kwiecień)**

| para | ΔE ‰ | premia ‰ | log ‰ | kara DD ‰ | obrót ΔE | premia / log / kara: zmiana obrotu | maks. obsunięcie ΔE / premia / log / kara |
|---|---:|---:|---:|---:|---:|---|---|
| luty s37 | −19,420 | −3,267 | 10,133 | −9,611 | 70 478 | −99% / −83% / −71% | 57,7 / 11,2 / 15,2 / 25,9% |
| luty s38 | −2,893 | −5,907 | 1,307 | 0,633 | 2 521 | +676% / +1 556% / −53% | 10,4 / 18,2 / 27,9 / 3,8% |
| kwiecień s37 | −1,412 | −0,802 | −1,031 | −0,757 | 299 | −93% / −92% / +234% | 9,4 / 3,9 / 5,0 / 4,5% |
| kwiecień s38 | −0,836 | 0,762 | 0,941 | −1,242 | 277 | −78% / −91% / +702% | 5,1 / 1,3 / 1,5 / 5,3% |

Pełne kolumny (PnL netto i przed prowizjami, prowizje, funding, ekspozycja, wyczerpania, aktywność) dla wszystkich ośmiu par są w `reports/rl_handmade_reward_pilot_v1/pairs.md`.

**Interpretacja ostrożna:**
- Są to 2 seedy na miesiąc, a różnice w maju są ułamkami promila dziennie.
- Względne zmiany obrotu zależą od bardzo małych mianowników. Obrót ΔE w maju wynosi 126 i 303 USD, w kwietniu 299 i 277 USD.
- Zmiany kierunku między seedami są częste. Przykładowo premia do prowizji tnie obrót o 75% w czerwcu s37, ale zwiększa go 13-krotnie w czerwcu s38.
- Dodatkowa kara w nagrodzie treningowej nie przekłada się na stabilnie mniejszy obrót polityki w ocenie.
- Kara za obsunięcie ogranicza ryzyko głównie przez bierność. W czerwcu s37 i maju s38 obrót wynosi 25 USD, czyli w praktyce jedna pozycja na cały miesiąc.

## Treningi

- **Kandydaci:** 24 treningi, po 98 iteracji i 6 021 120 decyzji, każdy 152–159 s na dwóch równoległych workerach.
- **Zgodność z planem:** listy fragmentów zgadzają się z planem i z transferem v2 (luty 38, kwiecień 47, maj 52, czerwiec 58 fragmentów). Skalery są te same co w kontroli.
- **Kontrole ΔE użyte ponownie (8):**
  - luty i kwiecień z `rl_s00_budget_v1`, maj i czerwiec z transferu v2;
  - parametry, seed, blok, iteracja, cechy, fragmenty, precyzja i konfiguracja środowiska są zgodne (`plan.json → controls`);
  - zapisane oceny odtwarzają się w tej ocenie co do bitu w 8 z 8 par: wynik, PnL, prowizje i obrót każdego odcinka.
  - Zastrzeżenie z pilota 1: luty s37 do iteracji 49 to checkpoint przesiewu v2, a od 49 do 98 trening wznowiono z pełnego stanu.
- **Determinizm treningu:** powtórny trening ΔE nowym runnerem (maj s37, sprawdzenie techniczne, nie zastępuje kontroli) daje **identyczne wagi aktora**, różnica 0, oraz identyczną ocenę. Trening jest deterministyczny, więc różnice między wariantem a ΔE w parze wynikają wyłącznie z nagrody.
- **Parowanie** (`smoke_pairing.json`): dla maja s37 wszystkie cztery nagrody startują z identycznych wag. Pierwszy rollout daje identyczną ścieżkę equity, bo nagroda nie działa przed pierwszą aktualizacją. Harmonogram wizyt, seedy środowiska i starty epizodów zależą tylko od seedu.

## Implementacja i sprawdzenia

**Funkcje nagród** są w `src/trilevel_v1/rl/reward.py` i mają mnożnik `scale` = 1, jak kontrola:
- **`fee_bonus_v1`:** ΔE − 0,5 × max(fees, 0). `fees` to opłaty kroku: taker, SL/TP i likwidacja. Silnik rozlicza opłaty bez zmian.
- **`log_growth_v1`:** 100 × [ln max(E₁, 1) − ln max(E₀, 1)]. Reguła wyczerpania pozostaje bez zmian: `min_equity_terminate_usd` = 1 USDC.
- **`drawdown_penalty_v1`:** istniejąca funkcja z penalty = 0,25, odpowiada formule.
  - Szczyt jest kasowany per slot po zakończeniu epizodu i na początku każdej wizyty fragmentu.
  - Brakujący szczyt dostaje equity przed krokiem, czyli 100 USDC po resecie.

**Runner:** `src/trilevel_v1/rl/handmade_reward.py` (`HandmadeTrainer` = rollout `RewardTrainer` z nagrodą z funkcji konfiguracji).
- Launcher: `scripts/run_rl_handmade_reward.ps1 [-From freeze|smoke|train|eval|table] [-Only …]`.
- Komenda `pair-check` odtwarza sprawdzenie parowania.

**Testy** (`tests/test_rl_handmade_reward.py`, 6 testów):
- naliczanie dodatkowej prowizji, z wyłączeniem rabatu;
- logarytm przy wyczerpaniu rachunku, z podłogą 1 USDC;
- przyrost obsunięcia i reset per slot;
- zgodność runnera z niezależnym przeliczeniem.

**Smoke przez właściwy runner** (`smoke.json`): 1 iteracja treningu z zapisem checkpointu, a potem 2 rollouty na jednym silniku, dla każdej nagrody.
- Spec nagrody i sha funkcji trafiają do `run.json`.
- Nagroda przeliczona niezależnie ze składników kroku zgadza się z nagrodą runnera z dokładnością ≤ 1e-6, czyli do zaokrąglenia float32.
- Dla premii suma nagród − suma ΔE = −0,5 × suma prowizji dokładnie.
- Dla kary szczyt przekazany do pierwszego kroku po końcu epizodu jest pusty dla wszystkich kończących slotów.

**Decyzje techniczne wykonawcy**, zapisane przed treningiem w `research_parameters`, nie są decyzjami użytkownika:
- „pary” w prognozach oznaczają 4 główne pary;
- mediana zmiany obrotu liczona jest z 4 głównych par, mediana z 8 par jest podana obok: premia +11%, log −72%, kara +4%;
- remisy nie spełniają warunku;
- ekspozycja to średnia po aktywnych minutach;
- obsunięcie bloku to maksimum po odcinkach.
