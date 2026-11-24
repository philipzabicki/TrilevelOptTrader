# RL BTC-PERP: market taker z Market SL i Market TP (2026-11-24)

Polecenie użytkownika z 2026-11-24. Punkt wyjścia:
- pilot `9902c7c`: 100 USDC, t221, decyzja co minutę, wejście polityki = t221 + własne konto;
- model wykonania z `532bfdd`: hyb, kalibracja centralna, `replay_depth`.

Gdzie co jest:
- konfiguracja `configs/rl_env_taker_tpsl_v1.json`, kod `src/trilevel_v1/rl/taker.py`, silnik
  `rust/hlsim/src/engine.rs` (`action_set: "taker_tpsl"`);
- małe tabele w `reports/rl_taker_tpsl_v1/`;
- duże pliki (fragmenty, przejścia, checkpoint) w `data/rl/` worktree.

Odtworzenie całości:

```powershell
scripts\run_rl_env.ps1 -Build -TakerTpsl
```

Kroki pojedynczo:

```powershell
python -m trilevel_v1.rl.taker fragments --workers 4
python -m trilevel_v1.rl.taker measure --out data/rl/runs/taker_tpsl_v1/measure
python -m trilevel_v1.rl.taker train   --out data/rl/runs/taker_tpsl_v1/train
python -m trilevel_v1.rl.taker eval    --policy data/rl/runs/taker_tpsl_v1/train/policy.pt --out data/rl/runs/taker_tpsl_v1/eval
python -m trilevel_v1.rl.taker report  --out data/rl/runs/taker_tpsl_v1/eval --measure data/rl/runs/taker_tpsl_v1/measure
```

## 1. Konfiguracja i akcje

- **Ustalone przez użytkownika:**
  - start 100 USDC, konto isolated;
  - jedna decyzja co minutę, po udostępnieniu cech ostatniej zamkniętej świecy;
  - wejście polityki: t221 i obserwowalny stan konta, pozycji i progów SL / TP;
  - wszystkie transakcje taker;
  - dźwignia i ilość jako niezależne elementy akcji;
  - Market SL / TP ustawiane przez agenta;
  - trening na kalibracji centralnej, sprawdzenie zamrożonej polityki na wariancie niekorzystnym.
- **Akcja: cztery niezależne elementy.**

  | element | wybory |
  | --- | --- |
  | zlecenie | nic; zamknij pozycję (reduce-only); kup lub sprzedaj ułamek 0,1 / 0,25 / 0,5 / 1,0 wolnej siły nabywczej (przy pozycji przeciwnej ilość obejmuje też jej zamknięcie) |
  | dźwignia | 1, 2, 3, 5, 10, 20, 40× (Hyperliquid `updateLeverage`, isolated); sama zmiana nie składa zlecenia |
  | stop loss | zostaw; anuluj; ustaw lub zmień próg 15 / 30 / 60 / 120 / 250 bp od mark, przeciw pozycji |
  | take profit | zostaw; anuluj; ustaw lub zmień próg 15 / 30 / 60 / 120 / 250 bp od mark, zgodnie z pozycją |

  - Kolejność w chwili dotarcia: dźwignia → zlecenie → SL → TP. Pozycję można więc otworzyć i zabezpieczyć jedną
    decyzją.
  - Każde zlecenie jest agresywnym IOC. Ochronę ceny ustala warstwa wykonania: limit = mark × (1 ± 1%),
    zaokrąglony w stronę mark.
  - Usunięto GTC, ALO, „anuluj wszystkie” i wybór kroku ceny. Polityka nie może już zastąpić braku działania
    zleceniem z góry niewykonalnym, jak w pilocie.
- **Czas:**
  - decyzja o hh:mm:00;
  - obserwacja 200 ms wcześniej (wiersz t221 ostatniej zamkniętej minuty);
  - zlecenie dociera 300 ms po decyzji.
- **Epizod:**
  - długość 1 h (60 decyzji), rozgrzewka fragmentu 300 s;
  - start w minucie losowanej z seedu w obrębie fragmentu;
  - reset: 100 USDC, brak pozycji, dźwignia 1×, brak progów;
  - koniec po godzinie, przy kapitale < 1 USD albo na ograniczeniu danych modelu wykonania;
  - otwarta pozycja na końcu jest wyceniana po mark, bez wymuszonego zamknięcia (mtm_v2).
- **Parametry badania (techniczne, nieuzgodnione), oznaczone w configu `research_parameters`:**
  - opóźnienia 200 / 300 ms: odniesienie z porównania S3 / Tardis, nie pomiar live;
  - długość epizodu;
  - siatki rozmiaru, dźwigni, SL i TP;
  - ochrona 1%;
  - reward `equity_delta_v1`;
  - podział i budżet treningu.
- **Założenia do potwierdzenia na testnecie** (config `assumptions`):
  - **Reguła marginu przy odwróceniu:** nowa strona musi się zmieścić w wolnym saldzie sprzed zamknięcia. Skrypt
    `trilevel_v1.rl.testnet_reversal` jest gotowy, ale nieuruchomiony, bo brak klucza testnetu.
  - Obniżenie dźwigni przy otwartej pozycji.
  - Zachowanie progów po zamknięciu lub odwróceniu pozycji (sekcja 2).

## 2. Market SL / TP w silniku

Dokumentacja Hyperliquid (strona TP/SL):
- „The mark price is used to trigger TP/SL orders”;
- „TP/SL market orders have a slippage tolerance of 10%”;
- TP/SL z formularza pozycji „will have a size equal to the entire position … at the time of trigger”.

Zachowanie silnika:
- **Próg** zapamiętuje cenę i znak pozycji, dla której go ustawiono. Ustawienie bez pozycji jest odrzucane
  (`NO_POSITION`). „Anuluj” jest w masce tylko przy aktywnym progu.
- **Wyzwolenie** sprawdzane jest przy każdej historycznej aktualizacji mark, w kolejności z archiwum:
  - long: SL przy mark ≤ próg, TP przy mark ≥ próg; short odwrotnie;
  - bez interpolacji czasu i bez OHLC transakcji jako mark;
  - SL sprawdzany przed TP, a oba przed likwidacją przy tej samej aktualizacji (kolejność przyjęta).
- **Wykonanie:**
  - reduce-only IOC na całą bieżącą pozycję, limit 10% poza mark w chwili wyzwolenia;
  - przechodzi przez ten sam model wykonania co każde zlecenie taker: estymata najlepszego poziomu, dalsze
    poziomy replayu, brak danych o głębokości, ograniczenie danych;
  - cena progu służy tylko do wyzwolenia; cena i ilość wykonania wynikają z płynności.
- **Po wyzwoleniu:**
  - wyzwolony próg znika, także gdy wykonał się tylko częściowo; reszta IOC wygasa;
  - drugi próg zostaje, dopóki pozycja ma ten sam znak, i obejmuje wtedy pozostałą wielkość, także poniżej
    minimalnego nominału 10 USD, bo reduce-only jest z tej reguły zwolnione;
  - oba progi znikają przy pełnym zamknięciu, odwróceniu i likwidacji, więc zabezpieczenie nigdy nie otwiera
    nowej pozycji.

  **Założenie:** dokumentacja nie opisuje zachowania drugiej nogi ani progów po zamknięciu lub odwróceniu pozycji.
- **Zmiana wielkości pozycji przed wyzwoleniem** (dokupienie, częściowa redukcja) jest uwzględniana: zlecenie
  obejmuje pozycję z chwili wyzwolenia.
- **Rozdzielczość mark:** archiwum ma mark tylko raz na minutę (asset_ctxs, hh:mm:00). Progi mogą się więc
  wyzwolić najwyżej raz na minutę, na granicy decyzji: po obserwacji (200 ms wcześniej), a przed dotarciem zlecenia
  (300 ms później). Ruch wewnątrz minuty, który przekracza próg i wraca, nie wyzwala progu. Przekroczenie progu
  między dwoma odczytami mark jest widoczne dopiero przy następnym odczycie, więc wykonanie może wypaść daleko za
  progiem.

## 3. Dane, podział chronologiczny i budżet (ustalone przed treningiem)

- **Fragmenty:**
  - tygodniowe, ze zrekonstruowanego S3 l2Book (20 poziomów) i transakcji Hyperliquid, z cechami t221;
  - kadencja S3: ~0,54 s do 05.2026, ~5,4 s od końca czerwca 2026;
  - lista bloków w `reports/rl_taker_tpsl_v1/plan.json`.

  | część | zakres | bloki | uwagi |
  | --- | --- | ---: | --- |
  | trening | 2025-05-06 → 2026-04-01 | 47 | start po jedynej zmianie taryfy opłat w dev (2025-05-05); tydzień 2025-11-18 pominięty, bo w S3 nie ma z niego żadnej migawki |
  | ocena A | 2026-04-01 → 06-02 | 10 | w zakresie dopasowania i selekcji generatorów cech t221 (< 2026-06-02); 2026-05-30 pominięty, bo przez 17 h brak mark / oracle |
  | ocena B | 2026-06-02 → 07-02 | 5 | okno wyboru epok Studenta w study, w którym wybrano t221 |
  | ocena C | 2026-07-02 → 08-01 | 5 | lipcowy replay, na którym wygrał t221; 2026-07-08 pominięty, bo przez całą dobę brak mark |

  **Żaden okres oceny nie jest niezależny od wyboru t221.** Holdout (od 2026-08-01) nie był czytany.
- **Budżet treningu:**
  - PPO, 47 bloków × 3 przejścia (kolejność bloków losowana seedem 37 osobno dla każdego przejścia) × 8 iteracji
    = 1 128 iteracji;
  - na iterację 1 024 epizody × 60 kroków, razem 69,3 mln decyzji;
  - sieć 128 × 2, lr 3e-4, 4 epoki, minibatch 4 096;
  - czas 1 357 s (RTX 4060 Laptop, 14 wątków symulatora);
  - zapisana polityka to stan po ostatniej iteracji, bez wyboru checkpointu: sha256 `d427033a…72e3b1`
    (`reports/rl_taker_tpsl_v1/policy.sha256`).
- **Przebieg treningu** (strata kapitału na iterację, 1 024 epizody po 1 h):
  - pierwsze ~94 iteracje: −6 295 USD;
  - minimum w 10. dwunastce iteracji: −163 USD;
  - ostatnie ~94 iteracje: −670 USD, przy spadającej entropii (6,97 → 4,74) i rosnących opłatach.

  Polityka nie nauczyła się zarabiać.

  **Krytyk praktycznie się nie uczył** (`loss_critic` ≈ 0, ujemna wyjaśniona wariancja), bo reward
  `equity_delta_v1` ze skalą 1e-4 daje przy 100 USDC nagrody rzędu 1e-6. Uczenie działało jak REINFORCE na
  znormalizowanych przewagach. To słabość wartości technicznych, nie decyzja do zmiany po fakcie.
- **Ocena:**
  - zamrożona polityka, deterministyczna (moda);
  - na każdy blok 256 środowisk × 2 epizody;
  - wariant centralny i niekorzystny z tymi samymi seedami, więc epizody są sparowane (te same starty).

## 4. Pomiar i kalibracja wykonania (Tardis)

- **Dane:** 13 darmowych dni Tardis (1. dzień miesiąca, 2025-07 → 2026-07), rozdział bez zmian:
  - 8 dni kalibracyjnych 2025-07 → 2026-02;
  - 5 dni kontrolnych 2026-03 → 2026-07.
- **Źródła i głębokość:** `incremental_book_L2`, gdzie każdy wiersz to pełny arkusz:
  - dni 2025-07-01 → 2026-06-01 mają **20 poziomów** na stronę;
  - 2026-07-01 ma tylko **5 poziomów**;
  - BBO z `book_ticker`.
- **Zlecenie testowe:**
  - decyzja o hh:mm:00, dotarcie po 300 ms;
  - limit = ostatnia transakcja sprzed obserwacji ± 1%;
  - przejście po znanych poziomach w chwili dotarcia, VWAP ważony wykonaną ilością;
  - nominały 10 / 100 / 500 / 1 000 / 2 000 / 4 000 / 8 000 USD, obie strony. 8 000 USD to górna granica pełnej
    ilości przy odwróceniu z 100 USDC przy 40×;
  - 1 zlecenie na minutę dnia na każdą kombinację: 161 280 zleceń kalibracyjnych i 100 800 kontrolnych, w tym
    odrzucone zlecenia 10 USD.
- **Definicje:**
  - koszt = strona × (VWAP − mid w chwili dotarcia) / mid;
  - ruch = strona × (mid w chwili dotarcia − mid w chwili decyzji) / mid, liczony osobno.

Wyniki (pełne tabele: `reports/rl_taker_tpsl_v1/measure_summary.json`):

| dni | strona | nominał USD | pełne | częściowe | zerowe | poza znaną głębokością | brak arkusza (luka danych) | koszt mediana bp | koszt p95 bp | ruch decyzja→dotarcie p95 bp |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| kalibr. | kupno | 100 | 99,83% | 0,03% | 0 | 0,03% | 0,14% | 0,047 | 0,17 | 0,06 |
| kalibr. | kupno | 1 000 | 99,78% | 0,08% | 0 | 0,08% | 0,14% | 0,047 | 0,29 | 0,06 |
| kalibr. | kupno | 4 000 | 99,72% | 0,14% | 0 | 0,14% | 0,14% | 0,047 | 0,41 | 0,06 |
| kalibr. | kupno | 8 000 | 99,64% | 0,22% | 0 | 0,22% | 0,14% | 0,047 | 0,50 | 0,06 |
| kalibr. | sprzedaż | 4 000 | 99,71% | 0,15% | 0 | 0,15% | 0,14% | 0,047 | 0,50 | 0,09 |
| kalibr. | sprzedaż | 8 000 | 99,60% | 0,26% | 0 | 0,26% | 0,14% | 0,047 | 0,59 | 0,09 |
| kontr. | kupno | 4 000 | 99,49% | 0,39% | 0 | 0,39% | 0,12% | 0,073 | 0,42 | 0,07 |
| kontr. | kupno | 8 000 | 99,33% | 0,54% | 0 | 0,54% | 0,12% | 0,073 | 0,52 | 0,07 |
| kontr. | sprzedaż | 4 000 | 99,56% | 0,32% | 0 | 0,32% | 0,12% | 0,073 | 0,43 | 0,14 |
| kontr. | sprzedaż | 8 000 | 99,43% | 0,44% | 0 | 0,44% | 0,12% | 0,073 | 0,53 | 0,14 |

- **Koszt:**
  - mediana ≈ połowa spreadu 1 USD przy cenie ~117 tys. (0,047 bp kalibracja, 0,073 bp kontrola);
  - p95 rośnie z rozmiarem od 0,09 do 0,59 bp;
  - wszystkie wykonane zlecenia razem: p99,9 = 1,6 bp, maksimum 4,3 bp (kalibracja) i 3,0 bp (kontrola);
  - ruch decyzja→dotarcie: mediana 0, p99,9 ≈ 2 bp, maksimum 6,7 bp.

  **Ochrona 1% (100 bp) nie zadziałała ani razu.** Na żadnym dniu nie ma przypadku braku płynności w granicach
  limitu. Ochrona 10% dla SL / TP jest tym bardziej luźna.
- **Rodzaje niewykonania, rozdzielone:**
  - **Brak danych o dalszych poziomach:** zlecenie potrzebowało więcej niż znane poziomy, a limit zostawiał
    miejsce. 0,02–0,26% zleceń w kalibracji, 0,08–0,54% w kontroli; udział rośnie z rozmiarem, a w kontroli
    pochodzi głównie z 2026-07-01, który ma tylko 5 poziomów.
  - **Brak arkusza:** luka w danych, bo BBO lub arkusz Tardis był starszy niż 5 s. Ok. 0,1–0,2% minut.
  - **Odrzucenie giełdy:** wyłącznie zlecenia 10 USD, które po zaokrągleniu do 1e-5 BTC spadły poniżej minimum
    10 USD (16 052).
- **Poślizg w modelu treningowym:** model centralny hyb z `replay_depth`, oceniany na tych samych zleceniach, daje
  medianę kosztu równą pomiarowi (np. kontrola, kupno 4 000 USD: 0,073 bp) i p95 0,38 bp wobec 0,42 bp
  zmierzonego. Model niekorzystny daje p95 0,52 bp. Kalibracja jest więc zgodna z pomiarem w zakresie danych.
- **Zakres danych:** BTC-PERP, nominał do 8 000 USD, 20 poziomów (5 w 2026-07), opóźnienie 300 ms, 13 dni po
  1 440 minut. Większych zleceń i dni o skrajnej zmienności spoza tych 13 dni pomiar nie obejmuje.

## 5. Wyniki zamrożonej polityki per okres

- **Metryki:**
  - USD na 1-godzinny epizod przy starcie 100 USDC;
  - „wykonanie vs mark” = Σ strona × ilość × (mark w chwili filla − cena filla);
  - reszta tożsamości księgowej ≤ 1e-9 USD.
- **Liczba epizodów:** A 5 120, B 2 560, C 2 560 na wariant.

| okres | wariant | PnL netto | ruch BTC | wykonanie vs mark | opłaty | funding | obrót USD | epizody > 0 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | centralny | −0,606 | +0,195 | −0,020 | −0,783 | +0,003 | 1 740 | 42,9% |
| A | niekorzystny | −0,607 | +0,196 | −0,023 | −0,783 | +0,003 | 1 740 | 42,9% |
| B | centralny | −1,111 | −0,121 | −0,000 | −1,001 | +0,011 | 2 225 | 44,5% |
| B | niekorzystny | −1,094 | −0,095 | −0,007 | −1,003 | +0,011 | 2 229 | 44,5% |
| C | centralny | −1,118 | −0,244 | +0,004 | −0,895 | +0,018 | 1 990 | 37,7% |
| C | niekorzystny | −1,117 | −0,243 | +0,003 | −0,895 | +0,018 | 1 989 | 37,7% |

- **Polityka traci we wszystkich okresach**, głównie na opłatach taker (0,045% od obrotu).
  - Ruch BTC jest dodatni tylko w A.
  - Wpływ ceny wykonania jest bliski zera, co zgadza się z pomiarem kosztu ~0,05–0,07 bp.
- **Wariant niekorzystny vs centralny** (sparowane różnice):
  - A: −0,001 USD (95% −0,005…+0,004);
  - B: +0,017 (−0,007…+0,060);
  - C: +0,000 (−0,001…+0,003).

  Kalibracja niekorzystna nie zmienia wyniku, bo koszt najlepszego poziomu jest za mały wobec opłat.
- **Weryfikacja taker:** 0 fillów maker we wszystkich okresach i wariantach. Fille taker: A 14 062, B 8 919,
  C 6 487 (centralny).
- **Zachowanie polityki:**
  - element zlecenia „nic” w 95–96% minut;
  - pozycja otwarta w 94–97% minut;
  - SL aktywny w 73–76% minut, TP w 88–89%;
  - dźwignia docelowa 40× w 68,5% decyzji, 20× w 24%;
  - mediana pozycji 1 560 USD, p95 4 044 USD;
  - likwidacje: A 13, B 22, C 2 (przy 40×).
- **Zlecenia powyżej 4 000 USD** (nominał po limicie): A 75, B 112, C 19, maks. 6 629 USD.
  - Wszystkie to otwarcia lub dokupienia przy 40× po wzroście kapitału epizodu ponad 100 USDC (≤ 40 × kapitał).
  - Wszystkie wykonane.
- **Odwrócenia** (reguła marginu = założenie): A 8, B 16, C 4, wszystkie wykonane, 0 odrzuceń MARGIN.

## 6. Wyjścia przez SL i TP

| okres | wariant | wyjścia SL | w tym częściowe | wyjścia TP | w tym częściowe | progi usunięte z pozycją |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| A | centralny | 200 | 0 | 436 | 0 | 505 |
| A | niekorzystny | 199 | 2 | 436 | 0 | 502 |
| B | centralny | 344 | 0 | 570 | 0 | 741 |
| B | niekorzystny | 347 | 0 | 573 | 0 | 745 |
| C | centralny | 65 | 0 | 105 | 0 | 130 |
| C | niekorzystny | 65 | 0 | 105 | 0 | 130 |

Różnica próg → wykonanie, w bp; dodatnia = gorzej dla tradera niż próg (wariant centralny):

| okres | rodzaj | n | mark przy wyzwoleniu vs próg, mediana / p95 / maks. | wykonanie vs próg, p5 / mediana / p95 / maks. | wykonanie vs mark, mediana / p95 |
| --- | --- | ---: | --- | --- | --- |
| A | SL | 200 | 3,4 / 19,3 / 40,0 | 0,3 / 3,8 / 25,5 / 40,0 | 0,14 / 8,5 |
| A | TP | 436 | −3,3 / −0,1 / 0 | −29,8 / −3,4 / 0,1 / 7,2 | 0,00 / 3,0 |
| B | SL | 344 | 4,1 / 22,0 / 65,0 | −2,0 / 4,8 / 23,2 / 63,0 | 0,17 / 5,5 |
| B | TP | 570 | −3,6 / −0,1 / 0 | −21,8 / −3,8 / 0,2 / 3,4 | 0,00 / 1,8 |
| C | SL | 65 | 5,3 / 40,2 / 43,1 | −0,4 / 5,1 / 42,9 / 45,9 | 0,00 / 6,1 |
| C | TP | 105 | −2,7 / −0,3 / 0 | −15,8 / −2,6 / 0,3 / 1,3 | 0,16 / 1,7 |

- **Rozkład różnicy próg → wykonanie wynika prawie w całości z rozdzielczości mark,** a nie z płynności.
  - Mark jest odczytywany raz na minutę (637 825 aktualizacji: mediana odstępu 60 s, p99 60 s, maks. 1 307 s).
  - Próg jest więc stwierdzany dopiero przy pierwszym odczycie za nim. SL wypada średnio 6–8 bp za progiem
    (p95 19–40 bp), TP średnio 5–7 bp lepiej.
  - Samo wykonanie względem mark w chwili wyzwolenia: mediana 0–0,2 bp.
- **Szerszy ogon SL wykonanie vs mark** (p95 5–8,5 bp, maks. 19,6 bp) to różnica mark − cena transakcji w szybkim
  ruchu, nie brak głębokości.
- **Częściowe wyjścia:** 2 SL w A w wariancie niekorzystnym. Brak danych o głębokości przy wyzwoleniach
  marginalny: 0,025 BTC w A i 0,004 BTC w B, tylko w wariancie niekorzystnym.

## 7. Gdzie wnioski są ograniczone

1. **Rozdzielczość mark (1 min):** wyzwolenie SL / TP, likwidacja i część PnL z ruchu widzą tylko minutowe odczyty.
   Prawdziwy SL na Hyperliquid wyzwala się na mark liczonym częściej, więc wykonanie byłoby bliżej progu, a
   krótkie przebicia, których tu nie ma, wyzwalałyby progi. Z tego powodu nie można ufać rozkładowi różnicy
   próg → wykonanie ani liczbie wyjść.
2. **Głębokość:**
   - pomiar ma 20 poziomów (5 w 2026-07) i zlecenia do 8 000 USD, więc wnioski o koszcie dotyczą tylko tego
     zakresu;
   - w symulacji 0,6–4,9% wykonanego wolumenu pochodzi z niezweryfikowanych dalszych poziomów replayu
     (`replay_depth`): A 5,8 z 118 BTC, B 3,4 z 90 BTC, C 0,46 z 80 BTC;
   - brak danych o głębokości ≤ 0,025 BTC.
3. **Dni i bloki pominięte** z powodu luk danych (sekcja 3). Tygodnie z lukami S3 w październiku i listopadzie
   2025 oraz lipcu 2026 zostały w planie: wykonanie korzysta tam z modelu opartego na ostatniej transakcji, a
   dalsze poziomy z migawek starszych niż 6 s nie są używane.
4. **Założenia nie potwierdzone na testnecie:** reguła marginu przy odwróceniu, obniżenie dźwigni, zachowanie
   drugiej nogi i progów po zamknięciu lub odwróceniu pozycji, kolejność SL / TP / likwidacja przy tej samej
   aktualizacji mark, mark jako punkt odniesienia ochrony ceny.
5. **Trening:**
   - krótki budżet i wartości techniczne;
   - krytyk nieuczący się przy obecnej skali rewardu;
   - wynik końca treningu gorszy niż w jego połowie.

   Wyniki opisują tę konkretną politykę, nie górną granicę wariantu taker + SL / TP.

## 8. Testy

- **Rust** (`cargo test --no-default-features --release`): **39/39**, w tym 9 nowych dla SL / TP:
  - katalog bez zleceń oczekujących i same fille taker;
  - ustawienie, zmiana i anulowanie progów oraz odmowa bez pozycji;
  - kierunki wyzwolenia long / short między decyzjami;
  - luka przez stop (wykonanie z płynności po zaobserwowanym mark, nie po progu);
  - częściowe wykonanie, po którym drugi próg zamyka resztę poniżej minimalnego nominału, a nic nie otwiera
    pozycji;
  - rozmiar według pozycji zmienionej przed wyzwoleniem;
  - ręczne zamknięcie i odwrócenie usuwają progi;
  - wyzwolenie przez model `cal` z dalszymi poziomami replayu;
  - identyczna obserwacja i maska przy aktywnych progach w wariantach S3 / cal / simple.
- **Python**: `tests/test_rl_taker_tpsl.py` 5/5, `tests/test_rl_env.py` 17/17, `tests/test_perf_policy.py` 4/4.
  - Testy w `test_rl_taker_tpsl.py`:
    - config i nazwy obserwacji;
    - tensor wejścia i 4 maski równe w wariantach centralnym, niekorzystnym i prostym;
    - rollout losowy: 0 fillów maker, tożsamość księgowa w każdym kroku, wyzwolenia tylko za progiem;
    - polityka z 4 głowicami: zapis i odczyt;
    - plan podziału kończy się przed holdoutem, a ocena leży po treningu.
  - Cały zestaw testów repo w tym worktree: 53 testy spoza RL nie przechodzą (np. `test_students_v2`,
    `test_trilevel_student_objective`); tych modułów ta zmiana nie dotyka.
- **Poprawki przy okazji:**
  - `data.load_trades` układa transakcje sprzed 2025-07-27 stabilnie po czasie (wcześniej kolejność bloków była
    niezgodna z czasem, a silnik odrzucał fragment);
  - `execmodel.probe_day` może używać wszystkich poziomów Tardis (domyślnie 5, jak wcześniej).
