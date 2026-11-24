# Model wykonania zleceń BTC-PERP dla środowiska RL (2026-11-24)

Polecenie użytkownika: `instrukcja-model-wykonania-btc-perp.md`. Gałąź `rl/hyperliquid-env`, punkt wyjścia `a1f800b`,
worktree `TrilevelOptTrader-rl`. Push i merge należą do decyzji użytkownika.

**Kod:**
- `src/trilevel_v1/rl/`: `history.py` (dane dev), `execmodel.py` (estymatory, kalibracja, próby IOC),
  `execstudy.py` (przebieg badania), `execreport.py` (tabele), `execreplay.py` (długie replaye);
- silnik `rust/hlsim` (`exec_model = "cal"`).

**Konfiguracje:**
- `configs/rl_exec_model_v1.json`: podział dni, siatka prób, reguła wyboru;
- `configs/rl_exec_table_hyb_v1.json`: tabela wybranego wariantu dla silnika;
- `configs/rl_env_exec_hyb_smoke_v1.json` i `configs/rl_env_exec_s3_smoke_v1.json`: środowisko z nowym i obecnym
  wykonaniem;
- `configs/rl_exec_replay_v1.json`: długie replaye.

Wszystkie wartości opóźnień, siatki prób i parametry techniczne mają status `test_only_not_agreed`.

Małe tabele i podsumowania: `reports/rl_exec_model/`. Pełne wyniki: `data/rl/runs/exec_model_v1/` i
`data/rl/runs/exec_replay_v1/`.

## 1. Najważniejsze wnioski

1. **Najlepiej wypada wariant `hyb`: skalibrowana najlepsza oferta.** Ma dwa tryby:
   - **migawka S3 młodsza niż 1 s:** najlepsza oferta replayu S3 jest korygowana empirycznymi rozkładami błędu;
   - **migawka starsza:** najlepsza oferta wynika z ostatniej transakcji i skalibrowanego offsetu, bez migawki.

   Próg 1 s wyznaczono na dniach kalibracyjnych regułą zapisaną przed obliczeniem (commit `8bfd22a`). Dni kontrolne
   go potwierdzają.
2. **Wyniki na dniach kontrolnych** (marzec–lipiec 2026, IOC do 4 000 USD, czyli zakres konta 100 USDC przy ≤ 40×):

   | | `hyb` | obecny replay S3 |
   | --- | ---: | ---: |
   | ta sama końcowa pozycja co według BBO | 99,5% | 98,5% |
   | ten sam status przy wykonalnym zleceniu | 97,7% | 92,2% |
   | błąd ceny wspólnie wykonanej ilości, średnio | 0,00 bp | +0,085 bp (S3 zawyża koszt) |
   | błąd ceny, p95 wartości bezwzględnej | 0,15 bp | 0,45 bp |

   Przewaga rośnie z wiekiem migawki. Przy migawce starszej niż 6 s ta sama pozycja wynosi 99,2% dla `hyb` i 77%
   dla S3.
3. **Głębokość poza najlepszym poziomem pozostaje niezweryfikowana** w całym dev, bo pięć poziomów Tardis jest
   tylko dla 2026-07-01. Mała widoczna ilość na najlepszym poziomie jest częsta, więc ścisła polityka „reszta =
   ograniczenie danych, koniec epizodu” kończy epizody 100 USDC po 1–43 decyzjach. Dostarczam dwie polityki
   (`exec_beyond_best`):
   - **`truncate`:** epizod się kończy;
   - **`replay_depth`:** reszta idzie po dalszych poziomach replayu S3 i jest liczona jako niezweryfikowana. To 0,1–2%
     wypełnionej ilości w długich replayach. Na 2026-07-01 polityka jest nie gorsza od S3 do 40 tys. USD.

   **Wybór należy do użytkownika.**
4. **Kalibracja centralna i niekorzystna** dają w długich replayach na identycznych akcjach ten sam wniosek
   ekonomiczny:
   - końcowe equity różni się o < 0,1 USD na 100 USDC;
   - przy tych akcjach o wyniku decydują opłaty, a nie wariant wykonania.
5. **Kadencja S3 `l2Book` zmienia się w dev:**
   - przez większość okresu migawka jest co ~0,54 s (86% minut ma migawkę ≤ 1 s w chwili dotarcia zlecenia);
   - od drugiej połowy czerwca 2026 kadencja to ~5,4 s.

   Wcześniejszy opis „~5,4 s” dotyczył tylko tej końcówki.
6. **Zlecenia oczekujące (GTC / ALO) pozostają bez walidacji kolejki** (brak L4). Silnik i renderer oznaczają je
   jako niezweryfikowane.

## 2. Dane i czas

### 2.1 Zakres dev i S3

Dev to 2025-04-21 10:48 → 2026-08-01 00:00 UTC (kalendarz w AGENTS.md). Holdout nie był czytany: `data.py` i
`history.py` odmawiają zakresu sięgającego 2026-08-01.

| miara | wartość |
| --- | ---: |
| godziny kalendarza dev | 11 198 |
| godziny z plikiem S3 `l2Book` | 10 659 (brak 539; 446 dni z danymi) |
| minuty decyzji dev | 671 832 |
| minuty z migawką ≤ 1 s w chwili dotarcia (+300 ms) | 578 935 (86,2%) |
| ≤ 6 s | 623 447 (92,8%) |
| ≤ 30 s | 625 777 |
| ≤ 300 s | 637 304 |
| minuty z mark / oracle (`asset_ctxs`) nie starszym niż 120 s | 669 286 |
| minuty z plikiem transakcji | 671 832 |

Dotarcie po 1 000 ms daje praktycznie te same liczby (≤ 1 s: 575 759).

**Kadencja migawek S3:**
- mediana 0,54–0,55 s od kwietnia 2025 do maja 2026;
- czerwiec 2026 jest mieszany (p99 5,45 s);
- lipiec 2026: 5,39 s.

W okresie 0,54 s każda doba ma jednak 4–12 przerw dłuższych niż 30 s, zwykle ~6 min (luki archiwum).

**Ciągłe odcinki do epizodów:**

| reguła ciągłości | minuty użyteczne | odcinki | minuty w odcinkach ≥ 1 h / ≥ 6 h / ≥ 24 h / ≥ 7 dni |
| --- | ---: | ---: | --- |
| migawka ≤ 30 s, mark ≤ 120 s, transakcje (obecny replay) | 620 044 | 3 673 | 608 566 / 386 225 / 300 375 / 120 625 |
| migawka ≤ 60 s, jak wyżej | 622 452 | 3 800 | 611 172 / 390 762 / 306 986 / 130 730 |
| `hyb`: tylko mark ≤ 120 s i transakcje | 669 286 | 35 | 669 255 / 669 070 / 669 070 / 576 231 |

Przy obecnym replayu mediana odcinka to 7 min, bo krótkie luki archiwum tną dobę. Wariant `hyb` wykonuje IOC bez
świeżej migawki, więc przy nim tną ją tylko luki mark/oracle (najdłuższy odcinek: 2 352 h od 2026-01-17).

**Zastrzeżenie:** w 42 281 z tych minut migawka ma więcej niż 60 s. Poziomy arkusza w obserwacji agenta są wtedy
nieaktualne, bo obserwacja się nie zmieniła. Dawne „10 669 / 11 208 godzin” liczyło godziny z plikiem, a nie
długość użytecznego treningu. Pliki: `reports/rl_exec_model/coverage_arrival300.json` i `..._1000.json`.

### 2.2 Tardis BBO i głębokość

Hyperliquid ma kanał websocket `bbo`. Tardis zapisuje go od 2025-06-26 jako dataset `book_ticker`. Dowód to
`api.tardis.dev/v1/exchanges/hyperliquid`, `channelDetails`: kanał `bbo` ma `sourceFor: book_ticker`. Dataset
`quotes` jest według dokumentacji Tardis odtwarzany z L2 i nie był używany.

Pobrano 13 darmowych pierwszych dni miesiąca od 2025-07-01 do 2026-07-01, bez klucza API i z ogólną nazwą klienta.

**Kontrola zegara:** w chwilach migawek S3 najlepsze ceny obu źródeł są równe w 98,6–100% przypadków, ceny z
ilościami w 89–100%. Oba źródła opisują ten sam blok.

**Pokrycie:**
- aktualizacje BBO mają medianę odstępu 78–135 ms;
- chwila jest uznawana za pokrytą, gdy odstęp między otaczającymi ją aktualizacjami jest ≤ 5 s;
- pokrytych jest 99,6–100% sekund dnia;
- odstęp > 5 s zdarza się 0–18 razy na dzień, najdłuższy wynosi 156 s (2026-03-01).

| dzień | aktualizacje BBO | luki > 5 s | pokrycie | migawki S3 | top S3 = BBO (cena / cena+ilość) |
| --- | ---: | ---: | ---: | ---: | --- |
| 2025-07-01 | 569 115 | 3 | 0,9998 | 158 498 | 1,000 / 1,000 |
| 2025-08-01 | 632 453 | 0 | 1,0000 | 157 900 | 1,000 / 1,000 |
| 2025-09-01 | 598 799 | 0 | 1,0000 | 158 016 | 0,993 / 0,960 |
| 2025-10-01 | 570 952 | 4 | 0,9997 | 158 076 | 0,996 / 0,973 |
| 2025-11-01 | 481 506 | 6 | 0,9986 | 156 034 | 0,999 / 0,985 |
| 2025-12-01 | 678 397 | 1 | 0,9998 | 157 489 | 0,986 / 0,938 |
| 2026-01-01 | 408 447 | 18 | 0,9975 | 152 388 | 0,999 / 0,985 |
| 2026-02-01 | 626 571 | 16 | 0,9959 | 154 470 | 0,991 / 0,966 |
| 2026-03-01 | 669 009 | 3 | 0,9978 | 153 553 | 0,999 / 0,998 |
| 2026-04-01 | 708 723 | 0 | 1,0000 | 155 227 | 1,000 / 0,999 |
| 2026-05-01 | 621 799 | 0 | 1,0000 | 153 558 | 1,000 / 0,999 |
| 2026-06-01 | 660 856 | 0 | 1,0000 | 155 870 | 1,000 / 0,997 |
| 2026-07-01 | 721 062 | 0 | 1,0000 | 15 602 | 0,988 / 0,892 |

**Podział dni** zapisano przed jakimkolwiek dopasowaniem (commit `906183b`):
- kalibracja: osiem pierwszych dni (2025-07 → 2026-02);
- kontrola: pięć późniejszych (2026-03 → 2026-07);
- 2026-07-01 jest także kontrolą głębokości (Tardis `fastBook`: 5 poziomów co ~0,5 s, od 2026-06-17).

Przed 2026-06-17 L2 w Tardis to te same migawki `l2Book` co S3, więc nie daje niezależnej kontroli.

### 2.3 Czas decyzji i dotarcia

- **Decyzja:** w siatce minut, po udostępnieniu cech ostatniej zamkniętej świecy. Opóźnienie dostępności historii to
  0 s, założone w `base-1.0`.
- **Obserwacja:** stan sprzed 200 ms.
- **Dotarcie zlecenia:** 300 ms po decyzji. To punkt odniesienia wcześniejszego porównania, a nie pomiar live.
- **Stan rynku przy wykonaniu:** wyłącznie zdarzenia z czasem giełdy ≤ chwila dotarcia, czyli ostatnia migawka i
  transakcje od jej zapisu. Następna migawka ani następna transakcja nie zmienia wcześniejszego wykonania.

**Wrażliwość na dotarcie po 100 / 300 / 1 000 / 3 000 ms** (wszystkie próby kontrolne):

| dotarcie | `hyb` ta sama pozycja | S3 ta sama pozycja | `hyb` błąd ceny p95 | S3 błąd ceny p95 |
| ---: | ---: | ---: | ---: | ---: |
| 100 ms | 0,984 | 0,975 | 0,147 bp | 0,545 bp |
| 300 ms | 0,985 | 0,977 | 0,148 bp | 0,545 bp |
| 1 000 ms | 0,985 | 0,976 | 0,250 bp | 0,681 bp |
| 3 000 ms | 0,990 | 0,978 | 0,280 bp | 0,891 bp |

## 3. Estymatory i kalibracja

Wszystkie estymatory są przyczynowe. Szacują najlepszą cenę i dostępną ilość po każdej stronie w chwili dotarcia.

| nazwa | opis |
| --- | --- |
| `s3` | obecny replay: ostatnia migawka minus transakcje od niej (reguła silnika, 20 poziomów). Kernel w Pythonie zgadza się z silnikiem 15 601/15 601. |
| `trade` | ostatnia transakcja i jej strona, plus skalibrowany offset w krokach ceny i ilość. Klucz: czy ostatnia transakcja zjadła tę stronę × wiek ostatniej transakcji. |
| `cal` | najlepszy poziom `s3` plus empiryczne rozkłady (błąd ceny, prawdziwa ilość). Klucz: wiek migawki × odległość najlepszej oferty replayu od ostatniej transakcji × liczba transakcji od migawki. |
| `hyb` | `cal` dla wieku migawki < 1 s, `trade` od 1 s |

**Łączna kalibracja ceny i ilości.** Dla każdej grupy cena to mediana błędu (wariant centralny) albo 75. percentyl
błędu przeciw biorącemu (niekorzystny). Ilość to kwantyl 0,5 albo 0,25 liczony tylko w wierszach z dokładnie tym
błędem ceny. Gdy błąd jest 0, a replay pokazuje tam ilość, kwantyl dotyczy stosunku prawdziwej ilości do pokazanej.
Dzięki temu taniej cenie nie przypisuje się ilości z droższego przypadku.

**Grupy z małą liczbą obserwacji:** przy < 200 obserwacji estymator przechodzi na szerszą grupę: (wiek, odległość),
potem sam wiek, potem wszystkie wiersze z danym błędem ceny. Taki przypadek jest oznaczany (`est_wide`).

**Kalibracja:** 3,04 mln obserwacji z ośmiu dni kalibracyjnych:
- naturalne, co 1 s;
- **sztuczne luki:** wstrzymane migawki, tak że ostatnia ma ≥ 1, 2, … 6, 10, 30, 60, 120, 300 lub 600 s.

Sztuczne luki są potrzebne, bo dni kalibracyjne mają kadencję 0,54 s. Wiek 1–6 s odtwarza reżim 5,4 s, a dłuższy
luki archiwum.

### 3.1 Błąd najlepszej ceny względem BBO (dni kontrolne)

Błąd jest w krokach ceny (1 USD), znak + oznacza cenę gorszą dla biorącego.

| wiek migawki | model | cena dokładna | średni błąd | \|błąd\| p95 | za tanio | ilość przy dokładnej cenie, log2 mediana | ilość zawyżona |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| naturalny (< 1 s, poza 07-01) | s3 | 0,874 | +1,01 | 5 | 0,018 | 0,00 | 0,27 |
| | cal_c | 0,878 | +0,08 | 2 | 0,058 | 0,00 | 0,27 |
| | trade_c | 0,908 | −0,06 | 1 | 0,055 | −0,32 | 0,45 |
| | **hyb_c** | **0,926** | +0,01 | 1 | 0,033 | 0,00 | 0,27 |
| ≥ 1 s | s3 | 0,745 | +1,77 | 10 | 0,040 | 0,00 | 0,42 |
| ≥ 3 s | s3 | 0,620 | +3,21 | 17 | 0,046 | 0,00 | 0,46 |
| ≥ 6 s | s3 | 0,518 | +4,94 | 23 | 0,042 | 0,00 | 0,48 |
| | cal_c | 0,578 | −0,10 | 7 | 0,235 | 0,00 | 0,49 |
| ≥ 30 s | s3 | 0,241 | +15,7 | 56 | 0,019 | 0,00 | 0,50 |
| ≥ 600 s | s3 | 0,013 | +120 | 313 | 0,001 | +0,08 | 0,51 |
| każdy ≥ 1 s | **hyb_c = trade_c** | **0,902** | −0,06 | 1 | 0,058 | −0,32 | 0,44 |

Obecny replay systematycznie zawyża cenę: arkusz traci płynność zjedzoną przez transakcje, ale nie widzi nowej.
Kalibracja migawki (`cal`) usuwa przesunięcie, ale nie rozrzut przy starych migawkach. Model transakcyjny jest
niezależny od wieku migawki.

**W reżimie lipcowym** (07-01 oraz sztuczne 1–6 s) błąd S3 rośnie z ruchem ceny i z liczbą transakcji od migawki:
- przy ≥ 100 transakcjach S3 trafia cenę w 14%, a `hyb` w 85%;
- przy |ruchu| ≥ 5 kroków: 29% wobec 83%.

Tabele: `top_by_move`, `top_by_activity` w `reports/rl_exec_model/tables.md`.

## 4. IOC: próby na dniach kontrolnych

**Siatka prób:**
- w każdej minucie 50 wariantów: strona × limit od ostatniej transakcji znanej w chwili decyzji {−2, 0, 2, 10, 100
  bp} × nominał {15, 400, 4 000, 40 000, 400 000 USD};
- dotarcie +300 ms;
- 359 700 prób w 7 194 minutach.

**Referencja (BBO):** limit nie sięga najlepszej oferty → brak wykonania (wiadomo). Zlecenie mieści się na
najlepszej ofercie → pełne wykonanie po tej cenie. Potrzebuje dalszych poziomów → część dalsza jest nieznana. Na
2026-07-01 dalsze poziomy pochodzą z pięciopoziomowego `fastBook`.

Próby z jednej minuty dzielą stan rynku. Przedziały ufności liczono bootstrapem po minutach (`ci.json`), a wyniki
podano też per dzień.

**Rozróżnienie odrzuceń:** w próbach nie ma reguł giełdy, liczony jest tylko rynek. Minimalna wartość, zaokrąglenie
i margin pojawiają się w replayach (rozdział 6) jako osobne kategorie.

### 4.1 Zakres konta 100 USDC (≤ 4 000 USD): 215 820 prób, 150 906 wykonalnych według BBO

| model | pełne | częściowe (limit) | częściowe (nieznane dalej) | brak (limit) | nieznane | ten sam status: wszystkie / wykonalne | ta sama pozycja | wykonanie ponad / poniżej BBO | błąd bp średnio | \|bp\| p50 / p95 | \|USDC\| p95 |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- | ---: | --- | ---: |
| s3 | 0,674 | 0,002 | 0,000 | 0,307 | 0,017 | 0,939 / 0,922 | 0,985 | 0,002 / 0,013 | +0,085 | 0 / 0,45 | 0,017 |
| cal_c | 0,669 | 0,002 | 0,028 | 0,301 | 0 | 0,975 / 0,971 | 0,989 | 0,005 / 0,005 | −0,005 | 0 / 0,17 | 0,007 |
| trade_c | 0,700 | 0 | 0 | 0,300 | 0 | 0,961 / 0,949 | 0,991 | 0,006 / 0,003 | −0,007 | 0 / 0,15 | 0,001 |
| **hyb_c** | 0,671 | 0,002 | 0,026 | 0,301 | 0 | **0,982 / 0,977** | **0,995** | 0,003 / 0,002 | **0,000** | 0 / 0,15 | 0,000 |
| hyb_a | 0,669 | 0,002 | 0,027 | 0,303 | 0 | 0,982 / 0,976 | 0,994 | 0,002 / 0,004 | +0,014 | 0 / 0,15 | 0,000 |
| hyb_c_deep | 0,697 | 0,002 | 0 | 0,301 | 0 | 0,965 / 0,952 | 0,995 | 0,003 / 0,002 | +0,002 | 0 / 0,15 | 0,000 |

- **IOC mieszczące się na najlepszej ofercie:** 66,2% prób w tym zakresie i 57,9% wszystkich prób.
- **Ta sama pozycja**, bootstrap po minutach, wszystkie próby: `hyb_c` 0,9853 [0,9846; 0,9860], S3 0,9765
  [0,9755; 0,9776].
- **Średni błąd ceny**, wszystkie próby: `hyb_c` −0,004 bp [−0,006; −0,002], S3 +0,091 bp [0,084; 0,099].
- **`hyb_c_deep` i status:** ma niższy „ten sam status” niż `hyb_c`, bo BBO nie zna dalszych poziomów. Gdy BBO
  mówi „nieznane dalej”, `deep` wykonuje się w pełni. Ocenia to dopiero kontrola głębokości (4.3).

### 4.2 Według dnia, strony, wielkości i wieku (`hyb_c` vs S3, wszystkie wielkości)

**Dzień** (ta sama pozycja / |bp| p95):

| dzień | hyb_c | S3 |
| --- | --- | --- |
| 03-01 | 0,985 / 0,15 | 0,982 / 0,30 |
| 04-01 | 0,988 / 0,15 | 0,984 / 0,21 |
| 05-01 | 0,992 / 0,00 | 0,989 / 0,05 |
| 06-01 | 0,989 / 0,00 | 0,984 / 0,14 |
| **07-01 (reżim 5,4 s)** | **0,972 / 0,42** | **0,945 / 1,53** |

Na 07-01 status przy wykonalnym zleceniu wynosi 0,851 dla `hyb_c` i 0,859 dla S3. Ten jeden wskaźnik jest więc
gorszy, ale `hyb_c` ma lepszą pozycję i cenę.

**Strona:** buy i sell symetryczne. Ta sama pozycja: 0,984 i 0,987 dla `hyb_c`, 0,975 i 0,978 dla S3.

**Nominał** (ta sama pozycja):

| nominał | hyb_c | S3 | cal_c | trade_c |
| ---: | ---: | ---: | ---: | ---: |
| 15 USD | 0,996 | 0,986 | | |
| 400 USD | 0,995 | 0,985 | | |
| 4 000 USD | 0,994 | 0,983 | | |
| 40 000 USD | 0,988 | 0,977 | | |
| 400 000 USD | 0,936 | 0,942 | 0,944 | 0,767 |

Przy 400 000 USD stała ilość modelu transakcyjnego jest za mała.

**Wiek migawki** (ta sama pozycja):

| wiek | hyb_c | S3 |
| --- | ---: | ---: |
| < 1 s | 0,989 | 0,987 |
| 1–6 s | 0,967–0,971 | 0,912–0,955 |
| 30–60 s | 0,979 | 0,849 |
| 120–300 s | 0,965 | 0,719 |
| 300–900 s | 0,977 | 0,669 |

**Sztuczne luki na dniach kontrolnych** (ta sama pozycja / |bp| p95):

| luka | hyb_c | cal_c | S3 |
| --- | --- | --- | --- |
| 30 s | 0,967 / 0,15 | 0,893 / 3,05 | 0,833 / 6,36 |
| 300 s | 0,967 / 0,15 | 0,859 / 7,92 | 0,655 / 25,2 |

To uzasadnia użycie wariantu transakcyjnego w lukach.

### 4.3 Kontrola głębokości 2026-07-01 (BBO + 5 poziomów `fastBook`)

| nominał | S3 ta sama pozycja | hyb_c | hyb_c_deep | S3 status (wykonalne) | hyb_c_deep status |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 000 USD | 0,956 | 0,990 | 0,990 | 0,910 | 0,977 |
| 40 000 USD | 0,945 | 0,980 | 0,980 | 0,866 | 0,928 |
| 400 000 USD | 0,898 | 0,812 | 0,877 | 0,672 | 0,680 |

Dalsze poziomy replayu za skalibrowaną najlepszą ofertą (`deep`) są na tej dobie co najmniej tak dobre jak S3.
**Jedna doba nie weryfikuje głębokości w całym dev.**

## 5. Implementacja w środowisku

- **Silnik:** `exec_model = "cal"` z tabelą `exec_cal`.
  - estymata liczona w chwili dotarcia zlecenia: tabela migawek przy wieku < `switch_age_s`, tabela transakcji przy
    wieku ≥;
  - część taker każdego zlecenia (IOC, część krzyżująca GTC, zamknięcie) idzie po estymacie;
  - sprawdzenie krzyżowania ALO i ceny akcji (krok od najlepszej oferty) używają tej samej estymaty;
  - reszta zlecenia w arkuszu korzysta z dotychczasowego modelu kolejki replayu (maker niezweryfikowany);
  - opłaty, funding, margin isolated, likwidacja i księgowanie bez zmian.
- **Ograniczenie danych** (`data_limited`, powód `data_limit_reason`) nie jest odrzuceniem giełdy ani zamknięciem po
  fikcyjnej cenie. Niewykonalna część się nie wykonuje, a epizod kończy się flagą `truncated`. Powody:
  - `S3_GAP`: migawka starsza niż `max_age_s`; w `hyb` brak limitu;
  - `UNCALIBRATED`;
  - `BEYOND_BEST`: przy `exec_beyond_best = truncate`;
  - `NO_TRADE`.
- **Długa luka S3 a pusty arkusz:**
  - pusta strona przy świeżej migawce to osobna komórka kalibracji (cena z ostatniej transakcji);
  - luka archiwum to wiek migawki, obsługiwany przez model transakcyjny;
  - w replayu S3 ta sama sytuacja daje `NO_BOOK` lub `NO_DATA` (rozdział 6).
- **Wyjścia kroku:** `est_px`, `est_sz`, `est_wide`, `unverified_lots`, `data_limited`, `data_limit_reason`,
  `data_limit_lots`. Są w `transitions.parquet` i w rendererze.
- **Zgodność:** silnik i referencja w Pythonie dają identyczne estymaty na 2026-07-01 (2 × 1 420 decyzji, oba
  warianty; test `test_exec_cal_engine_estimate_equals_python_reference`).
- **Powtarzalność:** batch 6 = batch 1 = pojedyncze epizody, dla 1 i 6 wątków, bit w bit, oba warianty (test). Model
  wykonania nie losuje.
- **Konfiguracja:**
  - `configs/rl_env_v1.json` ma `exec_model: cal`, tabelę oraz `exec_variant: null` i `exec_beyond_best: null`
    (decyzje użytkownika);
  - `configs/rl_env_exec_hyb_smoke_v1.json` to wariant techniczny (central + `replay_depth`, 100 USDC, t221).
- **Obserwacja:** poziomy arkusza w obserwacji to nadal replay S3. Przy długiej luce są nieaktualne.

## 6. Długie replaye na identycznych akcjach (100 USDC)

**Fragmenty:**
- `btc_20260401_7d`: 7 dni, kadencja 0,54 s, 46 luk > 30 s;
- `btc_20260709_14d`: 14 dni, 5,4 s, z luką S3 trwającą 6,5 doby.

Oba są po okresie kalibracji. 2026-07-08 pominięto, bo brakuje tam `asset_ctxs` i fragment odmawia rozliczenia
fundingu bez ceny referencyjnej.

**Akcje:**
- **cykl:** otwarcie, podniesienie i obniżenie dźwigni przy pozycji, powiększenie, redukcja, zamknięcie, short,
  obniżenie do 1×, odwrócenie, IOC niekrzyżujące, zamknięcie, zmiana samej dźwigni;
- **strumień pseudolosowy:** seed 37, ten sam dla każdego wariantu.

| fragment / akcje | wariant | decyzje | koniec | equity końcowe | opłaty | koszt vs mark | niezweryf. ilość |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| 04 cykl | s3 | 10 073 | koniec fragmentu | 4,01 | 92,10 | 3,45 | — |
| | hyb_c, hyb_a (`truncate`) | 1 | BEYOND_BEST | 99,99 | 0,01 | 0,00 | — |
| | hyb_c_deep | 10 073 | koniec fragmentu | 4,00 | 93,14 | 2,04 | 1,9% |
| | hyb_a_deep | 10 073 | koniec fragmentu | 4,01 | 92,78 | 2,40 | 2,0% |
| 04 losowe | s3 | 6 198 | equity < 1 | 1,00 | 113,7 | 16,4 | — |
| | hyb_c_deep | 6 327 | equity < 1 | 0,99 | 124,2 | 5,70 | 1,9% |
| | hyb_a_deep | 6 541 | equity < 1 | 1,00 | 124,2 | 6,25 | 2,5% |
| 07 cykl | s3 | 20 153 | koniec fragmentu | 4,00 | 91,0 | 5,04 | — |
| | hyb_c / hyb_a (`truncate`) | 43 | BEYOND_BEST | 97,90 | 1,92 | 0,11 | — |
| | hyb_c_deep / hyb_a_deep | 20 153 | koniec fragmentu | 3,99 / 3,99 | 93,7 / 93,6 | 1,02 / 1,08 | 0,08% |
| 07 losowe | s3 | 14 785 | equity < 1 | 0,98 | 102,3 | 6,19 | — |
| | wszystkie hyb | 6 325 | equity < 1 | 1,00 | 107,2 | 1,18 / 1,20 | 0 |

- **Wniosek ekonomiczny:** centralny i niekorzystny wariant się nie różnią. Przy tych akcjach koszt determinują
  opłaty (~0,045% od obrotu), a różnice wykonania to 0,05–0,4 USD na fragment.
- **Koszt wykonania względem mark:** S3 go zawyża. W cyklu kwietniowym to 3,45 USD wobec 2,04 USD, a
  w lipcowym, z luką, 5,04 USD wobec 1,02 USD.
- **Akcje z największą różnicą** to otwarcia, odwrócenia i zamknięcia, czyli zlecenia biorące
  (`*_cycle_by_label.parquet`).

**Kategorie wyników zleceń** (cykl lipcowy):

| kategoria | S3 | `hyb_c_deep` |
| --- | --- | --- |
| reguły giełdy | MIN_NOTIONAL 3 284, SIZE_ZERO 2 | MIN_NOTIONAL 7 911 |
| rynek | NO_FILL/BOOK_LIMIT 411, NO_FILL/NO_DATA 1 571, NO_BOOK 4 657 | NO_FILL/BOOK_LIMIT 412 |
| ograniczenie danych | — | — |

W `hyb_c_deep` nie ma `NO_DATA` ani `NO_BOOK`. U S3 te dwie kategorie powstają w luce 6,5 doby: pusty albo stary
arkusz replayu. Więcej `MIN_NOTIONAL` w `hyb` wynika z innej ścieżki equity.

**Zmiana samej dźwigni:**
- podniesienie przy pozycji jest zawsze stosowane;
- obniżenie odrzucone z braku marginu (`LEVERAGE_MARGIN`): w cyklu `hyb_c_deep` 571 razy w kwietniu i 575 w
  lipcu, w lipcowym cyklu S3 2 909 razy.

Reguła obniżenia (dopłata marginu albo odmowa) pozostaje **założeniem**, bo nie ma jej w dokumentacji HL. Wymaga
sprawdzenia na testnecie.

## 7. Testy, wydajność, rollout, renderer

- **Rust:** 24/24 testy (`cargo test --no-default-features --release`), w tym 5 nowych dla trybu `cal`:
  - wykonanie po estymacie;
  - granica limitu i ograniczenie danych;
  - luka S3;
  - ALO;
  - przełączenie na tabelę transakcji;
  - dalsze poziomy jako niezweryfikowane.
- **Python:** 17/17 (`tests/test_rl_env.py`, `tests/test_perf_policy.py`). Nowe testy:
  - konfiguracja i odmowy;
  - batch = single = wątki z tożsamością księgową;
  - zgodność silnika z referencją.
- **Przepustowość** (decyzje/s, mediana z 3 powtórzeń, 2026-07-01, konfiguracje 100 USDC, Intel 14C/20T,
  dławienie Windows wyłączone):

  | batch × wątki | S3 | hyb |
  | --- | ---: | ---: |
  | 1 × 1 | 32,7 tys. | 33,1 tys. |
  | 4096 × 1 | 77,1 tys. | 77,5 tys. |
  | 4096 × 8 | 477 tys. | 477 tys. |
  | 4096 × 20 | 672 tys. | 689 tys. |

  Bez wyłączenia EcoQoS proces uruchomiony z sesji osiągał ~350 tys./s, bo działał tylko na rdzeniach E. `bench.py`
  wyłącza teraz dławienie i zapisuje to w wyniku. Na samym początku tryb `cal` był ~10% wolniejszy, bo maska akcji
  liczyła estymatę osobno dla każdej akcji. Estymata jest teraz liczona raz na stronę.
- **Rollout techniczny:** `data/rl/runs/rollout_exec_hyb_s37`:
  - batch 64, 2 epizody, losowa polityka;
  - obserwacja 235 wymiarów (t221, 162 cechy);
  - 0 ograniczeń danych; 1 227 lotów z niezweryfikowanej głębokości w 82 krokach z wypełnieniem.
- **Renderer:** `render_trace_0_1.html` pokazuje:
  - w nagłówku model wykonania;
  - w panelu decyzji estymowaną najlepszą ofertę, szeroką grupę kalibracji, niezweryfikowaną głębokość i
    ograniczenie danych;
  - w dzienniku zdarzeń wygaśnięcie IOC z powodu danych.

  Strona sprawdzona w Edge headless, bez błędów JS.

## 8. Decyzje i ograniczenia

**Do decyzji użytkownika** (stan sprzed 2026-11-24; punkty 1–3 rozstrzygnięte, zob. 8a):
1. `exec_beyond_best`:
   - `truncate`: ściśle według instrukcji, ale epizody 100 USDC kończą się po kilkudziesięciu decyzjach;
   - `replay_depth`: niezweryfikowana głębokość, oznaczana, 0,1–2% ilości.
2. `exec_variant`: `central` albo `adverse`. Wnioski ekonomiczne w replayach są te same.
3. Czy obserwacja ma pokazywać estymowaną najlepszą ofertę zamiast poziomu 0 replayu.
4. Testnet dla reguły obniżenia dźwigni.

**Czego brakuje, żeby zweryfikować więcej:**
- dalsze poziomy w okresie 0,54 s: L2 Tardis przed 2026-06-17 to te same migawki S3, a `fastBook` jest tylko na
  dzień 07-01;
- jakość wykonań maker: potrzebna kolejka L4;
- zachowanie live przy rzeczywistych opóźnieniach VPS lub węzła.

**Zastrzeżenia:**
- dni kontrolne to pięć pojedynczych dni, a tylko 07-01 jest w reżimie 5,4 s;
- dla wieku 1–6 s i luk wnioski opierają się głównie na sztucznym wstrzymaniu migawek na dniach o kadencji 0,54 s.

## 8a. Decyzje użytkownika z 2026-11-24 i ich wykonanie

**Ustawienia w `configs/rl_env_v1.json`:**
- `exec_variant: central`, `exec_beyond_best: replay_depth`;
- start 100 USDC (wcześniej 10 000 USDC), cechy t221, decyzja co minutę, dźwignia jako osobny element akcji;
- `evaluation.exec_variant: adverse`: kalibracja niekorzystna służy do późniejszej oceny tej samej wytrenowanej
  polityki (`rollout --exec-variant adverse`, porównanie `execeval.py`).

Pozostałe klucze `null` (opóźnienia, model anulowań, długość epizodu, tabele akcji) nadal czekają na decyzję.

**Obserwacja** (12 pól, `env.OBS_NAMES_EXEC`, liczone w chwili obserwacji):
- dla bid i ask: oszacowana cena w bp względem ostatniej transakcji, log1p ilości w BTC, dostępność;
- źródło oszacowania (migawka / transakcje) i flaga szerszej grupy kalibracji;
- wiek migawki to istniejące pole `snapshot_age_s`.

Wykonanie jest liczone w chwili dotarcia zlecenia. Test sprawdza, że źródłem jest tabela transakcji dokładnie
wtedy, gdy migawka ma ≥ 1 s, oraz że bid ≤ ask.

**Brak dalszych poziomów:** gdy w granicy limitu nie ma znanego dalszego poziomu, IOC wykonuje część pokrytą
najlepszą ofertą (i znanymi poziomami replayu), a resztę anuluje jako brak danych o głębokości:
- `act_reason` DEPTH_NO_DATA = 4, ilość w `depth_missing_lots`;
- bez obcięcia epizodu i bez odrzucenia giełdy.

**Dalsze poziomy i IOC powyżej 4 000 USD, próby na dniach kontrolnych** (`hyb_c_deep`, dotarcie 300 ms,
`probe_depth_by_size_age`):

| próby | wielkość | wiek migawki | n | wypełnienie z dalszych poziomów | reszta anulowana (brak głębokości) | ta sama pozycja co BBO |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| naturalne | ≤ 4 000 USD | < 1 s | 175 260 | 3,2% | 0,005% | 0,996 |
| | | 1–30 s | 35 340 | 0 | 0 | 0,992 |
| | > 4 000 USD | < 1 s | 116 840 | 21,8% | 0,2% | 0,976 |
| | | 1–30 s | 23 560 | 29,1% | 0,6% | 0,923 |
| | | ≥ 30 s | 3 480 | 8,4% | 17,4% | 0,793 |
| luka 30 s | ≤ 4 000 USD | ≥ 30 s | 215 820 | 0 | 0 | 0,991 |
| | > 4 000 USD | ≥ 30 s | 143 880 | 18,8% | 8,1% | 0,858 |
| luka 300 s | ≤ 4 000 USD | ≥ 30 s | 215 820 | 0 | 0 | 0,991 |
| | > 4 000 USD | ≥ 30 s | 143 880 | 5,0% | 21,3% | 0,777 |

- **Do 4 000 USD:** luka nie zmienia wyniku.
- **Powyżej 4 000 USD w luce:** co piąte IOC w luce 300 s kończy się częściowo, z resztą anulowaną z braku danych o
  głębokości. Zgodność pozycji z BBO spada wtedy do 0,78–0,86, przy czym BBO też nie zna dalszych poziomów.

**IOC powyżej 4 000 USD w replayach.** Wielkość akcji to pozycja do zamknięcia plus wolne saldo × dźwignia. Margin
zamykanej pozycji nie jest wliczany do nowej części. Odwrócenie od 100 USDC przy 40× sięga więc ~4 000–4 200 USD,
a większe tylko przy kapitale wyższym niż start:
- strumień losowy, kwiecień: 4 IOC powyżej 4 000 USD (maks. 4 203 USD; 2 zamknięcia, 1 odwrócenie): 3 pełne, 1 bez
  wykonania po limicie, bez dalszych poziomów;
- nowy scenariusz `rev40` (otwarcie 40× pełną wielkością, dwa odwrócenia, zamknięcie): zlecenia ~4 000 USD,
  wypełnienia z dalszych poziomów w 10 i 4 krokach, wyłącznie przy migawce < 1 s, bez anulowanej reszty.

| fragment / akcje | dalsze poziomy: kroki / loty | reszta anulowana: kroki / loty |
| --- | --- | --- |
| 04 cykl | 64 / 5 930 | 0 / 0 |
| 04 losowe | 30 / 7 742 | 0 / 0 |
| 04 rev40 | 10 / 2 972 | 0 / 0 |
| 07 cykl | 7 / 254 | 0 / 0 |
| 07 losowe | 0 / 0 | 0 / 0 |
| 07 rev40 | 4 / 8 938 | 0 / 0 |

Wszystkie wypełnienia z dalszych poziomów przypadają na migawki < 1 s. W luce lipcowej (6,5 doby) tabela
transakcji daje najlepszej ofercie ilość rzędu kilku BTC, więc zlecenia konta 100 USDC mieszczą się w niej w całości.

**Ta sama wytrenowana polityka, kalibracja centralna vs niekorzystna** (technicznie: PPO 20 iteracji na
2026-07-01, batch 1 024, wariant central; potem 64 epizody z tymi samymi startami w obu wariantach):

| | central | adverse |
| --- | ---: | ---: |
| średnie equity końcowe | 100,94 USD | 100,76 USD |
| opłaty | 67,4 USD | 65,5 USD |
| kroki z wypełnieniem | 245 | 229 |

- różnica −0,17 USD, 95% bootstrap po epizodach [−0,68; +0,10];
- tylko 7,8% epizodów kończy się niżej w wariancie niekorzystnym;
- ograniczeń danych 0, dalszych poziomów 0.

To test techniczny na dobie treningowej, nie wynik ekonomiczny.

**Pozostałe testy po zmianach:** Rust 25/25, Python 18/18. Przepustowość bez zmian: 4 096 × 20 wątków, S3 687 tys.,
`hyb` 663 tys. decyzji/s (z dodatkowym blokiem obserwacji).

## 8b. Odwrócenie pozycji na testnecie oraz pochodzenie głębokości w lukach (2026-11-24)

### Odwrócenie jednym IOC: testnet niewykonany, reguła pozostaje założeniem

Przygotowano `src/trilevel_v1/rl/testnet_reversal.py` (SDK `hyperliquid-python-sdk` 0.24.0 w `.venv-rl`). Skrypt
obsługuje wyłącznie testnet i odmawia innego adresu.

**Przypadek:**
- isolated, dźwignia 10, long o nominale ≈ 0,7 × wartość konta × 10;
- przed odwróceniem wolne ≈ 0,3 V, nowa strona potrzebuje ≈ 0,7 V marginu, a po zamknięciu wolne byłoby ≈ V.

**Porównywane warianty:**
- **A:** jedno IOC sprzedaży 2q z `reduce_only=false`;
- **B:** zamknięcie IOC `reduce_only=true`, potem otwarcie shortu IOC.

Zapisywane są:
- żądana ilość i limit;
- odpowiedź giełdy (status, ilość wykonana, średnia cena, błąd);
- fille konta (`userFillsByTime`);
- pozycja (`szi`, `entryPx`, `marginUsed`, `leverage`) i `marginSummary` przed, między i po zleceniach.

**Stan:**
- publiczne API testnetu odpowiada. Plan dla konta 1 000 USDC i kursu 59 465: q = 0,11771 BTC, margin otwarcia
  700 USD, wolne ~300 USD;
- **klucza konta testnetowego nie ma w środowisku**, więc żadne zlecenie nie zostało wysłane. Nie przeszukiwano
  dysków w poszukiwaniu kluczy.

Zgodnie z poleceniem bieżąca reguła silnika pozostaje **założeniem**: nowa strona odwrócenia musi się zmieścić w
wolnym saldzie sprzed zamknięcia, inaczej całe zlecenie jest odrzucane (`MARGIN`), a wariant B przechodzi. Test
regresji `reversal_needs_free_margin_for_the_new_side_assumed_rule` przypina to zachowanie.

**Uruchomienie** na zasilonym koncie testnetowym. Klucz API (agent) jest tylko w zmiennej środowiskowej i nigdzie
nie trafia:

```powershell
$env:HL_TESTNET_SECRET_KEY = "<klucz API testnetu>"; $env:HL_TESTNET_ACCOUNT_ADDRESS = "<adres konta>"
.venv-rl\Scripts\python.exe -m trilevel_v1.rl.testnet_reversal --out data/rl/runs/testnet_reversal
```

Wynik trafia do `data/rl/runs/testnet_reversal/reversal_<czas>.json`. Jeśli giełda wykona wariant A w całości, regułę
silnika trzeba zmienić na „margin po zamknięciu” i odwrócić asercję testu.

### Dalsze poziomy w próbach ze sztuczną luką: błąd i poprawka

**Przed poprawką** w próbach z luką 30 s i 300 s fille z dalszych poziomów (`hyb_*_deep`) pochodziły z poziomów
replayu ostatniej migawki **sprzed luki**:

| próby | fille z dalszych poziomów | wiek tej migawki w chwili wykonania |
| --- | ---: | --- |
| luka 30 s | 27 106 z 359 700 | 30,0–407,9 s (mediana 30,3 s) |
| luka 300 s | 7 241 z 359 700 | 300,0–670,0 s (mediana 300,3 s) |

Te poziomy były pomniejszone o transakcje od migawki, ale nie widziały płynności dodanej później. **Uzupełniały więc
brakującą głębokość.** Ten sam błąd był w silniku przy `replay_depth`. Tabela sprzed poprawki:
`reports/rl_exec_model/probe_depth_by_size_age_before_depth_age_limit.parquet`.

**Poprawka (silnik i Python):** poziomy replayu za skalibrowaną najlepszą ofertą są używane tylko wtedy, gdy migawka
ma w chwili wykonania najwyżej `depth_max_age_s` = 6 s (pole w `exec_cal`). To zakres sprawdzony na 2026-07-01:
zwykła kadencja 5,4 s, wiek migawki p90 5,0 s. Przy starszej migawce:
- IOC wykonuje część pokrytą najlepszą ofertą;
- resztę anuluje jako brak danych o głębokości (`depth_missing_lots`, `depth_stale`).

Test `cal_replay_depth_from_before_an_archive_gap_never_fills_missing_depth` sprawdza, że przy migawce 40 s fill
obejmuje tylko najlepszy poziom, a reszta jest anulowana.

**Po poprawce** (`probe_depth_by_size_age`, `hyb_c_deep`):

| próby | wielkość | wiek | fille z dalszych poziomów | wiek użytych poziomów (min–maks) | reszta anulowana | ta sama pozycja |
| --- | --- | --- | ---: | --- | ---: | ---: |
| luka 30 s | > 4 000 USD | ≥ 30 s | **0** | — | 30,2% | 0,747 |
| luka 300 s | > 4 000 USD | ≥ 30 s | **0** | — | 30,2% | 0,747 |
| obie luki | ≤ 4 000 USD | ≥ 30 s | 0 | — | 0 | 0,991 |
| naturalne | > 4 000 USD | < 1 s | 21,8% | 0,0–0,99 s | 0,2% | 0,976 |
| naturalne | > 4 000 USD | 1–30 s | 28,7% | 1,0–5,5 s | 1,1% | 0,920 |
| naturalne | > 4 000 USD | ≥ 30 s | **0** | — | 29,6% | 0,740 |
| naturalne | ≤ 4 000 USD | < 1 s | 3,2% | 0,0–0,99 s | 0,005% | 0,996 |

- Po poprawce żaden fill nie korzysta z poziomów starszych niż 5,5 s, więc poziomy sprzed luki nie uzupełniają
  głębokości.
- **Koszt ścisłości:** dla IOC powyżej 4 000 USD w luce zgodność pozycji z BBO spada z 0,78–0,86 do 0,75. Stare
  poziomy czasem trafiały, ale nie da się tego sprawdzić bez danych o głębokości.
- Zakres konta 100 USDC (≤ 4 000 USD) nie zmienia się.
- Długie replaye są bez zmian: wszystkie fille z dalszych poziomów i tak przypadały na migawki < 1 s.

**Testy:** Rust 27/27, Python 18/18.

## 9. Komendy

```powershell
scripts\run_rl_env.ps1 -ExecModel          # cały łańcuch poniżej
```

```text
python -m trilevel_v1.rl.history download-l2 --workers 24        # S3 l2Book dev (requester pays)
python -m trilevel_v1.rl.history parse-l2 --workers 14
python -m trilevel_v1.rl.history download-bbo                    # Tardis book_ticker (bbo), 13 dni
python -m trilevel_v1.rl.history coverage --out data/rl/runs/exec_model_v1/coverage_arrival300.json
python -m trilevel_v1.rl.execstudy bbo-check   --out data/rl/runs/exec_model_v1
python -m trilevel_v1.rl.execstudy calibrate   --out data/rl/runs/exec_model_v1
python -m trilevel_v1.rl.execstudy probes-cal  --out data/rl/runs/exec_model_v1   # reguła progu (dni kalibracyjne)
python -m trilevel_v1.rl.execstudy control     --out data/rl/runs/exec_model_v1
python -m trilevel_v1.rl.execstudy probes      --out data/rl/runs/exec_model_v1
python -m trilevel_v1.rl.execstudy export-table --out data/rl/runs/exec_model_v1
python -m trilevel_v1.rl.execreport --run data/rl/runs/exec_model_v1 --out data/rl/runs/exec_model_v1/report
python -m trilevel_v1.rl.data build --start 2026-04-01T00:00 --end 2026-04-08T00:00 --name btc_20260401_7d --daily
python -m trilevel_v1.rl.data build --start 2026-07-09T00:00 --end 2026-07-23T00:00 --name btc_20260709_14d --daily
python -m trilevel_v1.rl.execreplay --config configs/rl_exec_replay_v1.json --out data/rl/runs/exec_replay_v1
python -m trilevel_v1.rl.bench --config configs/rl_env_exec_hyb_smoke_v1.json --fragment btc_20260701 --batches 1,1024,4096 --threads 1,8,20 --steps 60 --repeats 3 --out data/rl/runs/bench_exec_hyb
python -m trilevel_v1.rl.rollout --config configs/rl_env_exec_hyb_smoke_v1.json --fragment btc_20260701 --batch 64 --threads 8 --seed 37 --episodes-per-env 2 --record 0,5 --policy random --out data/rl/runs/rollout_exec_hyb_s37
python -m trilevel_v1.rl.render --run data/rl/runs/rollout_exec_hyb_s37 --trace trace_0_1 --out data/rl/runs/rollout_exec_hyb_s37/render_trace_0_1.html
```

Dane: 11 GB surowych plików S3 i 5,9 GB tablic dziennych, oba na D:. Pliki BBO zajmują 117 MB, wyniki badania
490 MB. Na C: nie ma nic.
AWS: profil z `E:\Other\philipz\.aws` przez `AWS_SHARED_CREDENTIALS_FILE` i `AWS_CONFIG_FILE`.
