# Replay L2 z S3 (~5,4 s) a gęstszy L2 z Tardis (~0,5 s): BTC-PERP, 2026-07-01

Polecenie użytkownika z 2026-11-24, punkty 1–3. Kod: `src/trilevel_v1/rl/tardis.py`, `compare_l2.py`, silnik
`rust/hlsim`. Konfiguracja: `configs/rl_compare_l2_tardis_v1.json` (`status: test_only_not_agreed`). Start 100 USDC
pochodzi z polecenia. Opóźnienia (obserwacja 200 ms, dotarcie zlecenia 300 ms), model anulowań i tabele akcji to
techniczne wartości smoke, identyczne w obu replayach. Nie są uzgodnionymi wartościami eksperymentu.
Wyniki: `data/rl/runs/compare_l2_tardis_20260701/` (`summary.json`, `probes_*.parquet`, `scenario_*.parquet`).

## Dane

| | S3 `l2Book` (obecny replay) | Tardis `incremental_book_L2` |
| --- | --- | --- |
| migawki w dobie | 15 602 | 159 929 |
| odstęp | mediana 5,395 s, maks. 385 s (10 luk > 30 s) | mediana 538 ms, p90 597 ms, maks. 3,8 s |
| głębokość | 20 poziomów na stronę | **5 poziomów na stronę** |
| wiek arkusza w chwili dotarcia IOC | p50 2,81 s, p90 5,0 s, maks. 370 s | p50 0,23 s, p90 0,49 s, maks. 0,66 s |

Tardis udostępnia bez klucza pierwszy dzień każdego miesiąca. Każdy wiersz pliku to pełny arkusz (`is_snapshot`),
a `timestamp` to czas giełdy, ten sam zegar co `time` w S3. W 14 891 chwilach obecnych w obu źródłach 5
najlepszych poziomów jest identycznych w 100%. Usunięto jedną zdublowaną chwilę giełdy (10 wierszy, ponowny odbiór).
Fragment `btc_20260701_tardis` różni się od `btc_20260701` tylko migawkami arkusza. Transakcje (node fills),
mark/oracle, funding, opłaty i meta kontraktu są skopiowane z fragmentu S3. Oba replaye mają te same czasy decyzji:
co minutę, 1 420 decyzji od 00:10 UTC.

## Zmiany silnika potrzebne do porównania

- **Akcja = (zlecenie, dźwignia):** dwa osobne elementy. Element dźwigni to docelowa dźwignia (`updateLeverage`)
  stosowana przed zleceniem. Wielkość zlecenia liczy się przy bieżącej dźwigni konta.
- **Zmiana dźwigni wg Hyperliquid (isolated):** podniesienie przy otwartej pozycji jest dozwolone. Dokumentacja HL:
  „The leverage of an existing position can be increased without closing the position. Leverage is only
  checked upon opening a position.” Margin zostaje wtedy w pozycji, bo zwolnienie marginu przy podniesieniu nie
  jest udokumentowane. Obniżenie dopłaca margin do |q|·mark/nowa_dźwignia z wolnego salda; przy braku środków
  zmiana jest odrzucana (`LEVERAGE_MARGIN`). **Reguły obniżenia nie ma w dokumentacji HL** (tylko źródła
  zewnętrzne), więc to założenie do sprawdzenia na testnecie. Zlecenia w arkuszu są przeliczane na nową dźwignię.
  Wcześniejsza blokada zmiany dźwigni przy pozycji lub zleceniu (`lev_ignored`) została usunięta.
- **Wynik zlecenia w każdym kroku:** ilość żądana i wykonana, nominał, status FULL / PARTIAL / NO_FILL / REJECT /
  RESTED oraz powód niedoboru:
  - **BOOK_LIMIT:** za ceną limitu jest widoczny poziom, więc dostępny arkusz faktycznie nie pozwala wykonać więcej;
  - **NO_DATA:** widoczne poziomy skończyły się przed limitem albo strona była pusta, więc płynność jest dla replayu
    nieznana, a nie stwierdzona jako nieobecna.
- **Poprawka:** cena zlecenia wymaga tylko strony, od której jest liczona. Wcześniej IOC sprzedaży było
  odrzucane, gdy znikały aski.
- `HlEnv.reset_at(t0)`: start epizodu w zadanej chwili, czyli ta sama siatka decyzji w obu fragmentach.

## IOC: 56 800 prób na replay

W każdej z 1 420 minut 40 wariantów: strona × krok ceny {−1, 0, 1, 5, 20} × wielkość {25%, 100%} × dźwignia {1, 40}.
Każdy wariant to świeże konto 100 USDC, a IOC dociera 300 ms po decyzji. Krok −1 to limit po wewnętrznej stronie
spreadu, który z założenia nie krzyżuje arkusza.

| wynik | S3 | Tardis |
| --- | ---: | ---: |
| pełne wykonanie | 43 947 | 44 315 |
| częściowe, granica arkusza | 517 | 691 |
| częściowe, brak danych (za 5. poziomem) | 0 | 146 |
| brak wykonania, granica arkusza (prawie wyłącznie krok −1) | 11 116 | 11 288 |
| odrzucenie, brak danych (pusta strona arkusza w chwili dotarcia) | 1 220 | 360 |

- **Ten sam status:** 95,8% par. Najczęstsze rozbieżności:
  - S3 odrzuca z braku danych, a Tardis wykonuje w pełni: 902;
  - S3 wykonuje w pełni, a Tardis częściowo: 608;
  - S3 częściowo, a Tardis w pełni: 309.
- **Oba wykonane (44 224 par):** ta sama ilość w 92,9%, ta sama średnia cena w 71,6%. Różnica ceny Tardis − S3,
  ze znakiem niekorzystnym dla agenta: średnio −0,34 bp, p1 −4,6 bp, p10 −1,0 bp, mediana 0, p99 +0,49 bp.
  Tardis daje lepszą cenę w 24,6% par, a gorszą w 3,8%.
- **Przyczyna:** stary arkusz S3 ma płynność zdjętą przez transakcje od migawki, a nie widzi nowo dodanej, więc
  zlecenie schodzi głębiej. Przy wieku migawki S3 > 2,7 s średnia różnica to −0,55 bp (cena różna w 38,6% par),
  a przy młodszej −0,11 bp (w 17,6%). **Rzadki replay zawyża koszt natychmiastowego wykonania.**
- **Pusta strona arkusza w chwili dotarcia:**
  - S3: 61 stron w 57 minutach, z czego 580 prób przy migawce starszej niż 30 s (luki archiwum);
  - Tardis: 18 minut. Są to zamiatające kupna lub sprzedaże przez więcej niż 5 widocznych poziomów tuż po pełnej
    minucie, między migawkami. Płynność za 5. poziomem jest wtedy nieznana: to NO_DATA, nie brak płynności.
- **Głębokość:** przy krokach 5 i 20 Tardis kończy z NO_DATA 60 i 64 razy, bo za 5. poziomem nie ma danych.
  S3 przy 20 poziomach wykonuje te zlecenia w pełni. Gęstszy w czasie Tardis jest płytszy w cenie.

## Scenariusz: jedno konto 100 USDC na replay, te same akcje

Cykl 12 decyzji powtórzony 118 razy (1 420 decyzji):
1. otwarcie long (dźwignia 3);
2. podniesienie dźwigni do 10× przy pozycji;
3. obniżenie do 2× przy pozycji;
4. powiększenie;
5. redukcja;
6. zamknięcie;
7. otwarcie short 5×;
8. obniżenie do 1× przy shorcie;
9. odwrócenie na long;
10. IOC sprzedaży nad bidem (nie może skrzyżować);
11. zamknięcie;
12. zmiana dźwigni bez pozycji.

| | S3 | Tardis |
| --- | ---: | ---: |
| equity końcowe | 49,55 USD | 50,44 USD |
| opłaty | 47,36 USD | 49,52 USD |
| ten sam skutek decyzji | 96,5% | |
| maks. błąd tożsamości księgowej | 2,6e-14 | 3,2e-14 |

**Podniesienie dźwigni z pozycją:**
- w obu replayach 119/119 zastosowane;
- pozycja i margin bez zmian.

**Obniżenie do 2×:**
- zastosowane z dopłatą marginu;
- odrzucone 4 (S3) i 2 (Tardis) razy, gdy wolne saldo nie wystarczało.

**Obniżenie do 1× przy shorcie 5× na połowie konta:**
- odrzucone 113/118 (S3) i 115/118 (Tardis);
- potrzebny margin przekracza wolne saldo, więc to oczekiwany skutek reguły.

**Otwarcie, redukcja, zamknięcie i odwrócenie:** wykonane jako zamierzone w 92–99% przypadków na
każdym replayu. Odstępstwa wynikają z wcześniejszego niewykonanego zamknięcia albo z pustej strony arkusza.

**„Powiększenie”:** 84 (S3) i 85 (Tardis) ze 119 odrzuceń za wartość < 10 USD. Przy 100 USDC i 2× po
opłatach 25% pozostałego miejsca spada poniżej minimalnej wartości zlecenia. To właściwość małego konta, nie
różnica źródeł.

## Wnioski i ograniczenia

1. Gęstszy L2 zmienia wynik pojedynczego IOC rzadko: 4,2% statusów i 7,1% ilości. Systematycznie poprawia za to
   cenę (średnio o 0,34 bp, do kilku bp w ogonie) i usuwa większość odrzuceń z powodu pustego lub starego
   arkusza.
2. Tardis ma tylko 5 poziomów: zlecenia sięgające głębiej kończą się NO_DATA. Połączenie obu źródeł, czyli 5
   świeżych poziomów z Tardis i dalszych poziomów z ostatniej migawki S3, byłoby nowym modelem arkusza. Wymaga
   decyzji użytkownika.
3. Jedna doba, jedna konfiguracja opóźnień. Wartości testowe nie są uzgodnione.
4. Pozycji w kolejce i zleceń w arkuszu (GTC/ALO) nie porównywano, bo dotyczą ich te same ograniczenia L2 bez L4
   w obu źródłach.
