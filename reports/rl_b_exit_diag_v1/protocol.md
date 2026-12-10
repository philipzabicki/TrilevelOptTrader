# Protokół: wyjście, stop i ekspozycja ΔE w ocenie B (rl_b_exit_diag_v1)

Zapisany przed policzeniem jakiegokolwiek PnL replayów. Hash tego pliku trafia do `plan.json` i do każdego
wyniku pary. Zmiana protokołu po starcie = nowy run.

## Dane i polityki

- 8 par (luty, kwiecień, maj, czerwiec × seed 37, 38), checkpoint 98 ΔE z pilota ręcznych nagród (`c87154a`), te same
  segmenty, dane, egzekucja `central`, `data_limit_continue`, mtm_v2, rachunek od 100 USDC na segment.
- Ścieżka aktora = zapisane akcje z `b_eval_diag_v1` odtwarzane w slocie 0 (sprawdzane bitowo z zapisanym śladem).
- Development; holdout od 2026-08-01 nie jest czytany. Bez treningów.

## Pozycje i punkty rozgałęzienia

- Pozycja zaczyna się w kroku, w którym element zlecenia otworzył ją z zera albo zrobił rewers (rewers = nowa
  pozycja). Redukcja nie zeruje wieku. Pozycja kończy się w kroku, po którym jest płaska (zamknięcie, SL, TP,
  likwidacja), albo w kroku rewersu.
- Punkt rozgałęzienia: stan przed decyzją aktora w kroku `start + w`, `w ∈ {30, 120, 360}` minut, jeśli pozycja
  nadal istnieje w tym stanie (koniec pozycji ≥ `start + w`). Wszystkie kwalifikujące się pozycje, także zyskowne.
- Horyzonty `h ∈ {60, 240}` kroków decyzyjnych, licząc krok rozgałęzienia. Porównanie equity po kroku
  `k + h − 1` we wszystkich gałęziach (ta sama minuta). Gdy `k + h − 1` wykracza poza segment, replay jest pominięty
  dla tego horyzontu i zliczony jako „koniec odcinka”.

## Gałęzie (z identycznej kopii stanu, `HlEnv.copy_env`)

Po wyjściu żadna gałąź nie otwiera pozycji ponownie: element zlecenia = Noop poza wskazanymi niżej krokami,
dźwignia = bieżąca, reguły silnika, koszty i funding bez zmian.

- **A CLOSE**: w kroku `k` akcja `Close` (reduce-only IOC), SL/TP KEEP; dalej Noop / KEEP. Częściowe wykonanie
  raportowane (wykonane loty < pozycja w chwili przybycia).
- **B FIXED**: Noop / KEEP przez cały horyzont (SL/TP obowiązujące w chwili rozgałęzienia).
- **C ACTOR SL/TP**: Noop; elementy SL i TP z deterministycznego aktora na obserwacji tej gałęzi w każdej minucie
  od `k`. Bez pozycji SL/TP = KEEP.
- **D TIGHTEN ONLY**: jak C, z przełącznikiem silnika `sl_tighten_only` w tym slocie: istniejącego SL nie można
  odsunąć od ceny (long: poziom tylko rośnie, short: tylko maleje) ani anulować. Ustawienie SL bez istniejącego
  stopu i element TP działają jak w C.
- **E REDUCE**: tylko gdy ekspozycja w stanie rozgałęzienia `|pozycja × mark| / equity > 5`. Kandydaci: zlecenia
  przeciwnej strony z katalogu (rozmiary 0,1 / 0,25 / 0,5 / 1,0) przy bieżącej dźwigni, SL/TP KEEP, każdy w osobnej
  kopii. Wybrany kandydat: po wykonaniu pozycja tej samej strony (niezerowa), ekspozycja po wykonaniu ≤ 5,
  największa spośród takich. Ekspozycja po wykonaniu = |pozycja zaraz po zleceniu| × mark na końcu minuty / equity
  na końcu minuty. Brak takiego kandydata = „brak wykonalnej redukcji” (zliczony, bez gałęzi E). `Close` nie jest
  kandydatem E (to gałąź A). Dalej jak B. 5× jest punktem diagnostycznym, bez strojenia.

Dodatkowo zapisywana jest ścieżka faktyczna aktora w tej samej minucie (odniesienie, nie gałąź).

## Hipotetyczne zamknięcie reszty

Po kroku `k + h − 1` stan każdej gałęzi jest kopiowany do slotu roboczego, który w kroku `k + h` wysyła `Close`.
Wartość = equity po tym kroku (wykonanie silnika po opóźnieniu akcji, z opłatą i poślizgiem; minuta `k + h` dla
wszystkich gałęzi). Częściowe wykonania raportowane. Jeśli krok `k + h` wykracza poza segment, wartość brak.

## Miary

- Różnice netto: equity gałęzi X − equity gałęzi Y w tej samej minucie.
- Różnice przed prowizjami: różnica netto + (prowizje X − prowizje Y) w horyzoncie.
- Kontrasty: A−B, C−B, D−C, E−B. Średnia, mediana, liczba dodatnich, liczba replayów i unikalnych pozycji;
  per para, zbiorczo, z lutym s37 i bez niego.

## Kontrole przed użyciem rozgałęzień

- Slot 0 z zapisanymi akcjami = zapisany ślad (equity, prowizje, obrót, pozycja) bitowo.
- Bliźniak B′ (druga kopia z identycznymi akcjami) = B bitowo w każdej minucie, także gdy sąsiednie sloty C/D
  zmieniają SL (izolacja slotów). Test silnika
  `sl_tighten_only_blocks_loosening_and_cancel_and_leaves_a_clone_untouched`.

## Zdarzenie 6 lutego (luty s37)

Pozycja z największą stratą w lutym s37 rozpoczęta 2026-02-06. Oś czasu: wejście, każda zmiana SL oddalająca stop
(poziom przed i po), kierunek, ekspozycja, cena, wyjście. Dodatkowe gałęzie tylko dla tej pozycji (raportowane
osobno, poza agregatami): punkt `w = 1` (zaraz po wejściu: B = pierwotny stop) oraz dla wszystkich jej punktów
horyzont „do faktycznego wyjścia” (minuta wyjścia pozycji na ścieżce aktora).

## Pełna ocena B z TIGHTEN ONLY

Ta sama ocena B (trace jak `handmade_reward.eval_segment`) z jedną zmianą: `sl_tighten_only` włączone w slocie
aktora od początku segmentu. Aktor podejmuje wszystkie pozostałe decyzje na stanie własnego rachunku. Porównanie
z zapisanym B: PnL netto, log-wzrost (wynik bloku ‰/dzień oraz Σ ln(E_koniec / E_start) po segmentach), maksymalne
obsunięcie, obrót, liczba zablokowanych zmian SL.
