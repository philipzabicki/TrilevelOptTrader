# Poprawka 1 do protokołu rl_b_exit_diag_v1 (zdarzenie 6 lutego)

Zapisana po pierwszym przebiegu, przed raportem. Dotyczy wyłącznie dodatkowych gałęzi zdarzenia 6 lutego,
które są poza agregatami protokołu. Punkty 30/120/360, horyzonty 60/240, gałęzie A–E i pełna ocena B się nie zmieniają.

Błąd protokołu: „pozycja z największą stratą rozpoczęta 2026-02-06” nie wskazuje pozycji odpowiedzialnej za stratę
6 lutego. Ta pozycja (short −576 lotów, dźwignia 20×) otwarta jest rewersem 5 lutego o 14:52, a zamknięta przez SL
6 lutego o 17:27. Pierwsza definicja wybrała long 40× otwarty 6 lutego o 20:40.

Nowa definicja: pozycja z najbardziej ujemnym PnL netto narosłym w ciągu doby 2026-02-06 (UTC), niezależnie
od dnia otwarcia. Dodatkowe punkty, raportowane osobno:
- `w = 1` (zaraz po wejściu: B = pierwotny stop);
- stan przed decyzją w minucie najwyższego equity tej pozycji (punkt „wcześniejszego wyjścia na szczycie”,
  wybrany ex post, czyli górna granica korzyści z wcześniejszego zamknięcia, a nie reguła).

Wszystkie punkty tej pozycji mają horyzont „do faktycznego wyjścia”. Wyniki pierwszego przebiegu feb_s37 zostają
w `pairs_v0/feb_s37`. Wyniki punktów protokołu w nowym przebiegu muszą być z nimi bitowo równe.
