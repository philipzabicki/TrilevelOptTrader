# Kontrole metryki zestawów v3 (development)

Wygenerowano z `data/results/featgen/v3_controls_<oracle>.json` (`featgen/controls3.py`) na commicie `bb64ee5`. Metryka `setgain-3.0/adv-sq-minute-1.0/ref-hgb-3.0/corr-hist-3.0`, etap 0 (X = BASE + kontekst C), F0 z cache referencji. Testy jednostkowe: `tests/test_featgen_v3.py` (dane syntetyczne) i `tests/test_featgen_v3_search.py` (dane development).

## Oracle f4_h0

| Schemat | R → C → V | minut C / V | L(F=0) V | L(F0) V | L kontrola V | podziały D_X | top 1% minut w L kontroli |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ranking1 | [0, 1] → 2 → 3 | 108650 / 110077 | 14.0779 | 1.65102 | 1.58167 | 52 | 0.0818 |
| ranking2 | [0, 1, 2] → 3 → 4 | 108661 / 110076 | 14.3901 | 1.71827 | 1.69191 | 56 | 0.0749 |
| confirm | [0, 1, 2, 3] → 4 → 5 | 108660 / 109714 | 14.8616 | 1.94724 | 1.90069 | 55 | 0.148 |

| Kontrola | Wynik |
| --- | --- |
| znana nowa zależność x = r + k·sd·szum, k = 0.5, 1, 2, 4, 8, 16, 32 | 0.1721, 0.06506, 0.01214, -0.001305, 0, 0, 0; malejąca: False |
| dokładna kopia każdej kolumny X (18) | wszystkie score = 0: True (usunięte przez deduplikację kodów) |
| zestaw {kopia, 2x + 3, sześcian} każdej kolumny X | score = 0 dla 17/18; `time_of_day_sin`: -2.913e-07 (pozostawione kolumny {'ranking1': 1, 'ranking2': 1}) |
| grupa 5 redundantnych wersji vs jedna | 0.00396 vs -0.0008556 |
| szum iid, 1 kolumna | n 30, udział > 0 0.00, mediana 0, q90 0, max 0 |
| szum iid, zestaw 28 kolumn | n 8, udział > 0 0.00, mediana 0, q90 0, max 0 |
| błądzenie losowe, 1 kolumna | n 15, udział > 0 0.07, mediana -0.003244, q90 -0.001807, max 0.00155 |
| błądzenie losowe, zestaw 28 kolumn | n 6, udział > 0 0.00, mediana -0.007344, q90 -0.004672, max -0.00417 |
| cały BASE przesunięty kołowo (zestaw) | n 6, udział > 0 0.17, mediana -0.004069, q90 0.000429, max 0.001331 |
| zależność odwracana przez stronę referencji (kontekst C) | bez odwrócenia 0.01207, z odwróceniem 0.01193 (kontekst: strona referencji long, udział 0.51) |
| XOR: wzorzec [r>0] / v sama / para (u, v) | 0.2225 / 0 / 0 |
| powtórzenie i liczba wątków | identyczne: True |

Czas kontroli: 28 s.

## Interpretacja

- Dokładne kopie X mają score dokładnie 0: identyczne kody binów (z maską braków) są usuwane z obliczeń, a przy remisach wygrywa X (stała kolejność kolumn). Przekształcenie rosnące daje te same kody, chyba że zaokrąglenie zmiennoprzecinkowe scala różne wartości. Przykład: `time_of_day_sin` ma 1280 różnych wartości, m.in. sin(a) i sin(π − a) różniące się o 1 ulp. Po 2x + 3 zostaje 1141 różnych wartości, po sześcianie 1229, więc kody różnią się w kilkuset minutach (sprawdzone na wierszach etapu). Taka kopia jest naprawdę zgrubniejsza i jest oceniana; jej wynik jest pomijalny (rzędu 1e-7) i podany w tabeli.
- Znana zależność: score maleje wraz z szumem tak długo, jak korekta korzysta z Z. Przy dużym szumie korekta przestaje używać Z (score dokładnie 0) albo dopasowuje go na C i lekko traci na V (wynik ujemny). Dlatego ścisła flaga monotoniczności może być fałszywa przy wartościach bliskich zera.
- Szum iid i błądzenia losowe, także w zestawach 28 kolumn, pokazują, ile score daje sama selekcja podziałów przy tej klasie korekt. To tło dla pojedynczej oceny; wybór maksimum ze 128 konfiguracji kalibruje dopiero kontrola całego wyszukiwania (raport pilota §4).
- XOR: wynik pary w stosunku do wzorca mierzy ograniczenie płytkich, zachłannych drzew. Nie jest to test zaliczony z definicji.

