# Eksperyment z pomiarem informacji warunkowej
Samodzielna reprodukcja prób opisanych w rozmowie. Python 3, NumPy i SciPy. Z rozpakowanego katalogu uruchom kolejno:
    
    python pierwsza_wersja.py
    python proba_repo.py
    python proba_graniczna.py

Skrypty wypisują mediany po trzech ziarnach. Trzy liczby w każdym wierszu to surowa ocena, ocena po trzech przesunięciach i czas w sekundach. Dla porównywalności czasu ustaw OPENBLAS_NUM_THREADS=2 przed startem procesu. Czas per przypadek może zawierać przygotowanie dla nowego targetu; wstępne utworzenie macierzy X i odczyt danych nie są w tym zegarze. Nie porównuj czasów jak pełnego benchmarku kampanii.

Funkcje generujące syntetyczne dane pochodzą z philipzabicki/TrilevelOptTrader, commit ac30b7187319df02b00f78ce737538c833396e8d, src/trilevel_v1/featgen/mcmp_synth.py oraz generator ziarna z mcmp.py. Prototyp uruchamia własny, krótszy protokół na podzbiorze tych konstrukcji. Jedna walidacja przy zmianie reżimu, 4608 wcześniejszych obserwacji do znalezienia kierunku, 4608 do oszacowania dwóch średnich i 2048 do oceny. BASE ma 150 kolumn. W kontroli xor kolumna x1 jest dostępna w wartości ciągłej, a wybór znaku odbywa się przez medianę treningową. Seedy 37, 38 i 39. proba_graniczna.py używa własnych danych i seedów 137–139, w szczególności złożenia dwóch lub trzech znaków istniejących kolumn. Kontrole nie ustalają jakości na danych rynkowych.

Metoda uczy na wcześniejszej próbie jedną regułę r o wartościach +1/-1, spośród prostych efektów nowego bloku i jego interakcji parami w Z oraz z X. Dla klasy c tworzy t_c = a_c r przy |a_c| <= 0.8. Dwie średnie warunkowe to m(X) = E[q|X] oraz h(X) = E[t|X]. Na późniejszym bloku oblicza średnią sumy po klasach q log(1+t) - m t - (q-m) h. Wzór wynika z wariacyjnej granicy KL Nguyen–Wainwright–Jordan; przy oszacowanych średnich wynik może przekroczyć prawdziwą informację, także wtedy, gdy wynosi ona zero. Wersja po poprawce uwzględnia jednowymiarową rekonstrukcję reguły i zmniejsza jej amplitudę zależnie od błędu przewidywania z BASE. Trzy przesunięcia to diagnostyka dopasowania w czasie wliczona do końcowego score.

Kod jest prototypem badawczym. Obejmuje kompletne tablice syntetyczne, inne ścieżki (braki generatorów, portfele konfiguracji, dopasowanie do rynkowych rozkładów i pomiar pełnego czasu) wymagają oddzielnej weryfikacji.
