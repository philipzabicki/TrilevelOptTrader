# Ponowny test MLP triala 39 dla t221 i t68 (rl_mlp_oracle_v2)

Polecenie użytkownika z 2026-11-28 i odpowiedzi z tego dnia (reguła przycinania, modele kalibracji). Gałąź `study/mlp-oracle-v2`, worktree `TrilevelOptTrader-mlp2`, bez push i merge. Config `configs/rl_mlp_oracle_v2.json` oddziela decyzje użytkownika od szczegółów technicznych zapisanych przed pierwszym treningiem. Kod: `src/trilevel_v1/rl/mlp_oracle2.py`, raport: `mlp_oracle2_report.py`, launcher: `scripts/run_rl_mlp_oracle2.ps1`, testy: `tests/test_rl_mlp_oracle2.py`. Dane: `D:\Cloud\filips19\github\TrilevelOptTrader-mlp2\data\rl\runs\mlp_oracle_v2`.

**Zastrzeżenie (jak w v1).** Cechy t221 i t68 wybrano w v4 na wierszach do 2026-06-02, z użyciem etykiet. Etykiety pochodzą ze ścieżek Oracle'a na całym developmencie i mogą zależeć od cen do 2026-08-01. Kwiecień i maj–lipiec nie są więc niezależną walidacją. Holdoutu od 2026-08-01 nie czytano.

## Odpowiedzi

1. **Czy osobne modele poprawiły imitację względem wspólnych warstw? Nie w sposób spójny.**
   - **t221.** Głowica wspólnego modelu była lepsza od osobnego MLP w każdym miesiącu. Wynik 50/50 wspólny − osobny: maj −0.0705, czerwiec −0.0188, lipiec −0.0290, średnio −0.0394.
   - **t68.** Wynik zależy od miesiąca: osobny MLP wygrał w maju (+0.0337) i lipcu (+0.0136), a wspólny w czerwcu (−0.0393). Średnio osobny jest lepszy o 0.0026, czyli praktycznie bez różnicy.
   - Każda komórka to jeden trening na seedzie 37. Rozrzutu między seedami w tym study nie mierzono.
2. **Czy któryś model pobił stały rozkład? Średnio tylko osobny MLP t68, i nie w każdym miesiącu.**
   - **Osobny t68:** poprawa nad własnym stałym rozkładem +0.0663 w maju, +0.0298 w czerwcu, −0.0169 w lipcu, średnio +0.0264.
   - **Osobny t221:** −0.0085, +0.0272, −0.0384, średnio −0.0065, czyli przegrywa ze stałym rozkładem.
   - **Lipiec:** oba osobne modele przegrywają ze stałym rozkładem.
   - **Fakt poza regułą wyboru:** głowica t221 wspólnego modelu pokonała stały rozkład w maju i czerwcu, a w lipcu przegrała o 0.0093.
   - **PnL:** po kosztach każdy model traci w każdym miesiącu od −4 426 do −6 821 USDC na rachunku 10 000 USDC. Opłaty wynoszą 4 557–6 231 USDC przy 673–1 123 transakcjach miesięcznie. Stała pozycja LONG z argmax stałego rozkładu dała −381.92, −2 088.96 i +618.74 USDC.
   - **Kwiecień (dobór receptury):** wybrana receptura pobiła stały rozkład u obu Oracle'i: t221 0.6931 wobec 0.7219, t68 0.6678 wobec 0.7357.
3. **Który Oracle przechodzi dalej? t68.** Ma największą średnią poprawę osobnego MLP nad własnym stałym rozkładem w maju–lipcu: +0.0264 wobec −0.0065 dla t221. W lipcu t68 też przegrywa ze stałym rozkładem (−0.0169), a t221 przegrywa średnio.
   - Następne study ma używać jednej głowicy i pełnego q t68.
   - Holdout od 2026-08-01 pozostaje do oceny zamrożonego modelu końcowego. W tym study go nie czytano.

**Receptura.** Wybrano batch 256, lr 1e-4, liniową rozgrzewkę przez 5% kroków pierwszej epoki i przycinanie gradientu przy normie 12.9176. Trening trwa 1 epokę. Średnia kwietniowa wynosi 0.6804 wobec 0.7288 stałego rozkładu. Ten sam wariant bez przycinania dał 0.6817. W tym wariancie przycięto 0.67% kroków dla t221 i 1.21% dla t68.
- **Skoki normy.** Każda receptura z batchem 256 miała skoki normy powyżej 10× mediany. Zgodnie z regułą powtórzono ją z przycinaniem. Skoki pochodzą z batchy z rzadkimi wierszami „wokół zmian”, które przy wadze N/(2n) ważą około 100× więcej. NaN ani inf nie wystąpiły.
- **Tempo uczenia.** Przy tempie triala 39 wynik po 2 epokach był gorszy niż po 1 epoce. Przy 1e-4 i batchu 1024 wynik poprawiał się aż do końca 2 epok (0.6924 i 0.6946), ale pozostał gorszy od wybranego.

**Kalibracja (nowe modele sprzed czerwca, nie stary trial 39; jego checkpoint nie istnieje).**
- **Pytanie, czy predykcje wnoszą informację ponad stały rozkład.** Na lipcu potwierdza to tylko mieszanka osobnego MLP t68 ze stałym rozkładem (udział stałego 0.216). Jej wynik 0.7840 jest lepszy od stałego rozkładu (0.7996) i od surowej predykcji (0.8167).
- **Temperatura dla t221.** Dopasowana na czerwcu temperatura wyostrza predykcje (T = 0.37 dla osobnego MLP, 0.51 dla wspólnego). Na czerwcu daje to poprawę, ale w lipcu wynik się pogarsza: 0.7911 → 1.0718 (osobny), 0.7792 → 0.9138 (wspólny).
- **Mieszanka dla t221.** Na czerwcu dostała udział 0, więc nic nie zmienia. Surowa predykcja wspólnego modelu t221 (0.7792) jest w lipcu lepsza od stałego rozkładu (0.7880). Osobny MLP t221 (0.7911) jest od niego gorszy.
- **Argmax.** Dodatnia temperatura zachowała argmax we wszystkich 44 640 lipcowych i wszystkich czerwcowych minutach.

## 1. Dane, wiersze i funkcja straty

- **Usunięty filtr pochodzenia świec.** W v1 wiersz odpadał, gdy wśród wierszy t−119…t była minuta odtworzona (`Data.__init__` w `mlp_oracle.py`). Teraz kwalifikuje się 671831 wierszy (v1: 663589), w tym 8242 przywróconych. Wykluczenia mają tylko dwie przyczyny. Wiersze 0–43199 nie mają wsparcia etykiety, które zaczyna się 2025-04-21 10:48. Wiersz 715031 nie ma etykiety t + 1 w developmencie. Development ma 333 minut odtworzonych, z czego 315 w wierszach kwalifikujących się.
- **Tabela wejściowa nie zawiera filtra.** `features2` obejmuje każdą minutę developmentu, a flaga `synthetic` służy tylko diagnostyce. Wiersze odtworzone po rozgrzewce mają 0 wartości nieskończonych. Wiersze kwalifikujące się mają łącznie 5574 komórek NaN, wszystkie w 24 kolumnach RP `*_center_dist`. Oznaczają one brak poziomu wsparcia lub oporu w definicji cechy. Jak w v1 uzupełnia je mediana ze skalera bloku, a wiersze nie są wykluczane. 354 cechy zachowują te same definicje i wersję (sha256 `1147e674ac7dd3ba…`).
- **Targety.** Użyto zweryfikowanych pełnych targetów z v1. Każdy nauczyciel ma własną ścieżkę na całym developmencie, a q ma kolejność FLAT, LONG, SHORT. Pliki są czytane tylko do odczytu z `D:\Cloud\filips19\github\TrilevelOptTrader-mlp\data\rl\runs\mlp_oracle_v1\targets`, z kontrolą sha256 względem manifestów. Wiersz t niesie cechy domkniętej świecy t, a etykieta opisuje pozycję po otwarciu t + 1.
- **Strata 50/50.** Dla każdego Oracle'a strata to 0.5 · średnie CE na minutach etykiet w oknach ±5 od zmian jego twardej ścieżki (okna liczone raz) plus 0.5 · średnie CE na pozostałych minutach. W treningu wiersz z grupy o liczebności n ma wagę N/(2n). N to cały zbiór treningowy bloku i nauczyciela. Strata batcha to średnia ważonych CE. Test `test_weighted_batches_equal_direct_5050` potwierdza, że suma po batchach (256 i 1024, losowa permutacja) równa się bezpośredniej średniej dwóch grup.

| blok | trening | walidacja | t221 trening wokół / poza | t221 walidacja wokół / poza | t68 trening wokół / poza | t68 walidacja wokół / poza |
|---|---|---|---|---|---|---|
| 2026-04 | 496151 | 43200 | 2134 / 494017 | 198 / 43002 | 1716 / 494435 | 154 / 43046 |
| 2026-05 | 539351 | 44640 | 2332 / 537019 | 121 / 44519 | 1870 / 537481 | 99 / 44541 |
| 2026-06 | 583991 | 43200 | 2453 / 581538 | 286 / 42914 | 1969 / 582022 | 242 / 42958 |
| 2026-07 | 627191 | 44640 | 2739 / 624452 | 165 / 44475 | 2211 / 624980 | 143 / 44497 |

## 2. Dobór receptury (kwiecień, trial 39, seed 37)

Architektura triala 39 (`85869bd744124177`): 3 × 26, relu/silu/relu, historia 10 min, dropout 0.24520964400908982, weight decay 0.006174992144406629, lr triala 0.00047417761904623425. Trening obejmuje etykiety sprzed 2026-04-01, a ocena kwiecień. Użyto dwóch osobnych MLP z jedną głowicą i AdamW. Odniesieniem jest stały rozkład: q ważone 50/50 na treningu bloku kwietniowego. Jego wynik w kwietniu to t221 0.7219 (wokół 0.7309, poza 0.7128), t68 0.7357 (wokół 0.7399, poza 0.7314), średnio 0.7288.

**Przycinanie (reguła użytkownika z 2026-11-28).** Każda receptura zaczyna bez przycinania i zapisuje normę gradientu przed aktualizacją wag. Gdy w którymkolwiek MLP pojawi się krok z normą powyżej 10× mediany norm tego przebiegu, obie konfiguracje są powtarzane z przycinaniem i tym samym seedem. Próg to większe z dwóch p99. Żaden przebieg nie miał NaN ani inf.

| receptura bez przycinania | kroki > 10× mediany t221 / t68 | p99 t221 / t68 | wspólny próg |
|---|---|---|---|
| b256_lr0.0001_constant_noclip | 30 / 56 | 10.917 / 12.506 | 12.5065 |
| b256_lr0.0001_warmup_noclip | 26 / 59 | 10.917 / 12.918 | 12.9176 |
| b256_lr0.000474178_constant_noclip | 37 / 89 | 11.314 / 12.804 | 12.8040 |
| b256_lr0.000474178_warmup_noclip | 40 / 102 | 11.576 / 12.416 | 12.4161 |
| b1024_lr0.0001_constant_noclip | 0 / 0 | — | bez powtórki |
| b1024_lr0.0001_warmup_noclip | 0 / 0 | — | bez powtórki |
| b1024_lr0.000474178_constant_noclip | 0 / 0 | — | bez powtórki |
| b1024_lr0.000474178_warmup_noclip | 0 / 2 | 4.552 / 6.581 | 6.5808 |

Wynik to kwietniowe CE 50/50 (mniej = lepiej). Normy obejmują cały przebieg 2 epok. Czas to trening do punktu kontrolnego, bez ewaluacji. Strzałka oznacza wybór.

| receptura | epoki | aktual. | średnia | t221 | t221 wokół / poza | t68 | t68 wokół / poza | czas s t221 / t68 | norma med / p99 / max t221 | t68 | % kroków przyciętych t221 / t68 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| b256_lr0.0001_constant_noclip | 0.25 | 485 | 0.8603 | 0.8558 | 0.7966 / 0.9151 | 0.8649 | 0.8198 / 0.9099 | 1.1 / 0.9 | 1.19 / 10.92 / 40.5 | 1.09 / 12.51 / 54.9 | 0.00 / 0.00 |
| b256_lr0.0001_constant_noclip | 0.5 | 970 | 0.7385 | 0.7307 | 0.7319 / 0.7295 | 0.7462 | 0.7545 / 0.7379 | 2.0 / 1.9 | 1.19 / 10.92 / 40.5 | 1.09 / 12.51 / 54.9 | 0.00 / 0.00 |
| b256_lr0.0001_constant_noclip | 1 | 1939 | 0.6861 | 0.6884 | 0.7036 / 0.6732 | 0.6837 | 0.7054 / 0.6620 | 3.9 / 3.5 | 1.19 / 10.92 / 40.5 | 1.09 / 12.51 / 54.9 | 0.00 / 0.00 |
| b256_lr0.0001_constant_noclip | 2 | 3878 | 0.6854 | 0.7045 | 0.6968 / 0.7122 | 0.6662 | 0.6818 / 0.6506 | 7.5 / 7.1 | 1.19 / 10.92 / 40.5 | 1.09 / 12.51 / 54.9 | 0.00 / 0.00 |
| b256_lr0.0001_constant_clip12.5065 | 0.25 | 485 | 0.8562 | 0.8556 | 0.8016 / 0.9097 | 0.8568 | 0.8140 / 0.8997 | 1.1 / 1.0 | 1.22 / 11.79 / 43.0 | 1.07 / 13.21 / 36.2 | 0.75 / 1.21 |
| b256_lr0.0001_constant_clip12.5065 | 0.5 | 970 | 0.7318 | 0.7265 | 0.7325 / 0.7205 | 0.7371 | 0.7425 / 0.7317 | 2.2 / 2.1 | 1.22 / 11.79 / 43.0 | 1.07 / 13.21 / 36.2 | 0.75 / 1.21 |
| b256_lr0.0001_constant_clip12.5065 | 1 | 1939 | 0.6829 | 0.6897 | 0.7049 / 0.6745 | 0.6760 | 0.6966 / 0.6555 | 4.3 / 4.1 | 1.22 / 11.79 / 43.0 | 1.07 / 13.21 / 36.2 | 0.75 / 1.21 |
| b256_lr0.0001_constant_clip12.5065 | 2 | 3878 | 0.6887 | 0.7102 | 0.6997 / 0.7207 | 0.6672 | 0.6794 / 0.6549 | 8.4 / 8.6 | 1.22 / 11.79 / 43.0 | 1.07 / 13.21 / 36.2 | 0.75 / 1.21 |
| b256_lr0.0001_warmup_noclip | 0.25 | 485 | 0.8757 | 0.8610 | 0.8099 / 0.9121 | 0.8904 | 0.8423 / 0.9385 | 0.9 / 0.9 | 1.22 / 10.92 / 27.3 | 1.08 / 12.92 / 38.0 | 0.00 / 0.00 |
| b256_lr0.0001_warmup_noclip | 0.5 | 970 | 0.7406 | 0.7342 | 0.7347 / 0.7337 | 0.7471 | 0.7414 / 0.7527 | 1.8 / 1.8 | 1.22 / 10.92 / 27.3 | 1.08 / 12.92 / 38.0 | 0.00 / 0.00 |
| b256_lr0.0001_warmup_noclip | 1 | 1939 | 0.6817 | 0.6933 | 0.7035 / 0.6830 | 0.6702 | 0.6920 / 0.6484 | 3.6 / 3.6 | 1.22 / 10.92 / 27.3 | 1.08 / 12.92 / 38.0 | 0.00 / 0.00 |
| b256_lr0.0001_warmup_noclip | 2 | 3878 | 0.6954 | 0.7210 | 0.6976 / 0.7444 | 0.6699 | 0.6896 / 0.6501 | 7.0 / 7.1 | 1.22 / 10.92 / 27.3 | 1.08 / 12.92 / 38.0 | 0.00 / 0.00 |
| b256_lr0.0001_warmup_clip12.9176 | 0.25 | 485 | 0.8754 | 0.8644 | 0.8161 / 0.9127 | 0.8864 | 0.8468 / 0.9259 | 1.1 / 1.2 | 1.21 / 11.22 / 31.1 | 1.08 / 13.99 / 38.8 | 0.67 / 1.21 |
| b256_lr0.0001_warmup_clip12.9176 | 0.5 | 970 | 0.7424 | 0.7347 | 0.7430 / 0.7264 | 0.7500 | 0.7501 / 0.7500 | 2.1 / 2.4 | 1.21 / 11.22 / 31.1 | 1.08 / 13.99 / 38.8 | 0.67 / 1.21 |
| b256_lr0.0001_warmup_clip12.9176 **←** | 1 | 1939 | 0.6804 | 0.6931 | 0.6994 / 0.6868 | 0.6678 | 0.6883 / 0.6472 | 4.1 / 4.7 | 1.21 / 11.22 / 31.1 | 1.08 / 13.99 / 38.8 | 0.67 / 1.21 |
| b256_lr0.0001_warmup_clip12.9176 | 2 | 3878 | 0.6918 | 0.7135 | 0.6904 / 0.7365 | 0.6701 | 0.6846 / 0.6557 | 7.9 / 8.7 | 1.21 / 11.22 / 31.1 | 1.08 / 13.99 / 38.8 | 0.67 / 1.21 |
| b256_lr0.000474178_constant_noclip | 0.25 | 485 | 0.7155 | 0.7068 | 0.7306 / 0.6829 | 0.7242 | 0.7430 / 0.7054 | 0.9 / 0.9 | 1.16 / 11.31 / 47.4 | 0.96 / 12.80 / 44.1 | 0.00 / 0.00 |
| b256_lr0.000474178_constant_noclip | 0.5 | 970 | 0.6958 | 0.6942 | 0.7174 / 0.6709 | 0.6973 | 0.7123 / 0.6824 | 1.8 / 1.8 | 1.16 / 11.31 / 47.4 | 0.96 / 12.80 / 44.1 | 0.00 / 0.00 |
| b256_lr0.000474178_constant_noclip | 1 | 1939 | 0.6862 | 0.7156 | 0.6862 / 0.7451 | 0.6568 | 0.6955 / 0.6182 | 3.4 / 3.6 | 1.16 / 11.31 / 47.4 | 0.96 / 12.80 / 44.1 | 0.00 / 0.00 |
| b256_lr0.000474178_constant_noclip | 2 | 3878 | 0.7434 | 0.8100 | 0.6990 / 0.9209 | 0.6769 | 0.6899 / 0.6639 | 6.9 / 7.1 | 1.16 / 11.31 / 47.4 | 0.96 / 12.80 / 44.1 | 0.00 / 0.00 |
| b256_lr0.000474178_constant_clip12.804 | 0.25 | 485 | 0.7172 | 0.6989 | 0.7165 / 0.6813 | 0.7356 | 0.7794 / 0.6917 | 1.1 / 1.1 | 1.11 / 10.35 / 48.2 | 0.88 / 12.57 / 38.6 | 0.52 / 0.95 |
| b256_lr0.000474178_constant_clip12.804 | 0.5 | 970 | 0.6948 | 0.6857 | 0.7000 / 0.6714 | 0.7039 | 0.7231 / 0.6847 | 2.1 / 2.1 | 1.11 / 10.35 / 48.2 | 0.88 / 12.57 / 38.6 | 0.52 / 0.95 |
| b256_lr0.000474178_constant_clip12.804 | 1 | 1939 | 0.6896 | 0.7086 | 0.6924 / 0.7248 | 0.6706 | 0.6778 / 0.6633 | 4.0 / 4.0 | 1.11 / 10.35 / 48.2 | 0.88 / 12.57 / 38.6 | 0.52 / 0.95 |
| b256_lr0.000474178_constant_clip12.804 | 2 | 3878 | 0.7507 | 0.7725 | 0.6988 / 0.8463 | 0.7289 | 0.6918 / 0.7659 | 8.2 / 7.9 | 1.11 / 10.35 / 48.2 | 0.88 / 12.57 / 38.6 | 0.52 / 0.95 |
| b256_lr0.000474178_warmup_noclip | 0.25 | 485 | 0.7081 | 0.7081 | 0.7169 / 0.6993 | 0.7081 | 0.7168 / 0.6995 | 1.0 / 0.9 | 1.15 / 11.58 / 28.2 | 0.93 / 12.42 / 39.2 | 0.00 / 0.00 |
| b256_lr0.000474178_warmup_noclip | 0.5 | 970 | 0.7036 | 0.6844 | 0.6971 / 0.6717 | 0.7228 | 0.7359 / 0.7096 | 1.9 / 1.9 | 1.15 / 11.58 / 28.2 | 0.93 / 12.42 / 39.2 | 0.00 / 0.00 |
| b256_lr0.000474178_warmup_noclip | 1 | 1939 | 0.7037 | 0.7440 | 0.6789 / 0.8091 | 0.6634 | 0.6891 / 0.6377 | 3.8 / 3.6 | 1.15 / 11.58 / 28.2 | 0.93 / 12.42 / 39.2 | 0.00 / 0.00 |
| b256_lr0.000474178_warmup_noclip | 2 | 3878 | 0.7365 | 0.7660 | 0.6764 / 0.8555 | 0.7070 | 0.7066 / 0.7074 | 7.6 / 7.0 | 1.15 / 11.58 / 28.2 | 0.93 / 12.42 / 39.2 | 0.00 / 0.00 |
| b256_lr0.000474178_warmup_clip12.4161 | 0.25 | 485 | 0.7031 | 0.6959 | 0.7074 / 0.6844 | 0.7102 | 0.7291 / 0.6914 | 1.0 / 1.2 | 1.12 / 10.81 / 45.8 | 0.95 / 13.62 / 50.7 | 0.59 / 1.29 |
| b256_lr0.000474178_warmup_clip12.4161 | 0.5 | 970 | 0.7014 | 0.6935 | 0.6981 / 0.6888 | 0.7094 | 0.7255 / 0.6932 | 2.1 / 2.2 | 1.12 / 10.81 / 45.8 | 0.95 / 13.62 / 50.7 | 0.59 / 1.29 |
| b256_lr0.000474178_warmup_clip12.4161 | 1 | 1939 | 0.7084 | 0.7352 | 0.6713 / 0.7992 | 0.6815 | 0.6673 / 0.6957 | 4.1 / 4.1 | 1.12 / 10.81 / 45.8 | 0.95 / 13.62 / 50.7 | 0.59 / 1.29 |
| b256_lr0.000474178_warmup_clip12.4161 | 2 | 3878 | 0.7504 | 0.8221 | 0.6900 / 0.9543 | 0.6786 | 0.6545 / 0.7028 | 8.4 / 8.1 | 1.12 / 10.81 / 45.8 | 0.95 / 13.62 / 50.7 | 0.59 / 1.29 |
| b1024_lr0.0001_constant_noclip | 0.25 | 121 | 1.0060 | 1.0093 | 0.9542 / 1.0643 | 1.0027 | 0.9506 / 1.0547 | 0.3 / 0.3 | 1.21 / 4.22 / 10.9 | 1.33 / 6.26 / 11.9 | 0.00 / 0.00 |
| b1024_lr0.0001_constant_noclip | 0.5 | 242 | 0.8942 | 0.8971 | 0.8380 / 0.9562 | 0.8914 | 0.8363 / 0.9464 | 0.6 / 0.6 | 1.21 / 4.22 / 10.9 | 1.33 / 6.26 / 11.9 | 0.00 / 0.00 |
| b1024_lr0.0001_constant_noclip | 1 | 485 | 0.7452 | 0.7457 | 0.7363 / 0.7550 | 0.7447 | 0.7325 / 0.7569 | 1.1 / 1.0 | 1.21 / 4.22 / 10.9 | 1.33 / 6.26 / 11.9 | 0.00 / 0.00 |
| b1024_lr0.0001_constant_noclip | 2 | 970 | 0.6946 | 0.6927 | 0.6969 / 0.6885 | 0.6966 | 0.6945 / 0.6987 | 2.0 / 2.0 | 1.21 / 4.22 / 10.9 | 1.33 / 6.26 / 11.9 | 0.00 / 0.00 |
| b1024_lr0.0001_warmup_noclip | 0.25 | 121 | 1.0230 | 1.0200 | 0.9662 / 1.0738 | 1.0260 | 0.9868 / 1.0651 | 0.3 / 0.3 | 1.21 / 4.76 / 9.2 | 1.32 / 5.72 / 10.4 | 0.00 / 0.00 |
| b1024_lr0.0001_warmup_noclip | 0.5 | 242 | 0.9052 | 0.9024 | 0.8466 / 0.9582 | 0.9080 | 0.8513 / 0.9647 | 0.6 / 0.6 | 1.21 / 4.76 / 9.2 | 1.32 / 5.72 / 10.4 | 0.00 / 0.00 |
| b1024_lr0.0001_warmup_noclip | 1 | 485 | 0.7457 | 0.7423 | 0.7367 / 0.7478 | 0.7491 | 0.7374 / 0.7608 | 1.1 / 1.0 | 1.21 / 4.76 / 9.2 | 1.32 / 5.72 / 10.4 | 0.00 / 0.00 |
| b1024_lr0.0001_warmup_noclip | 2 | 970 | 0.6924 | 0.6944 | 0.7045 / 0.6843 | 0.6905 | 0.6969 / 0.6841 | 2.0 / 2.0 | 1.21 / 4.76 / 9.2 | 1.32 / 5.72 / 10.4 | 0.00 / 0.00 |
| b1024_lr0.000474178_constant_noclip | 0.25 | 121 | 0.7372 | 0.7359 | 0.7442 / 0.7277 | 0.7385 | 0.7348 / 0.7422 | 0.3 / 0.3 | 1.01 / 3.89 / 5.7 | 1.10 / 5.39 / 8.4 | 0.00 / 0.00 |
| b1024_lr0.000474178_constant_noclip | 0.5 | 242 | 0.7077 | 0.7122 | 0.7120 / 0.7125 | 0.7032 | 0.7160 / 0.6905 | 0.6 / 0.5 | 1.01 / 3.89 / 5.7 | 1.10 / 5.39 / 8.4 | 0.00 / 0.00 |
| b1024_lr0.000474178_constant_noclip | 1 | 485 | 0.6904 | 0.7095 | 0.6916 / 0.7274 | 0.6713 | 0.7046 / 0.6380 | 1.0 / 1.0 | 1.01 / 3.89 / 5.7 | 1.10 / 5.39 / 8.4 | 0.00 / 0.00 |
| b1024_lr0.000474178_constant_noclip | 2 | 970 | 0.7338 | 0.7750 | 0.6935 / 0.8564 | 0.6926 | 0.6982 / 0.6871 | 1.9 / 1.8 | 1.01 / 3.89 / 5.7 | 1.10 / 5.39 / 8.4 | 0.00 / 0.00 |
| b1024_lr0.000474178_warmup_noclip | 0.25 | 121 | 0.7672 | 0.7552 | 0.7381 / 0.7722 | 0.7792 | 0.7613 / 0.7971 | 0.3 / 0.3 | 1.00 / 4.55 / 9.3 | 1.11 / 6.58 / 17.5 | 0.00 / 0.00 |
| b1024_lr0.000474178_warmup_noclip | 0.5 | 242 | 0.7085 | 0.7033 | 0.7267 / 0.6799 | 0.7138 | 0.7366 / 0.6911 | 0.5 / 0.6 | 1.00 / 4.55 / 9.3 | 1.11 / 6.58 / 17.5 | 0.00 / 0.00 |
| b1024_lr0.000474178_warmup_noclip | 1 | 485 | 0.6829 | 0.6978 | 0.7000 / 0.6956 | 0.6681 | 0.6952 / 0.6410 | 1.0 / 1.1 | 1.00 / 4.55 / 9.3 | 1.11 / 6.58 / 17.5 | 0.00 / 0.00 |
| b1024_lr0.000474178_warmup_noclip | 2 | 970 | 0.6998 | 0.7363 | 0.6777 / 0.7948 | 0.6633 | 0.6797 / 0.6470 | 1.9 / 2.1 | 1.00 / 4.55 / 9.3 | 1.11 / 6.58 / 17.5 | 0.00 / 0.00 |
| b1024_lr0.000474178_warmup_clip6.58081 | 0.25 | 121 | 0.7615 | 0.7508 | 0.7360 / 0.7657 | 0.7721 | 0.7587 / 0.7855 | 0.3 / 0.3 | 1.02 / 4.54 / 9.3 | 1.09 / 5.37 / 11.4 | 0.41 / 0.62 |
| b1024_lr0.000474178_warmup_clip6.58081 | 0.5 | 242 | 0.7026 | 0.7152 | 0.7359 / 0.6946 | 0.6899 | 0.7059 / 0.6739 | 0.6 / 0.6 | 1.02 / 4.54 / 9.3 | 1.09 / 5.37 / 11.4 | 0.41 / 0.62 |
| b1024_lr0.000474178_warmup_clip6.58081 | 1 | 485 | 0.6853 | 0.6983 | 0.7011 / 0.6955 | 0.6722 | 0.7001 / 0.6444 | 1.3 / 1.1 | 1.02 / 4.54 / 9.3 | 1.09 / 5.37 / 11.4 | 0.41 / 0.62 |
| b1024_lr0.000474178_warmup_clip6.58081 | 2 | 970 | 0.7058 | 0.7442 | 0.6840 / 0.8044 | 0.6674 | 0.6675 / 0.6672 | 2.4 / 2.1 | 1.02 / 4.54 / 9.3 | 1.09 / 5.37 / 11.4 | 0.41 / 0.62 |

**Wybór** (zapisany przed majem–lipcem w `selection.json`): batch 256, lr 0.0001 (1e-4), harmonogram warmup, przycinanie 12.9176, długość 1 epoki. Średnia kwietniowa 0.6804 (t221 0.6931, t68 0.6678) wobec 0.7288 stałego rozkładu. Ocenianych wariantów: 52. Następne miejsca: b256_lr0.0001_warmup_noclip @ 1 ep. 0.6817; b256_lr0.0001_constant_clip12.5065 @ 1 ep. 0.6829; b1024_lr0.000474178_warmup_noclip @ 1 ep. 0.6829.

## 3. Osobne MLP i wspólny model z dwiema głowicami (maj–lipiec)

Każdy wariant trenowano od zera na seedzie 37, na etykietach sprzed ocenianego miesiąca. Receptura i długość pochodzą z kwietnia (1 epoki, przycinanie 12.9176). Wspólny model ma ciało triala 39 i dwie głowice; jego strata to średnia strat 50/50 obu Oracle'i. Odniesieniem jest stały rozkład q ważony 50/50 na treningu bloku. Replay wykonuje argmax w każdej minucie miesiąca, na własnym rachunku od FLAT i 10 000 USDC, z księgowaniem mtm_v2. Argmax odniesienia daje stałą pozycję.

| Oracle | miesiąc | wariant | 50/50 | CE wokół | CE poza | CE wszystkie | PnL USDC | opłaty | transakcje |
|---|---|---|---|---|---|---|---|---|---|
| t221 | 2026-05 | osobny MLP t221 | 0.9933 | 1.3015 | 0.6852 | 0.6868 | -5 437.76 | 5 393.21 | 845 |
| t221 | 2026-05 | wspólny, głowica t221 | 0.9228 | 1.1684 | 0.6772 | 0.6785 | -4 703.91 | 4 557.03 | 673 |
| t221 | 2026-05 | stały rozkład | 0.9848 | 1.2024 | 0.7672 | 0.7683 | -381.92 | 4.50 | 1 |
| t221 | 2026-06 | osobny MLP t221 | 0.6980 | 0.7840 | 0.6120 | 0.6132 | -6 323.21 | 5 996.34 | 1015 |
| t221 | 2026-06 | wspólny, głowica t221 | 0.6792 | 0.7603 | 0.5981 | 0.5992 | -6 163.52 | 5 618.83 | 923 |
| t221 | 2026-06 | stały rozkład | 0.7252 | 0.7236 | 0.7269 | 0.7268 | -2 088.96 | 4.50 | 1 |
| t221 | 2026-07 | osobny MLP t221 | 0.8261 | 0.9333 | 0.7189 | 0.7197 | -4 556.94 | 5 123.58 | 737 |
| t221 | 2026-07 | wspólny, głowica t221 | 0.7971 | 0.8827 | 0.7116 | 0.7122 | -4 425.71 | 4 634.82 | 673 |
| t221 | 2026-07 | stały rozkład | 0.7878 | 0.8281 | 0.7474 | 0.7477 | 618.74 | 4.50 | 1 |
| t68 | 2026-05 | osobny MLP t68 | 0.8022 | 1.0054 | 0.5991 | 0.6000 | -4 999.85 | 5 099.29 | 762 |
| t68 | 2026-05 | wspólny, głowica t68 | 0.8359 | 1.0314 | 0.6405 | 0.6413 | -5 595.42 | 5 667.15 | 925 |
| t68 | 2026-05 | stały rozkład | 0.8685 | 0.9926 | 0.7445 | 0.7451 | -381.92 | 4.50 | 1 |
| t68 | 2026-06 | osobny MLP t68 | 0.8144 | 1.0117 | 0.6171 | 0.6193 | -6 821.48 | 6 230.79 | 1123 |
| t68 | 2026-06 | wspólny, głowica t68 | 0.7751 | 0.9485 | 0.6016 | 0.6035 | -5 064.27 | 5 079.19 | 735 |
| t68 | 2026-06 | stały rozkład | 0.8442 | 0.9325 | 0.7559 | 0.7569 | -2 088.96 | 4.50 | 1 |
| t68 | 2026-07 | osobny MLP t68 | 0.8167 | 0.9253 | 0.7081 | 0.7088 | -4 840.56 | 5 524.06 | 815 |
| t68 | 2026-07 | wspólny, głowica t68 | 0.8303 | 0.9082 | 0.7523 | 0.7528 | -4 579.80 | 5 299.34 | 773 |
| t68 | 2026-07 | stały rozkład | 0.7998 | 0.8427 | 0.7568 | 0.7571 | 618.74 | 4.50 | 1 |

| Oracle | poprawa osobnego MLP nad stałym rozkładem: maj | czerwiec | lipiec | średnia | wspólny − osobny: maj | czerwiec | lipiec | średnia |
|---|---|---|---|---|---|---|---|---|
| t221 | -0.0085 | +0.0272 | -0.0384 | **-0.0065** | -0.0705 | -0.0188 | -0.0290 | -0.0394 |
| t68 | +0.0663 | +0.0298 | -0.0169 | **+0.0264** | +0.0337 | -0.0393 | +0.0136 | +0.0026 |

Poprawa to wynik stałego rozkładu minus wynik osobnego MLP; wartość dodatnia oznacza, że MLP jest lepszy. Dodatnia wartość „wspólny − osobny” oznacza, że na tych samych minutach głowica wspólnego modelu wypada gorzej od osobnego MLP.

**Oracle wybrany do następnego study: t68.** Reguła: największa średnia poprawa osobnego MLP nad własnym stałym rozkładem w maju–lipcu.

## 4. Diagnoza kalibracji

**Historycznego checkpointu brak.** `rl_mlp_oracle_v1` kasował `ckpt/last.pt` triala 39 po każdym bloku. Z modelu sprzed czerwca zachowały się tylko predykcje na czerwiec, bez lipca. Diagnozę wykonano więc na **nowych zamrożonych modelach bloku czerwcowego z części 3**, trenowanych na etykietach sprzed 2026-06-01. Są to osobne MLP t221 i t68 oraz wspólny model z dwiema głowicami; użytkownik wybrał oba warianty. Wyniki dotyczą tych modeli, nie starego triala 39.

Temperaturę T > 0 dopasowano na czerwcu, osobno dla każdej głowicy. Mieszanka ma postać (1 − a)·p_surowe + a·c, gdzie c to stały rozkład bloku czerwcowego. Udział a dobrano wyłącznie na czerwcu. Lipcowe wyniki 50/50 liczono na tych samych minutach. Dla porównania podano też stały rozkład bloku lipcowego z części 3 (trening sprzed lipca).

| model | głowica | T | a | lipiec: surowa | temperatura | mieszanka | stały (blok czerwcowy) | stały (blok lipcowy) | CE wokół: surowa / T / mieszanka / stały | CE poza: surowa / T / mieszanka / stały | argmax zachowany |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sep_t221 | t221 | 0.3709 | 0.0000 | 0.7911 | 1.0718 | 0.7911 | 0.7880 | 0.7878 | 0.8783 / 1.2317 / 0.8783 / 0.8271 | 0.7038 / 0.9119 / 0.7038 / 0.7490 | tak (44640/44640) |
| sep_t68 | t68 | 1.4276 | 0.2163 | 0.8167 | 0.7902 | 0.7840 | 0.7996 | 0.7998 | 0.9406 / 0.8785 / 0.8790 / 0.8431 | 0.6928 / 0.7020 / 0.6890 / 0.7560 | tak (44640/44640) |
| shared | t221 | 0.5112 | 0.0000 | 0.7792 | 0.9138 | 0.7792 | 0.7880 | 0.7878 | 0.8442 / 1.0000 / 0.8442 / 0.8271 | 0.7141 / 0.8277 / 0.7141 / 0.7490 | tak (44640/44640) |
| shared | t68 | 1.0594 | 0.0000 | 0.8087 | 0.8028 | 0.8087 | 0.7996 | 0.7998 | 0.8803 / 0.8723 / 0.8803 / 0.8431 | 0.7372 / 0.7332 / 0.7372 / 0.7560 | tak (44640/44640) |

Dopasowanie na czerwcu (wynik 50/50 na czerwcu):

| model | głowica | surowa | temperatura | mieszanka | stały |
|---|---|---|---|---|---|
| sep_t221 | t221 | 0.6980 | 0.6168 | 0.6980 | 0.7252 |
| sep_t68 | t68 | 0.8144 | 0.7985 | 0.8066 | 0.8442 |
| shared | t221 | 0.6792 | 0.6331 | 0.6792 | 0.7252 |
| shared | t68 | 0.7751 | 0.7746 | 0.7751 | 0.8442 |

## 5. Konfiguracje, checkpointy i artefakty

- Plan zamrożony przed pierwszym treningiem: `D:\Cloud\filips19\github\TrilevelOptTrader-mlp2\data\rl\runs\mlp_oracle_v2\plan.json`. Poprawka zapisu norm gradientu (Parquet zamiast `write_npz`, bez wpływu na liczone wartości): `D:\Cloud\filips19\github\TrilevelOptTrader-mlp2\data\rl\runs\mlp_oracle_v2\plan_amendments.json`.
- Przesiew: `D:\Cloud\filips19\github\TrilevelOptTrader-mlp2\data\rl\runs\mlp_oracle_v2\screen.json`. Dla każdego przebiegu katalog `screen/<receptura>/<Oracle>/` zawiera `result.json`, `grad_norms.parquet` (norma i flaga przycięcia w każdym kroku) oraz `ckpt_e0.25.pt`, `ckpt_e0.5.pt`, `ckpt_e1.pt`, `ckpt_e2.pt`. Tabela: `reports/rl_mlp_oracle_v2/screening.csv`.
- Wybór receptury: `D:\Cloud\filips19\github\TrilevelOptTrader-mlp2\data\rl\runs\mlp_oracle_v2\selection.json` (sha256 `06bcb617cf30b1cb…`, porównanie sprawdza ten plik).
- Porównanie: `D:\Cloud\filips19\github\TrilevelOptTrader-mlp2\data\rl\runs\mlp_oracle_v2\compare.json`. Dla każdego modelu katalog `compare/<wariant>/<miesiąc>/` zawiera `result.json`, checkpoint `ckpt_e<epoki>.pt`, `prediction.parquet` i `replay.json`. Tabela: `reports/rl_mlp_oracle_v2/comparison.csv`.
- Kalibracja: `D:\Cloud\filips19\github\TrilevelOptTrader-mlp2\data\rl\runs\mlp_oracle_v2\calibration.json`. Tabela: `reports/rl_mlp_oracle_v2/calibration.csv`.
- Skalery bloków: `D:\Cloud\filips19\github\TrilevelOptTrader-mlp2\data\rl\runs\mlp_oracle_v2\scalers`. Liczności: `D:\Cloud\filips19\github\TrilevelOptTrader-mlp2\data\rl\runs\mlp_oracle_v2\data_counts.json`. Odniesienie kwietniowe: `D:\Cloud\filips19\github\TrilevelOptTrader-mlp2\data\rl\runs\mlp_oracle_v2\april_reference.json`.

