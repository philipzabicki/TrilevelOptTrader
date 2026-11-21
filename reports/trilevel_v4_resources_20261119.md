# Zasoby lokalnego study v4 — 19 listopada 2026

Study nie ma potwierdzonej optymalnej konfiguracji zasobów. Pomiar pokazuje duży zapas CPU,
RAM i GPU, a największy koszt bieżących prób to selekcja cech. Priorytet użytkownika to
minimalny czas optymalizacji, z wykorzystaniem dostępnej pamięci i obliczeń.

Odczytano 84 ukończone próby t00–t83. W trakcie audytu rozpoczęła się t84.
Nie zmieniono działającego study. Repo zawiera istniejące niezacommitowane zmiany;
sam hash HEAD nie opisuje całej użytej implementacji. Sprzęt i kontekst: docs/PERFORMANCE.md §46 i §49.

| Etap | Mediana t76–t83 |
| --- | ---: |
| Propozycja → zapis wyniku | 629,44 s |
| Selekcja cech CPU | 477,07 s |
| Przygotowanie wejść Studenta | 30,90 s |
| Kalibracja GRU | 66,75 s |
| Końcowy trening i predykcja | 28,71 s |
| Replay | 0,13 s |

Mediana udziału selekcji w czasie próby: 74,41%. Mediany nie są addytywne. Czas propozycja →
wynik jest różnicą UTC z ledgeru, może zawierać przerwy; czasy treningu pochodzą z zapisów sesji.
Mediana szczytu RSS procesu Studenta: 7,13 GiB; procesu selekcji: 2,89 GiB. Nie są to jednoczesne
szczyty całego drzewa procesów. Mediana pamięci zarezerwowanej przez CUDA przy reficie: 1,645 GB.

Siedem próbek selekcji t84 z 12:13:18–12:13:51 CET obejmuje 32,83 s. Przyrost czasów CPU
procesów study odpowiada 3,37 zajętego logicznego CPU (16,84% dostępnych 20); nie uwzględnia
różnej wydajności rdzeni P/E. Cały system miał 11,34–12,12 GiB użytego RAM; GPU 5–8% zajętości
i 756–794 MiB zajętej pamięci. GPU obejmuje pulpit i inne aplikacje. Próbki nie reprezentują
wszystkich generatorów ani całej próby. Osobne osiem odczytów treningu t83 z 12:11:02–12:11:42 CET:
GPU 45–82%, 2445–2481 MiB, RAM systemu 14,70–14,83 GiB.

Konfiguracja: 12 workerów selekcji, cztery wątki solvera/Numba w launcherze, dwa wątki Polars,
OpenBLAS jeden. Student wykonuje trening na CUDA, BF16, fused AdamW, batch 256 i przechowuje
tensory wejściowe między epokami. Zwiększenie batcha zmienia uczenie; nie jest wyłącznie
zmianą wykorzystania zasobów.

Kandydaci do pomiaru na tych samych zapisanych propozycjach i danych:

1. Zwiększyć liczbę konfiguracji w toku z sześciu do ośmiu w istniejącej partii TPE ośmiu propozycji.
   Obecny limit w `select5.Evaluator` ogranicza pamięć, której w pomiarze jest dużo wolnej.
2. Porównać 12/16/20 workerów dla v4 oraz równoległość przygotowania trzech foldów F0.
   Wcześniejsze krótkie porównanie v3 z §47 nie potwierdza przewagi większej puli dla v4.
3. Sprawdzić jawne wyłączenie Windows EcoQoS w nowym entrypoincie. Obecnie brak wywołania
   `high_qos()`, ale API zwróciło StateMask=0: brak dowodu aktywnego throttlingu.
4. Dopiero potem profilować luki w pracy GPU i koszt przygotowania wejść. GPU jest prawie
   bezczynne podczas selekcji CPU; przeniesienie metryki na GPU wymaga odrębnej zgodnej implementacji
   i pomiaru całego etapu. Historyczny wynik GPU dla metryki v4 nie rozstrzyga wydajności soft v5.

Sekwencyjne TPE proponuje kolejną próbę po wyniku poprzedniej. Równoległe uruchomienie wielu
nowych prób zmieniłoby historię proponowania; wykorzystanie zasobów należy najpierw poprawiać
wewnątrz bieżącej próby. Wielkości przyspieszenia nie zmierzono.

Źródła: `trials.json`, `teachers/*/fold0/features/selected_features.json`, `early_stopping.json`,
`final_refit.json`, `result.json`; CSV `trilevel_v4_trial_profile_20261119.csv`;
surowe próbki selekcji `trilevel_v4_resource_samples_20261119.json`.
Odtworzenie odczytu historycznego: `python benchmarks/profile_trilevel_v4.py --csv <plik poza study>`.
Monitoring wykorzystuje psutil (różnica user+system CPU time / czas monotoniczny) i
`nvidia-smi --query-gpu=utilization.gpu,memory.used,power.draw,temperature.gpu --format=csv,noheader,nounits`.

Walidacja: 84 unikalne wiersze, zgodne udziały czasu, siedem próbek z features. Bez nowych
ocen konfiguracji, fitów, zmian protokołu, zatrzymywania procesu i benchmarku przed/po.
