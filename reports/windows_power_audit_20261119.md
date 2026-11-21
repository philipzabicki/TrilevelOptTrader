# Windows i limity wydajności — 19 listopada 2026

Diagnostyka podczas pracy t87, około 13:40–13:44 CET. Nie zmieniano ustawień,
priorytetów, affinity, planów zasilania, limitów mocy ani procesu study.
Laptop: GIGABYTE AORUS 16X 9KG, i7-13650HX, RTX 4060 Laptop.

- Bazowy plan: Zrównoważony. Faktyczna i efektywna nakładka zasilania:
  `ded574b5-45a0-4f42-8737-46345c09c238`, Best Performance.
  Sama nazwa bazowego planu nie oznacza aktywnego trybu oszczędnego.
- Zasilacz podłączony (`ACLineStatus=1`), Battery Saver wyłączony
  (`SystemStatusFlag=0`), bateria 85% w chwili odczytu.
- CPU na AC: minimalny i maksymalny stan 100%, boost mode 2 (agresywny).
  Bazowy PERFEPP=45 i minimum core parking=4%; nakładka może nadpisywać
  parametry planu, więc nie traktujemy 45 jako potwierdzonej efektywnej EPP CPU.
- `PowerThrottlingOff=1` w rejestrze. Procesy study: priorytet Normal,
  dostęp do wszystkich 20 logicznych CPU, ControlMask=0 i StateMask=0.
  Nie wykryto jawnie aktywnego procesowego throttlingu.
- Liczniki Processor Performance wskazywały pracę powyżej nominalnej
  wydajności CPU. Część logicznych CPU była parkowana. Sam parking nie dowodzi
  blokowania gotowych zadań ani niewystarczającej wydajności.
- VBS status 0, hypervisor niewykryty. Real-time Defender włączony;
  nie mierzono jego kosztu i nie przypisujemy mu spowolnienia.
- Dostępne około 52 GB RAM, PagesInput/sec i PagesOutput/sec równe 0,
  kolejki dysków 0 w odczycie. Brak oznak presji RAM lub dysku w tej próbce.
- GPU: P0, około 48°C, około 19 W, 5% zajętości. Powód zegarów: Idle.
  SW Power Cap, HW Slowdown i oba thermal slowdown nieaktywne.
  Raportowany Current Ceiling Power Limit 85 W, Default 95 W. Historyczny
  licznik SW Power Capping ma około 115 s; nie ustalono czasu jego wystąpienia
  ani udziału study. Nie oznacza to aktywnego limitowania w tym odczycie.
- Ostatnie zdarzenie Kernel-Processor-Power 37: 18 listopada 14:38:15 CET,
  ograniczenie CPU przez firmware przez 71 s. W ostatnich dwóch dniach
  były grupy zdarzeń 18 listopada o 01:40, 14:25 i 14:38 CET. W odczytanym
  zbiorze brak nowych zdarzeń 19 listopada. To historia ograniczeń firmware,
  nie dowód aktualnego ograniczania study przez Windows. Brak zdarzenia
  nie wyklucza limitów temperatury/PL1/PL2; temperatur i mocy CPU nie odczytano.

Wniosek: nie wykryto wyraźnego aktywnego ograniczania study przez politykę
oszczędzania Windows. Dalsza diagnostyka limitów sprzętowych wymaga telemetrii
CPU i obserwacji podczas faktycznego treningu GPU. Nie wykonano benchmarku
zmiany ustawień ani nie deklarujemy zysku z ich przestawienia.

Próbki liczników: `windows_power_samples_20261119.json`.
Odczyty: `powercfg /query`, `powercfg /qh`, `GetSystemPowerStatus`,
`GetProcessInformation(ProcessPowerThrottling)`, `PowerGetActualOverlayScheme`,
`PowerGetEffectiveOverlayScheme`, CIM ProcessorInformation/Memory/PhysicalDisk,
zdarzenia System/Kernel-Processor-Power 37 oraz `nvidia-smi -q -d PERFORMANCE,TEMPERATURE,POWER`.

Interpretacja:
[Microsoft: nakładki zasilania](https://learn.microsoft.com/en-us/windows-hardware/customize/desktop/customize-power-slider),
[Microsoft: status zasilania](https://learn.microsoft.com/en-us/windows/win32/api/winbase/ns-winbase-system_power_status),
[Microsoft: zdarzenie 37](https://learn.microsoft.com/en-us/troubleshoot/windows-server/setup-upgrade-and-drivers/event-id-37-windows-kernel-processor-power),
[NVIDIA: zdarzenia zegarów i limity](https://docs.nvidia.com/deploy/nvidia-smi/index.html).

## Doprecyzowanie po informacji o MSI Afterburnerze

Ponowny odczyt `nvidia-smi -q -d POWER` o 14:14 CET pokazał Current Power Limit
90,48 W, nadal Default 95 W. Wcześniejsze 85 W nie jest zatem dowodem stałego limitu
ani ustawienia Windows. Według bieżącej dokumentacji NVIDIA Current Power Limit
to limit egzekwowany przez algorytm zarządzania mocą; przy Adaptive TGP uwzględnia
jego korektę. Requested Power Limit pozostało N/A. Nie ustalono źródła zmiany.

Potwierdzono procesy MSIAfterburner.exe i GCC.exe. Odczytano wyłącznie do odczytu
mapowania MAHMSharedMemory i MACMSharedMemory zgodnie z lokalnym SDK Afterburnera
(`SDK/Include/MAHMSharedMemory.h`, `MACMSharedMemory.h`). Dla NVIDIA:

- flaga obsługi suwaka Power Limit nie jest ustawiona; brak podstaw do przypisania
  85 W ustawieniu tego suwaka w Afterburnerze;
- krzywa V/F jest aktywna; zgłoszony offset rdzenia 247,5 MHz, pamięci 1008 MHz;
  indeks jawnie zablokowanego punktu V/F wynosi 0 (brak blokady);
- sensory: power limit=0, temp limit=0, voltage limit=0, no load limit=1;
  pobór około 19 W. To wskazania z chwili małego obciążenia, nie z treningu.

Nie zmieniano profilu, krzywej, offsetów, limitów ani żadnego pola pamięci kontrolnej.
Nie utożsamiamy krzywej V/F z limitem watów raportowanym przez nvidia-smi.
