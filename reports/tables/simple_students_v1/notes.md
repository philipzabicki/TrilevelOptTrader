**Wynik ogólny.** 144/144 wariantów ukończonych bez naruszeń kontroli (predykcje kernela = biblioteka, księgowanie =
kernel w 1e-9, h_min/K, zero odrzuconych wejść), f0 = FLAT. Zwrot dodatni ma 50 wariantów, ujemny 69, zerowy 25 (brak
transakcji). Tylko 14 ze 144 pobiło kontrolę HOLD_LONG (+19,3%). Wyniki prostych Studentów są **bardzo dalekie od
Oracle'i** (X od +352% do +3,3·10⁹%), więc oś Y frontu jest w praktyce szumem kierunku jednej pozycji.

**Zachowanie modeli (główne ograniczenie tej próby).**
- LightGBM 7/15: wszystkie 96 wariantów mają ≤ 3 transakcje; 71 z 144 wariantów (wszystkie modele) to dokładnie jedno
  wejście trzymane do terminalnego zamknięcia, z wynikiem bliskim HOLD_LONG (13) albo HOLD_SHORT (26). Przyczyna:
  regresja L2 na targetach przewagi, w których CLOSE/odwrócenie są niemal zawsze ujemne względem KEEP (Oracle trzyma
  pozycję ~95–100% czasu), daje przewidywania ≤ 0 dla wyjść, więc reguła „akcja tylko przy przewadze > 0” po pierwszym
  wejściu nie zamyka pozycji. Dla Oracle'i o dużym K (f32, f64, f97.4, część funl) przewidywania wejść też są ≤ 0 →
  0 transakcji (25 wariantów).
- Ridge handluje więcej (do pełnego budżetu: f16 BASE 1504 = K, f8 752 = K) i przegrywa na prowizjach (f16 BASE −74,5%,
  f8 −44%).
- Strata teacher-forced spada wyraźnie względem przewidywania 0 (o ~2–60× zależnie od Oracle’a), a zgodność znaku na stanach nauczyciela
  ~99% — ale to dominacja znaku „KEEP lepsze”, nie umiejętność wyboru momentu. Uczenie na stanach nauczyciela nie
  przenosi się na własne stany Studenta (Student po pierwszym wejściu jest w stanie, którego Oracle by nie odwiedził).

**BASE+ vs BASE.** Bez systematycznej korzyści: BASE+ > BASE w 7/24 (Ridge, mediana −0,086), 8/24 (LGBM-7, mediana
0) i 9/24 (LGBM-15, mediana 0). Przy 1 transakcji różnica wynika głównie z kierunku pierwszego wejścia, więc nie
świadczy o wartości cech kampanii ani przeciw niej.

**Fronty.** FLAT (0, 0) nie jest na żadnym froncie i nie dominuje żadnego punktu, bo każdy Oracle ma X > 0 — punkty o
ujemnym Y są nadal na froncie, jeśli mają duże X (np. funl_h0 Ridge BASE+ Y = −15%). Kolana: LGBM-7 i LGBM-15 BASE+ →
f16_h0 (Y +15,5% i +20,0%, w obu przypadkach jedno wejście long trzymane do końca ≈ HOLD_LONG); Ridge BASE+ — brak
wyraźnego kolana (0,023 < 0,05); wspólny front → f64_h0 Ridge BASE (+1,9%). Te kolana nie są rekomendacją Oracle'a:
Y nie odróżnia się od kontroli HOLD_LONG/SHORT, a punkty wynikają z wyboru najlepszego z wielu wariantów.

**Stabilność.** Mediana miesięcznego zwrotu = 0 w każdym miesiącu; większość ruchu equity wariantów jedno-pozycyjnych to
trend BTC okresu (HOLD_LONG: MDD −13,8%, HOLD_SHORT: −38%).

**Status holdoutu i interpretacji.** Okres 2026-08-01 … 2026-11-03 jest od teraz oglądany (zgoda użytkownika). Żadnego
progu, modelu ani zestawu cech nie zmieniano po wyniku. To wstępny podgląd: brak dowodu, że którykolwiek Oracle jest
lepszym nauczycielem dla prostego Studenta. Naturalne dalsze kierunki (wymagają decyzji użytkownika, nie wdrożone):
uczenie poza stanami nauczyciela (DAgger / stany Studenta), inne kodowanie celu wyjścia, próg wykonania.

**Odtwarzalność.** `--reproduce` LightGBM (f0.5_h0 BASE+ lgbm15): decyzje, predykcje, transakcje i equity bitowo
identyczne przy tej samej liczbie wątków (5); przy innej liczbie wątków predykcje różnią się o ~1e-18 (deterministic
LightGBM wiąże wynik z liczbą wątków). Ridge (funl_h5 BASE+): transakcje i equity identyczne, predykcje do 9,5e-18
(wielowątkowy BLAS w lstsq).
