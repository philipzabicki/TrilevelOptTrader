# Naprawa luk Monte Carlo v2 i źródło OHLCV t221 (2026-11-24)

Polecenie użytkownika z 2026-11-24:

- histogramy dopasować raz, na wszystkich rzeczywistych świecach całej zamrożonej historii, łącznie z holdoutem;
- zachować oznaczenia świec syntetycznych;
- w historycznej ścieżce cech usunąć wymóg czekania na prawą kotwicę dla odtworzonych minut;
- zapisać wersję źródła OHLCV, której faktycznie użył t221.

## Co powstało

- **Nowa wersja naprawy:** `market_feature_repair_mc_v2`.
  - Pliki: `configs/market_feature_repair_mc_v2.json`, `src/trilevel_v1/repair_mc2.py`.
  - Metoda, pola, precyzja, kotwice, reguła RNG (strumień per luka) i kontrole są takie jak w v1. Kod v1 jest używany bez zmian.
- **Nowe BASE25:** `base-2.2-mc`.
  - Pliki: `configs/base_features_v2_2_mc.json`, `src/trilevel_v1/base25mc2.py`.
  - Te same 25 kolumn, wzory i adapter co `base-2.1-mc`. Różni się tylko wejście naprawy.
- **Co zostało bez zmian:**
  - v1: `repair_mc.py`, `base25mc.py`, ich configi i widoki;
  - wszystko, co na nich zbudowano: magazyny cech study v4, t221, Student t221 i tabele cech RL.
  - Ich `code_id` i klucze się nie zmieniły, więc zamrożone plany i hashe dalej się zgadzają.

| | v1 | v2 |
|---|---|---|
| Kalibracja | osobno dla każdej luki: rzeczywiste minuty z 30 dni przed luką; dla luki początkowej jednorazowy zbiór pierwszych 30 dni | jedna wspólna: wszystkie 850 030 rzeczywistych minut zamrożonego zakresu 2025-03-22 10:48 → 2026-11-03, w tym 135 331 minut od 2026-08-01 (holdout) |
| Dopasowane elementy | histogramy ln(C/O) i knotów, mapa wolumenu względem zakresu, siatka dawców pól dodatkowych | to samo, dopasowane raz |
| Dostępność w historii | naprawa dostępna po zamknięciu prawej kotwicy; rozgrzewka czeka na zbiór kalibracyjny | każda minuta dostępna w swoim czasie decyzji: `row_available_at = decision_time` |
| Oznaczenia | `origin` = synthetic, `status` = synthetic_mc, `quality` = repaired_mc_v1 | `origin` = synthetic, `status` = synthetic_mc, `quality` = repaired_mc_v2; kolumna `synthetic` w BASE |
| Wyjście | `data/results/repair/market_feature_repair_mc_v1`, `base-2.1-mc` | `data/results/repair/market_feature_repair_mc_v2`, `base-2.2-mc` |

**Uwaga o przyczynowości:** wartość minuty odtworzonej przed 2026-08-01 może teraz zależeć od późniejszych świec, także z holdoutu, bo kalibracja je widziała. Historia v2 nie jest więc przyczynowa w tych minutach, choć w ścieżce historycznej są one dostępne od razu. Świece obserwowane są przyczynowe jak dotąd.

Ścieżki live v2 nie zdefiniowałem. Na żywo luki nie da się domknąć mostem przed nadejściem prawej kotwicy. Krokowy `RepairStream` pozostaje referencją live wersji v1.

## Wynik (seed 37)

Wszystkie kontrole naprawy przechodzą (`reports/market_feature_repair_mc_v2/checks.json`):

- obserwowane wiersze i 88 płaskich świec są identyczne ze źródłem;
- siatka minut jest ciągła;
- warunki fizyczne świec są spełnione;
- każda kotwica się zgadza: 111 mostów i 1 ścieżka wsteczna;
- wszystkie wiersze są dostępne w czasie decyzji;
- oznaczenia 362 minut syntetycznych są zgodne.

| | v1 | v2 |
|---|---:|---:|
| luki / minuty syntetyczne (cały zakres) | 112 / 362 | 112 / 362 |
| minuty syntetyczne w developmencie | 333 | 333 |
| wiersze widoku z dostępnością po czasie decyzji | 43 543 | 0 |
| w tym niesyntetyczne (rozgrzewka czekająca na zbiór kalibracyjny) | 43 181 | 0 |
| najdłuższe opóźnienie | 43 199 min | 0 |
| wiersze BASE25 niedostępne w chwili decyzji (development) | 43 514 | 0 |

**Różnice wartości na 362 minutach syntetycznych** (średni bezwzględny błąd względny v2 wobec v1):

| pole | średnia różnica | minuty bez zmiany |
|---|---:|---:|
| close | 7,6e-5 | 126 |
| high | 1,0e-4 | 57 |
| low | 9,4e-5 | 64 |
| volume | 18,5% | 0 |
| trade_count | 48% | 2 |

Close jest w mostach przypięte do obu kotwic.

**BASE25 `base-2.2-mc` wobec `base-2.1-mc`:**

- Różni się 7 474 z 715 032 wierszy:
  - 333 to minuty syntetyczne;
  - 7 141 to wiersze od nich zależne: zmiany 1m, seria świec i koszyki HTF, w tym 2 880 wierszy dla `htf_range_log_1d`.
- Kolumny kalendarza i fundingu są identyczne.
- Szczegóły są w `reports/market_feature_repair_mc_v2/compare_base_2_1_mc.json`.

## Źródło OHLCV użyte przez t221

Plik: `reports/rl_t221_ohlcv_source.json`, generuje go `python -m trilevel_v1.rl.source_record`. Każdy klucz odtworzyłem z zapisanych artefaktów wzorem kodu, który go wyliczył, i porównałem z kluczem zapisanym przez próbę.

- **Bary:** wersja `market-2_parser2.0_cls2.1`, zakres 2025-03-22 10:48 → 2026-11-03, 591 dni. Łańcuch sha partycji: `32fa003f6705b7985bb322ca2ef8617717901ca31e0c6d9e46b911e83eea5a92`.
- **Naprawa:**
  - `market_feature_repair_mc_v1`, seed 37;
  - `view_key` `9f95c6a59e8cb323`, sha widoku `a808174350f30b92…81bd`;
  - `code_id` `0345fb8ea312b0dd`, zbudowana 2026-11-14 z `443d13b`.
- **BASE25:** `base-2.1-mc`, `base_key` `a6f07d8f173f6a9b`, sha `dcafcea6…79e1dd`. Zbudowane z tego widoku (zgodne `repair_view_key` i sha).
- **Selekcja cech t221:** zapisany `data_key` `4ec91440932bd13b` jest równy kluczowi odtworzonemu z v1. Ten klucz to `ExtDev(widok v1, BASE)`, skrót pełny `01ea34f890f28f94`, ograniczone do prefiksu 628 631 wierszy do 2026-06-02.
- **Pliki ewaluacyjne cech Studenta i RL:** nazwy 18 plików `feature_store_eval` odtwarzają się z klucza ewaluacyjnego v1 `e1007231d0dca99c`.
- **Tabele cech RL:** wszystkie 71 tabel `data/rl/features/t221/*` wskazują BASE o sha `dcafcea6…79e1dd`.

t221, jego Student i wszystkie przebiegi PPO użyły więc naprawy v1 (seed 37) na barach `market-2_parser2.0_cls2.1`. Wersja v2 jeszcze wtedy nie istniała. Niczego nie przebudowałem na v2.

## Czego nie zrobiłem (wymaga decyzji)

- Nie przełączyłem na v2 / `base-2.2-mc` study v4 (295 prób, t295 PENDING), cech t221, Studenta ani tabel cech RL. Przełączenie zmienia klucze danych i wymaga przebudowy generatorów i cech. To decyzja planistyczna.
- Nie powtórzyłem testu ukrytych fragmentów (20 × 1/2/5/15/42 min) ani porównania seedów 38/39 dla v2.

## Komendy

```
python -m trilevel_v1.repair_mc2 build --seed 37     # widok v2 (HLHIST_DATA / data/hyperliquid: bary i funding)
python -m trilevel_v1.repair_mc2 compare --seed 37   # v2 vs v1 (TRILEVEL_MAIN_ROOT: widoki v1)
python -m trilevel_v1.base25mc2 build --seed 37
python -m trilevel_v1.base25mc2 compare --seed 37
python -m trilevel_v1.rl.source_record              # rekord źródła t221
pytest tests/test_repair_mc_v2.py
```
