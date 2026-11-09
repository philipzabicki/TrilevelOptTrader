"""Per-function MA change report (instruction 2026-11-09 §3) -> reports/feature_generators_ma_changes.md.

Static facts per function (definitions, problems, decisions) are written below and checked against the code by
tests/test_featgen_ma.py; every number comes from data/results/featgen/ma_evidence.json (source vs ours on the
development close), data/results/featgen/ma_audit.json (warm-up from shorter histories, chunks, cost, state) and
the test suite."""
from __future__ import annotations

import json

from . import data, ma

SRC = "`5min_up_down_pred/features/ta_custom_ma.py` (blob 7526fa01…, commit 949acb1) / `features/ta_tools.py` MA_FUNCS"
NEW = "`src/trilevel_v1/featgen/ma.py` (`ma-2.1`)"

# name, source function, our kind (or None), old definition, problem, change, category, status
CARDS = [
    ("SMA", "talib.SMA", "SMA", "średnia z ostatnich p wartości; pierwsza wartość w indeksie p−1; TA-Lib",
     "brak (koszt: przeliczenie całej serii przy każdym wywołaniu, brak stanu do kontynuacji)",
     "stanowy kernel: bufor p wartości + suma bieżąca, odbudowywana dokładnie co p kroków",
     "optymalizacja", "dostępna"),
    ("EMA", "talib.EMA", "EMA", "rekurencja (x−e)·α+e, α = 2/(p+1), start = SMA pierwszych p wartości (TA-Lib)",
     "brak; NaN w wejściu TA-Lib propaguje do końca serii", "stanowy kernel; NaN pomijany (stan bez zmian)",
     "optymalizacja + jawna reguła NaN", "dostępna, wymaga stanu"),
    ("WMA", "talib.WMA", "WMA", "wagi liniowe 1..p (najnowsza p)", "brak", "sumy S i Σk·x bieżące, odbudowa co p",
     "optymalizacja", "dostępna"),
    ("LWMA", "LWMA", "WMA", "jawne wagi 1..p, pętla O(p)", "duplikat WMA (te same wagi)", "alias → WMA",
     "deduplikacja", "dostępna jako WMA"),
    ("KAMA", "talib.KAMA", "KAMA", "Kaufman: ER z okna p, stałe 2/(2+1) i 2/(30+1), start = poprzednie wejście (TA-Lib)",
     "brak", "okno p+1 różnic + rekurencja w stanie", "optymalizacja", "dostępna, wymaga stanu"),
    ("TRIMA", "talib.TRIMA", "TRIMA", "SMA z SMA (długości wg TA-Lib dla parzystego / nieparzystego p)",
     "TA-Lib przy nieparzystym p sam dryfuje (~1e-11 na danych syntetycznych)", "dwa okna z dokładną odbudową",
     "optymalizacja", "dostępna"),
    ("DEMA", "talib.DEMA", "DEMA", "2·EMA − EMA(EMA)", "brak", "dwie rekurencje w stanie", "optymalizacja",
     "dostępna, wymaga stanu"),
    ("TEMA", "talib.TEMA", "TEMA", "3·EMA − 3·EMA² + EMA³", "brak", "trzy rekurencje w stanie", "optymalizacja",
     "dostępna, wymaga stanu"),
    ("T3", "talib.T3", "T3", "6 EMA (forma α·x+(1−α)·e), vfactor 0,7 (domyślny TA-Lib)", "brak",
     "sześć rekurencji w stanie", "optymalizacja", "dostępna, wymaga stanu"),
    ("MAMA", "talib.MAMA(s)[0]", None, "MESA adaptive MA (transformata Hilberta); parametr period źródła ignorowany",
     "period nie działa (jedna krzywa dla każdego period); stan Hilberta nieprzeniesiony",
     "nieprzeniesiona", "—", "nieprzeniesiona (niezweryfikowana, nie: wadliwa)"),
    ("EHMA", "ti.ehma", None, "tindicators", "biblioteka niezainstalowana — semantyki nie da się sprawdzić",
     "nieprzeniesiona; brak zamiennika", "—", "nieprzeniesiona (niezweryfikowana)"),
    ("LMA", "ti.lma", None, "tindicators", "j.w.", "nieprzeniesiona; brak zamiennika", "—", "nieprzeniesiona (niezweryfikowana)"),
    ("SHMMA", "ti.shmma", None, "tindicators", "j.w.", "nieprzeniesiona; brak zamiennika", "—", "nieprzeniesiona (niezweryfikowana)"),
    ("AHMA", "ti.ahma", None, "tindicators", "j.w.", "nieprzeniesiona; brak zamiennika", "—", "nieprzeniesiona (niezweryfikowana)"),
    ("LINREG", "LINEARREG_fast", "LINREG",
     "koniec prostej MNK z okna p (wartość w najnowszym punkcie); sumy Σy, Σk·y aktualizowane bez odbudowy",
     "jedna luka (NaN) → NaN do końca serii; teoretyczny dryf sum (na danych syntetycznych o niecałkowitych cenach "
     "2,5e-10 wzgl. po 2 mln kroków); p < 2 → same NaN",
     "sumy bez NaN + dokładna odbudowa co p kroków; NaN tylko gdy luka w oknie; p < 2 → błąd parametru",
     "naprawa błędu (NaN) + optymalizacja", "dostępna"),
    ("LSMA", "LSMA", "LINREG", "MNK przez macierz (A^T A)^-1 dla każdego okna, O(p) na świecę",
     "rozgrzewka niezainicjalizowana (np.empty): p−1 przypadkowych liczb; duplikat LINREG",
     "alias → LINREG (NaN w rozgrzewce)", "naprawa błędu + deduplikacja", "dostępna jako LINREG"),
    ("HMA", "HullMA(s, max(p,4))", "HMA", "WMA(2·WMA(p/2) − WMA(p), ⌊√p⌋); źródło po cichu podnosi p < 4 do 4",
     "brak błędu; wzór rozgrzewki potwierdzony (pierwsza wartość p+⌊√p⌋−2)",
     "trzy okna WMA w stanie; p < 4 → błąd parametru (rejestr losuje p ≥ 4, czyli jak max(p,4))",
     "optymalizacja", "dostępna"),
    ("RMA", "RMA", "RMA", "Wilder: α = 1/p, start SMA", "jedna luka → NaN do końca serii",
     "NaN pomijany (rekurencja), stan", "naprawa błędu (NaN) + optymalizacja", "dostępna, wymaga stanu"),
    ("MGD", "MGD", "MGD", "McGinley: m += (x−m)/(p·(x/m)^4), start = x[0]",
     "start od x[0] nawet gdy NaN → cała seria NaN; wejścia ≤ 0 poza sensem wzoru",
     "start od 1. poprawnej wartości, domena > 0 (poza domeną = brak wartości), NaN pomijany",
     "naprawa błędu + jawna domena", "dostępna, wymaga stanu; ograniczona domena (> 0)"),
    ("GMA", "GMA_or_SMA → GMA", "GMA",
     "średnia geometryczna okna; GMA_or_SMA wybiera SMA dla CAŁEJ serii, jeśli min(całej serii) ≤ 0; GMA robi abs() i clamp 1e-12",
     "wybór zależy od przyszłości (jedna przyszła wartość ≤ 0 zmienia przeszłe wartości); abs() zmienia znaczenie dla ujemnych",
     "usunięty wybór globalny; GMA tylko dla wejść > 0 (wartość ≤ 0 = brak w oknie); dla wejść ze znakiem rejestr nie oferuje GMA",
     "naprawa błędu przyczynowości + świadoma zmiana definicji dla wejść ≤ 0", "dostępna; ograniczona domena (> 0)"),
    ("FBA", "FBA", "FBA", "średnia EMA o okresach Fibonacciego 2, 3, 5, … ≤ p (TA-Lib EMA)",
     "p < 2: brak okresów → dzielenie przez 0", "stan wszystkich EMA; p < 2 → błąd parametru",
     "optymalizacja + jawna domena parametru", "dostępna, wymaga stanu"),
    ("NW_GAUSS", "NadarayWatsonMA(k=0)", "NW_GAUSS", "FIR z wagą jądra Gaussa od opóźnienia/p",
     "p = 1 wypełnia tylko pierwszy element serii", "FIR w stanie; p = 1 → wynik = wejście", "naprawa błędu", "dostępna"),
    ("NW_EPAN", "NadarayWatsonMA(k=1)", "NW_EPAN", "FIR Epanechnikov", "j.w.", "j.w.", "naprawa błędu", "dostępna"),
    ("NWMA_UNIF", "NadarayWatsonMA(k=2)", "SMA", "jądro jednostajne = równe wagi", "duplikat SMA", "alias → SMA",
     "deduplikacja", "dostępna jako SMA"),
    ("NWMA_TRIA", "NadarayWatsonMA(k=3)", "WMA", "wagi 1−u = liniowe", "duplikat WMA", "alias → WMA", "deduplikacja",
     "dostępna jako WMA"),
    ("NW_BIW", "NadarayWatsonMA(k=4)", "NW_BIW", "FIR biweight", "p = 1 jak wyżej", "FIR w stanie", "naprawa błędu", "dostępna"),
    ("NW_COS", "NadarayWatsonMA(k=5)", "NW_COS", "FIR cosinus", "p = 1 jak wyżej", "FIR w stanie", "naprawa błędu", "dostępna"),
    ("VWMA", "VWMA (= VWMA_PTA)", "VWMA", "Σ(c·v)/Σv okna; suma okna wolumenu ≤ 1e-12 → NaN",
     "jedna luka → NaN do końca; sumy bez odbudowy (dryf przy niecałkowitym wolumenie)",
     "sumy bez NaN z odbudową co p; zerowy wolumen okna → NaN (0/0); ujemny wolumen = niepoprawne wejście (NaN)",
     "naprawa błędu (NaN) + jawna reguła wolumenu", "dostępna (tylko źródła cenowe z wolumenem)"),
    ("VWMA_PTA", "VWMA", "VWMA", "nazwa historyczna = VWMA", "duplikat", "alias → VWMA", "deduplikacja", "dostępna jako VWMA"),
    ("VWMAv1", "VWMAv1", "VWMA", "pętla O(p); rozgrzewka zerami", "zera zamiast braków; nieużywana w MA_FUNCS",
     "nieprzeniesiona osobno (wartości = VWMA)", "deduplikacja", "dostępna jako VWMA"),
    ("SWMA", "SWMA_fast", "SWMA", "trójkątne wagi (konwolucja numpy)", "wyłączona w źródle („slow af”)",
     "FIR w stanie, O(p)/świeca", "optymalizacja (udostępnienie)", "dostępna"),
    ("SWMA_INV", "SWMA_INV_fast", "SWMA_INV", "odwrócone wagi trójkątne", "wyłączona w źródle", "FIR w stanie",
     "optymalizacja (udostępnienie)", "dostępna"),
    ("ALMA", "ALMA", "ALMA", "Arnaud Legoux: offset 0,85, sigma 6", "wyłączona w źródle", "FIR w stanie",
     "optymalizacja (udostępnienie)", "dostępna"),
    ("HAMMING", "HammingMA", "HAMMING", "okno Hamminga (np.hamming)", "wyłączona w źródle", "FIR w stanie",
     "optymalizacja (udostępnienie)", "dostępna"),
    ("VIDYA", "VIDYA(close, k, p), k = talib.CMO(close, p) (zakomentowana linia źródła)", "VIDYA",
     "v = α·k·x + (1−α·k)·v, α = 2/(p+1), k = |CMO|/100 (CMO TA-Lib: wygładzanie Wildera), start v[p−1] = x[p−1]",
     "rozgrzewka niezainicjalizowana (np.empty, p−1 przypadkowych liczb); k podawane z zewnątrz; w ma-2.0 agent "
     "użył CMO z prostego okna (inna definicja); VIDYA nie była w MA_FUNCS",
     "ma-2.1: k = |CMO TA-Lib| jak w dokumentacji źródła; rozgrzewka NaN; NaN pomijany; stan: poprzednie wejście, "
     "wygładzone zyski/straty, wartość; wyłączenie p ≥ 100 z pilota COFNIĘTE",
     "naprawa błędu + powrót do udokumentowanej definicji (ma-2.0 → ma-2.1)", "dostępna, wymaga stanu (wolne zapominanie)"),
    ("FWMA", "FWMA → CWMA(close, fib_to(p+1)[1:], p)", "FWMA",
     "wagi Fibonacciego znormalizowane min–max (pierwsza = 0 odrzucona); CWMA: wartość w p−1 z okna [0, p), dalej z okna [t−p, t)",
     "przesunięcie: od indeksu p okno kończy się na t−1 (bez bieżącej świecy); rozgrzewka zerami; print w każdym wywołaniu",
     "FIR z oknem kończącym się w t (jak wartość w p−1 źródła); rozgrzewka NaN; bez print",
     "naprawa błędu wyrównania", "dostępna"),
    ("CWMA", "CWMA(close, weights, p)", None, "FIR z dowolnymi wagami podanymi z zewnątrz", "przesunięcie jak wyżej",
     "nieudostępniona jako osobny rodzaj (wagi nie są parametrem wyszukiwania); używana tylko przez FWMA",
     "—", "nieprzeniesiona jako osobny rodzaj (wewnętrzna)"),
]


def _f(v, fmt=".2g"):
    if v is None:
        return "—"
    if isinstance(v, str):
        return v
    return format(v, fmt)


def build() -> str:
    ev = json.loads((data.ROOT / "data/results/featgen/ma_evidence.json").read_text())
    au = json.loads((data.ROOT / "data/results/featgen/ma_audit.json").read_text())
    pa = json.loads((data.ROOT / "data/results/featgen/profiles_audit.json").read_text())
    fn = ev["functions"]
    L = ["# Średnie kroczące — rozliczenie każdej funkcji (ma-2.0 → ma-2.1)", "",
         f"Stan: 2026-11-09. Źródło: {SRC}. Nowy kod: {NEW}. Dowody: `featgen/ma_evidence.py` → "
         "`data/results/featgen/ma_evidence.json` (źródło vs nowy kernel na rzeczywistym close części development, "
         f"{ev['n']} poprawnych świec, luki usunięte jak w źródle), `featgen/audit_ma.py` → `ma_audit.json` "
         f"({au['n_valid_candles']} świec, tylko development), testy `tests/test_featgen_ma.py`, `tests/test_featgen_state.py`.", "",
         "## Najpierw prosto", "",
         "- **Bez zmiany wartości (sama optymalizacja)**: SMA, EMA, WMA, KAMA, TRIMA, DEMA, TEMA, T3, HMA, FBA, SWMA, SWMA_INV, "
         "ALMA, HAMMING, NW_* — te same liczby co w źródle (różnice rzędu 1e-16…1e-13 wynikają z kolejności dodawania), "
         "ale liczone stanowo: historia, porcje i pojedyncze świece dają bitowo to samo.",
         "- **Naprawione błędy**: GMA_or_SMA (przyszłość zmieniała przeszłość), LSMA i VIDYA (przypadkowe liczby w "
         "rozgrzewce), FWMA/CWMA (okno przesunięte o minutę), NW p = 1, MGD z brakiem na starcie, propagacja NaN do końca "
         "serii po jednej luce (LINEARREG_fast, GMA, VWMA, RMA, TA-Lib).",
         "- **Świadome zmiany definicji**: GMA dla wejść ≤ 0 (było abs/clamp lub cicha zamiana na SMA, teraz: poza domeną); "
         "VIDYA ma-2.0 → ma-2.1 (wracamy do CMO z TA-Lib zapisanego w źródle; ma-2.0 miała moje CMO z prostego okna).",
         "- **Duplikaty** usunięte: LWMA ≡ WMA, LSMA ≡ LINREG, NWMA_UNIF ≡ SMA, NWMA_TRIA ≡ WMA, VWMA_PTA/VWMAv1 ≡ VWMA.",
         "- **Nieprzeniesione** (niezweryfikowane, nie: wadliwe): MAMA, EHMA, LMA, SHMMA, AHMA; CWMA tylko wewnętrznie (FWMA).",
         "- **Cofnięte wyłączenie**: VIDYA p ≥ 100 (i każda wolno zapominająca rekurencja) nie jest już odrzucana za "
         "rozgrzewkę: mały stan wystarcza do dokładnej kontynuacji, więc generator liczy się od stałego początku danych "
         "i w live kontynuuje zapisany stan.", "",
         "## Tabela zbiorcza", "",
         "| Funkcja źródła | Nowy rodzaj | Kategoria | Max różnica wzgl. vs źródło (p = 5/20/100/500) | Wiersze tylko w źródle (p=20) | Status |",
         "| --- | --- | --- | --- | --- | --- |"]
    keymap = {"SMA": "SMA (talib.SMA)", "EMA": "EMA (talib.EMA)", "WMA": "WMA (talib.WMA)", "LWMA": "LWMA",
              "KAMA": "KAMA (talib.KAMA)", "TRIMA": "TRIMA (talib.TRIMA)", "DEMA": "DEMA (talib.DEMA)",
              "TEMA": "TEMA (talib.TEMA)", "T3": "T3 (talib.T3)", "LINREG": "LINREG (LINEARREG_fast)", "LSMA": "LSMA",
              "HMA": "HMA (HullMA, max(p,4))", "RMA": "RMA", "MGD": "MGD", "GMA": "GMA (GMA_or_SMA)", "FBA": "FBA",
              "NW_GAUSS": "NWMA_GAUSS", "NW_EPAN": "NWMA_EPAN", "NWMA_UNIF": "NWMA_UNIF", "NWMA_TRIA": "NWMA_TRIA",
              "NW_BIW": "NWMA_BIW", "NW_COS": "NWMA_COS", "VWMA": "VWMA", "VWMA_PTA": "VWMA_PTA", "VWMAv1": "VWMAv1",
              "SWMA": "SWMA (SWMA_fast)", "SWMA_INV": "SWMA_INV (SWMA_INV_fast)", "ALMA": "ALMA",
              "HAMMING": "HAMMING (HammingMA)", "VIDYA": "VIDYA (k = talib.CMO)", "FWMA": "FWMA (CWMA + fib_to)"}
    for c in CARDS:
        name, sf, kind, _, _, _, cat, status = c
        e = fn.get(keymap.get(name, ""), None)
        if e:
            diffs = "/".join(_f(e["periods"][p].get("max_rel")) for p in ("5", "20", "100", "500"))
            so = e["periods"]["20"].get("src_only")
        else:
            diffs = ("nie porównano: tindicators niedostępne" if sf.startswith("ti.") else
                     "nie porównano: brak nowego odpowiednika")
            so = "—"
        L.append(f"| {name} (`{sf}`) | {kind or '—'} | {cat} | {diffs} | {so} | {status} |")
    L += ["", "„Wiersze tylko w źródle” = indeksy, gdzie źródło zwraca liczbę, a nowy kernel brak wartości: przypadkowe "
          "liczby lub zera w rozgrzewce źródła (LSMA, VIDYA, VWMAv1, FWMA). Tolerancje ustalone z góry: te same ścieżki "
          "kodu bitowo; niezależne referencje (TA-Lib, konwolucja numpy, źródło) wzgl. ≤ 1e-12 (TRIMA nieparzysta "
          "TA-Lib ≤ 1e-9; GMA źródła ≤ 1e-12: suma logarytmów bez odbudowy).", "",
          "## Karty — każda funkcja osobno", ""]
    for c in CARDS:
        name, sf, kind, old, prob, change, cat, status = c
        L.append(f"### {name}")
        L.append("")
        L.append(f"- **Identyfikacja**: źródło `{sf}`; nowy: " + (f"`ma.py` rodzaj `{kind}` (id {ma.KIND_BY_NAME[kind]}), `ma_run`, semantyka `ma-2.1`" if kind else "brak"))
        L.append(f"- **Stara definicja**: {old}.")
        L.append(f"- **Problem**: {prob}.")
        L.append(f"- **Zmiana**: {change}.")
        L.append(f"- **Kategoria**: {cat}.")
        e = fn.get(keymap.get(name, ""), None)
        if e:
            parts = []
            for p in ("5", "20", "100", "500"):
                q = e["periods"][p]
                if "max_rel" in q:
                    parts.append(f"p={p}: max {_f(q['max_rel'])} wzgl. ({_f(q['max_bp'])} bp, {_f(q['max_abs'])} USD), "
                                 f"mediana {_f(q['median_rel'])}, tylko-źródło {q['src_only']}, tylko-nowy {q['ours_only']}")
                else:
                    parts.append(f"p={p}: {q}")
            L.append("- **Skutek (źródło vs nowy, rzeczywisty close)**: " + "; ".join(parts) + ".")
            if name == "FWMA":
                q = e["periods"]["20"]
                L.append(f"  Przykład przed/po: wartość źródła w minucie t = nowa wartość w t−1 (max różnica "
                         f"{_f(q.get('shift_by_one_max_rel'))}); cała różnica to ruch ceny w jednej minucie; zera w rozgrzewce: "
                         f"{q.get('src_zeros_in_warmup')}. Zależne: każdy wskaźnik z FWMA (MACD, BB, KC…) dostaje dziś o minutę świeższą średnią.")
        if name == "VIDYA":
            vv = ev["VIDYA_ma20_vs_ma21"]
            L.append("  ma-2.0 (CMO z okna) vs ma-2.1 (CMO TA-Lib): " + "; ".join(
                f"p={p}: mediana {_f(vv[p]['median_rel'])}, max {_f(vv[p]['max_rel'])} wzgl." for p in ("5", "20", "100", "500"))
                + " — realna zmiana definicji, nie przyspieszenie.")
        if name == "LINREG":
            d = ev["LINEARREG_drift_end_of_dev"]
            L.append(f"  Dryf na rzeczywistym close po {d['steps']} krokach (p = {d['p']}): źródło {_f(d['src_max_rel'])} wzgl. "
                     f"({_f(d['src_max_abs_usd'])} USD) — ceny BTC w danych to całkowite USD, więc sumy w float64 są dokładne. "
                     "Na syntetycznych cenach niecałkowitych dryf 2,5e-10 wzgl. po 2 mln kroków ≈ 0,000025 USD przy 100 000 USD, "
                     f"czyli ~1/{1 / (2.5e-10 / ev['ret_std']):.0f} odchylenia 1-minutowego zwrotu ({ev['ret_std']:.2g}): "
                     "praktycznie bez wpływu na cechy i decyzje. Odbudowę co p kroków zostawiono, bo nic nie kosztuje i daje "
                     "bitową zgodność porcji oraz powrót po luce. Prawdziwym błędem źródła jest NaN do końca serii.")
        if name == "GMA":
            g = ev["GMA_or_SMA_future_negative"]
            L.append(f"  Przykład przed/po: jedna wartość −1 w minucie 15 000 zmienia wcześniejsze wartości GMA_or_SMA o "
                     f"{_f(g['prefix_max_abs_usd_change'], '.4g')} USD; nowy GMA: prefiks identyczny = {g['ours_prefix_identical']}.")
        if name in ("NW_GAUSS",):
            L.append(f"  Przykład przed/po: p = 1 — źródło {ev['NW_p1_src_finite_of_5000']} wartość na 5000, nowy = wejście: {ev['NW_p1_ours_equals_input']}.")
        if name in ("LINREG", "RMA", "GMA", "VWMA", "EMA"):
            gg = ev["nan_after_one_gap_src_never_recovers"]
            L.append(f"  NaN po jednej luce (seria 5000 świec, luka w 1000): źródło nigdy nie wraca: {gg}; nowy wraca: "
                     f"{ev['nan_after_one_gap_ours_recovers']}.")
        if name == "HMA":
            L.append(f"  Pierwszy indeks HullMA w źródle: {ev['HullMA_first_index']} = p + ⌊√p⌋ − 2 (zgodny z nowym wzorem).")
        if name == "MGD":
            L.append(f"  Źródło z wiodącym NaN: {ev['MGD_leading_nan_src_finite']} skończonych wartości (nowy startuje od 1. poprawnej).")
        if kind:
            k = au["kinds"].get(kind)
            if k:
                ws = []
                for p in ("5", "20", "100", "500", "2000"):
                    q = k["periods"].get(p, {})
                    if "price" in q:
                        w6 = q["price"].get("W_1e-06")
                        wl = q.get("log_return", {}).get("W_1e-06") if "log_return" in q else None
                        ws.append(f"p={p}: {w6 if w6 is not None else '>' + str(q['price']['max_age'])}"
                                  + (f" / {wl if wl is not None else '>' + str(q['log_return']['max_age'])}" if "log_return" in q else ""))
                L.append(f"- **Historia**: okno matematyczne: " + ("skończone (p wartości)" if kind in
                         ("SMA", "WMA", "LINREG", "TRIMA", "HMA", "GMA", "VWMA") or ma.KIND_BY_NAME[kind] in ma.FIR_KINDS
                         else "nieskończone (rekurencja), mały stan") +
                         "; restart BEZ stanu z krótszej historii — wiek W, po którym błąd ≤ 1e-6 (cena: |Δ|/|ref|; "
                         "log-zwrot: |Δ|/std), max z 12 startów: " + "; ".join(ws) + ".")
                q100 = k["periods"].get("100", {})
                q2k = k["periods"].get("2000", {})
                L.append(f"- **Stan live**: stan = wektor float64 {q100.get('state_bytes', '—')} B (p=100) / "
                         f"{q2k.get('state_bytes', '—')} B (p=2000); aktualizacja {_f(q100.get('ns_per_candle'), '.3g')} ns / "
                         f"{_f(q2k.get('ns_per_candle'), '.3g')} ns na świecę; zapis/odczyt `featgen/state.py` (npz + nagłówek "
                         "z kluczem, semantyką i początkiem akumulacji); restart ze stanu = bitowo jak bez przerwy.")
                L.append(f"- **Dowody**: prefiks na rzeczywistym szeregu identyczny: {k['real_prefix_identical']}; 25 porcji = "
                         f"całość: {k['real_chunks_identical']}; float32 wyjścia {_f(k['float32_output_max_rel'])} wzgl.; "
                         "testy: przyczynowość (przyszły skok / zero / ujemna), batch = porcje z zapisem stanu = pojedyncze kroki, "
                         "pierwszy indeks = wzór, powrót po NaN, puste wejście, niepoprawne parametry"
                         + ("; zgodność TA-Lib ≤ 1e-12" if name in ("SMA", "EMA", "WMA", "KAMA", "DEMA", "TEMA", "T3", "LINREG") else "")
                         + ("; zgodność ze źródłem + talib.CMO ≤ 1e-12" if name == "VIDYA" else "")
                         + ("; konwolucja numpy ≤ 1e-12" if ma.KIND_BY_NAME[kind] in ma.FIR_KINDS else "") + ".")
        L.append(f"- **Status**: {status}.")
        L.append("")
    L += ["## Zachowanie brzegowe (wszystkie rodzaje, testowane)", "",
          "- Puste wejście → pusty wynik, stan bez zmian.",
          "- Niepoprawne parametry → `ValueError`: period < 1; LINREG < 2; FBA < 2; HMA < 4; VIDYA < 2; VWMA bez wolumenu "
          "tej samej długości.",
          "- Brak wartości (NaN): okna skończone — NaN, dopóki luka jest w oknie, potem dokładne wartości; rekurencje "
          "(EMA, RMA, DEMA, TEMA, T3, MGD, FBA, VIDYA) — wejście pomijane, stan bez zmian. Generatory i tak działają na "
          "ciągu poprawnych świec (luka w siatce = NaN na wyjściu, stan bez zmian).",
          "- Zerowy wolumen: VWMA — suma wolumenu okna 0 → NaN (0/0); ujemny wolumen → niepoprawne wejście (NaN w oknie). "
          "W danych development: 0 poprawnych świec z zerowym wolumenem.",
          "- Poza domeną: GMA i MGD tylko dla wartości > 0 (rejestr nie oferuje ich dla wejść ze znakiem); DEMA/TEMA/T3/"
          "LINREG/HMA nie wygładzają wielkości nieujemnych (mogą dać wartość ujemną); Chaikin tylko z rodzajami "
          "równoważnymi na przesunięcie.", "",
          "## Cztery osobne pytania o historię i restart", "",
          "1. Zależność od inicjalizacji: kolumna „Historia” (W z 12 startów na całym development, dwie skale wejścia; "
          "tolerancje 1e-6 i 1e-9 w `ma_audit.json`). Wolne zapominanie nie jest powodem odrzucenia.",
          "2. Batch vs porcje vs pojedyncze świece od TEGO SAMEGO początku: bitowo (testy dla wszystkich rodzajów i 3 okresów; "
          "rzeczywisty szereg 25 porcji).",
          "3. Restart z zachowanego stanu: zapis na dysk i odczyt (`tests/test_featgen_state.py`, wszystkie rodziny "
          "generatorów, także VP/RP `all`) — bitowo.",
          "4. Restart BEZ stanu z krótszej historii: W powyżej; dla VP/RP tabela w raporcie korekty (horyzont `all` nigdy "
          f"się nie zbiega: błąd {pa['VP']['all']['cold_restart_vs_anchor_next_1440']['259200']['max_rel_to_ref_scale']:.2g} "
          "skali wartości po 180 dniach historii) — dlatego live kontynuuje zapisany stan od stałego początku.", ""]
    return "\n".join(L) + "\n"


def main():
    (data.ROOT / "reports/feature_generators_ma_changes.md").write_text(build(), encoding="utf-8")


if __name__ == "__main__":
    main()
