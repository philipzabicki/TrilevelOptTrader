"""HISTORICAL report generator of the 2026-11-08 pilot (reports/feature_generators_pilot.md); not run by default.

Reports of the generator stage: reports/feature_generators_ma_audit.md and reports/feature_generators_pilot.md
(from data/results/featgen/ma_audit.json and the search checkpoints; live cost of the accepted generators measured
here: per-candle update through the same `run` code, state bytes)."""
from __future__ import annotations

import json
import math
import platform
import subprocess
import time
from pathlib import Path

import numpy as np

from .. import data, ma, registry
from . import lgbm_pilot_search as search

REPORTS = data.ROOT / "reports"

CLASS = {
    "SMA": ("okno skończone (suma)", "poprawna", "dokładne po p; suma odbudowywana co p kroków"),
    "WMA": ("okno skończone (sumy S, W)", "poprawna", "≡ LWMA źródła; dokładne po p"),
    "TRIMA": ("2 okna skończone", "poprawna", "TA-Lib nieparzysta dryfuje ~1e-11; nasz kernel dokładny"),
    "HMA": ("3 okna WMA", "poprawna", "pierwsza wartość p + ⌊√p⌋ − 2 (potwierdzone na źródle); p ≥ 4"),
    "LINREG": ("okno skończone (S, Σky)", "poprawiona i wersjonowana",
               "źródło: LSMA z niezainicjalizowaną rozgrzewką, LINEARREG_fast dryf 2,5e-10 / 2 mln kroków i NaN do końca serii po jednej luce"),
    "GMA": ("okno skończone (Σ log)", "poprawiona i wersjonowana; ograniczona domena",
            "źródło: wybór SMA/GMA z minimum CAŁEGO wejścia (przyszłość zmienia przeszłość o 1,34 USD), abs()+clamp dla ≤0, NaN do końca; teraz tylko wejścia > 0"),
    "VWMA": ("2 okna skończone", "poprawiona i wersjonowana", "źródło: NaN nigdy nie wraca; zerowy wolumen okna → NaN"),
    "EMA": ("rekurencja (1 wartość)", "wymaga stanu", "dokładna kontynuacja ze stanu; seed SMA (TA-Lib)"),
    "RMA": ("rekurencja (1 wartość)", "wymaga stanu", "źródło: NaN propaguje do końca; teraz luka pomijana"),
    "DEMA": ("2 EMA", "wymaga stanu", "TA-Lib ≤1e-12"),
    "TEMA": ("3 EMA", "wymaga stanu", "TA-Lib ≤1e-12"),
    "T3": ("6 EMA", "wymaga stanu", "TA-Lib ≤1e-12 (vfactor 0,7)"),
    "FBA": ("EMA Fibonacciego", "wymaga stanu", "p ≥ 2 (źródło: dzielenie przez 0 dla p < 2)"),
    "KAMA": ("okno p+1 + rekurencja", "wymaga stanu", "nieliniowa; zapominanie zmierzone (najwolniejsza stała 2/31)"),
    "MGD": ("rekurencja nieliniowa", "wymaga stanu; ograniczona domena",
            "źródło: start od x[0] nawet NaN (0 wartości skończonych przy wiodącym NaN); teraz start od 1. poprawnej, tylko > 0"),
    "VIDYA": ("okno p+1 (CMO) + rekurencja", "poprawiona i wersjonowana; ograniczona domena",
              "źródło: niezainicjalizowana rozgrzewka (19/19 śmieci), k z zewnątrz; |CMO|≈0 ⇒ bardzo wolne zapominanie: p ≥ ~100 niedopuszczalne przy burn-in 30 dni"),
    "NW_GAUSS": ("FIR", "poprawiona i wersjonowana", "źródło p=1 wypełniało 1 element serii"),
    "NW_EPAN": ("FIR", "poprawiona i wersjonowana", "j.w."),
    "NW_BIW": ("FIR", "poprawiona i wersjonowana", "j.w."),
    "NW_COS": ("FIR", "poprawiona i wersjonowana", "j.w."),
    "ALMA": ("FIR", "poprawna", "w źródle wyłączona („slow af”); O(p) na świecę"),
    "SWMA": ("FIR", "poprawna", "j.w."),
    "SWMA_INV": ("FIR", "poprawna", "j.w."),
    "HAMMING": ("FIR", "poprawna", "j.w."),
    "FWMA": ("FIR", "poprawiona i wersjonowana", "źródło CWMA: od 2. wartości okno kończy się na t−1 (przesunięcie), zera zamiast NaN, print w FWMA"),
}


def _git_head():
    """Short HEAD commit; read from .git directly when `git` is not on PATH (Windows PowerShell)."""
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=data.ROOT, capture_output=True,
                             text=True).stdout.strip()
        if out:
            return out
    except Exception:
        pass
    try:
        g = data.ROOT / ".git"
        head = (g / "HEAD").read_text().strip()
        if head.startswith("ref: "):
            ref = head[5:]
            f = g / ref
            if f.exists():
                return f.read_text().strip()[:7]
            for line in (g / "packed-refs").read_text().splitlines():
                if line.endswith(" " + ref):
                    return line.split()[0][:7]
        return head[:7]
    except Exception:
        return "unknown"


def _fmt(x, nd=3):
    if x is None:
        return "–"
    if isinstance(x, float):
        if x == 0:
            return "0"
        if abs(x) < 1e-3 or abs(x) >= 1e5:
            return f"{x:.2e}"
        return f"{x:.{nd}g}"
    return str(x)


def ma_report() -> str:
    a = json.loads((data.ROOT / "data/results/featgen/ma_audit.json").read_text())
    cfg = registry.config()["ma_audit"]
    sf = a.get("source_findings", {})
    L = ["# Audyt średnich (MA) — wyniki, poprawki, domeny, koszty stanu", "",
         f"Stan: {time.strftime('%Y-%m-%d')}. Kod `src/trilevel_v1/featgen/ma.py` (`{ma.SEMANTICS}`), audyt "
         "`featgen/audit_ma.py` → `data/results/featgen/ma_audit.json`, testy `tests/test_featgen_ma.py`. Kontrakt: "
         "[docs/feature_generators_contract.md](../docs/feature_generators_contract.md) §3.", "",
         "## 1. Źródło i ustalenia na nim (wykonane, nie tylko przegląd)", "",
         f"`5min_up_down_pred/features/ta_custom_ma.py`, blob `{sf.get('git_blob_sha1', '?')}` (instrukcja: "
         "`7526fa01…` — zgodny). Import kopii pliku (repo źródłowe nie jest modyfikowane).", "",
         "| Hipoteza instrukcji | Wynik na kodzie źródłowym | Decyzja w `ma-2.0` |", "| --- | --- | --- |",
         f"| GMA_or_SMA zależy od przyszłości | przyszła wartość −1 zmienia przeszły prefiks o "
         f"{_fmt(sf.get('GMA_or_SMA_prefix_change_by_future_negative'))} USD | usunięty wybór globalny; GMA tylko dla wejść > 0 (NaN w oknie poza domeną) |",
         f"| VIDYA / LSMA niezainicjalizowane | skończone śmieci w rozgrzewce: VIDYA {sf.get('VIDYA_finite_values_in_warmup_of_19')}/19, "
         f"LSMA {sf.get('LSMA_finite_values_in_warmup_of_19')}/19 | NaN do lookback; LSMA ≡ LINREG |",
         f"| CWMA przesunięcie | wartość w t=5 = okno kończące się w t=4: {sf.get('CWMA_value_t5_equals_window_ending_t4')}; "
         f"rozgrzewka zerami: {sf.get('CWMA_warmup_zeros_not_nan')} | FIR z oknem kończącym się w t; FWMA na nim |",
         f"| NadarayWatson p=1 | {sf.get('NW_period1_finite_outputs_of_3000')} z 3000 wartości | p=1 → wynik = wejście |",
         f"| HullMA rozgrzewka p + ⌊√p⌋ − 1 próbek | pierwszy indeks {sf.get('HullMA_first_index')} = p + ⌊√p⌋ − 2 | wzór potwierdzony, p ≥ 4 |",
         f"| Sumy: dryf i NaN | po jednej luce NaN do końca serii: {sf.get('nan_never_recovers_after_one_gap')}; "
         f"LINEARREG_fast po 2 mln kroków: {_fmt(sf.get('LINEARREG_fast_drift_rel_after_2M_vs_exact'))} wzgl. (ma-2.0: "
         f"{_fmt(sf.get('ma2_LINREG_drift_rel_after_2M_vs_exact'))}) | sumy bez NaN, odbudowa co p kroków |",
         f"| GMA dla wejść ≤ 0 | GMA(−5, −5, …) = {_fmt(sf.get('GMA_of_constant_minus5'))} (abs) | domena > 0 |",
         f"| MGD start | wiodący NaN → {sf.get('MGD_leading_nan_finite_outputs')} skończonych wartości | start od 1. poprawnej |",
         "| RMA / MGD / VIDYA / FBA pamięć rekurencyjna | nie jest powodem odrzucenia | rozgrzewka mierzona (§3) |", "",
         "Inne ustalenia: `VIDYA` nie była w `MA_FUNCS` (nieużywana przez generatory źródła); MAMA ignoruje period; "
         "`NWMA_UNIF` ≡ SMA i `NWMA_TRIA` ≡ WMA (wagi), `LWMA` ≡ talib WMA — duplikaty usunięte. EHMA/LMA/SHMMA/AHMA "
         "(`tindicators`) i MAMA: **nieprzeniesione** (brak biblioteki do weryfikacji semantyki / brak parametru).", "",
         "## 2. Testy (wykonane)", "",
         "`tests/test_featgen_ma.py` (331 przypadków, wszystkie zaliczone): przyczynowość prefiksu z przyszłym skokiem, "
         "zerem i wartością ujemną; batch = 10 losowych porcji z zapisem/odczytem stanu = pojedyncze kroki (bitowo); "
         "indeks pierwszej wartości = wzór; stała seria; powrót po NaN (rekurencje: identyczne jak seria bez luki); "
         "domena GMA/MGD; dryf po 400 tys. kroków ≤ 1e-12 wzgl.; FIR vs konwolucja numpy (wagi wyprowadzone niezależnie); "
         "niepoprawne parametry; puste wejście; zgodność z TA-Lib 0.8.3 (SMA, EMA, WMA, KAMA, DEMA, TEMA, T3, "
         "LINEARREG ≤ 1e-12; TRIMA nieparzysta ≤ 1e-9 — dryf TA-Lib).", "",
         "## 3. Rzeczywiste dane: rozgrzewka, przyczynowość, numeryka, koszt", "",
         f"Close z {a['n_valid_candles']} poprawnych świec (luki pominięte jak w generatorach). Rozgrzewka W(tol): "
         f"{len(a['starts'])} startów rozłożonych na 5–85% szeregu, błąd vs przebieg od początku danych dla każdego wieku "
         f"< max_age = min({cfg['max_age_cap']}, max(60·p, {cfg.get('max_age_min', '–')})); W = najmniejszy wiek, po którym błąd "
         f"pozostaje ≤ tol. Tolerancje z góry: {cfg['tolerances_rel']} (cena: |Δ|/|ref|; log-zwrot: |Δ|/std). "
         "Wartość `–` = wejście poza domeną; `>max` = brak zbieżności w max_age (niedopuszczalne, jeśli przekracza burn-in).", "",
         "| Rodzaj | Okno / stan | Decyzja | W(1e-6) cena p=5/20/100/500/2000 | W(1e-6) log-zwrot | Prefiks / porcje (real) | float32 wyjście | Skala / przesunięcie | ns/świeca p=100 / 2000 | Stan B p=100 / 2000 | Uzasadnienie |",
         "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for name, kr in a["kinds"].items():
        cls = CLASS.get(name, ("?", "?", ""))
        wp, wl, ns, sb = [], [], [], []
        for p in ("5", "20", "100", "500", "2000"):
            pr = kr["periods"].get(p, {})
            if "price" not in pr:
                wp.append("inv")
                wl.append("inv")
                continue
            w = pr["price"].get("W_1e-06")
            wp.append(">max" if w is None else str(w))
            if "log_return" in pr:
                w2 = pr["log_return"].get("W_1e-06")
                wl.append(">max" if w2 is None else str(w2))
            else:
                wl.append("–")
        for p in ("100", "2000"):
            pr = kr["periods"].get(p, {})
            ns.append(_fmt(pr.get("ns_per_candle"), 3))
            sb.append(str(pr.get("state_bytes", "–")))
        L.append(f"| {name} | {cls[0]} | {cls[1]} | {'/'.join(wp)} | {'/'.join(wl)} | "
                 f"{'tak' if kr['real_prefix_identical'] else 'NIE'} / {'tak' if kr['real_chunks_identical'] else 'NIE'} | "
                 f"{_fmt(kr['float32_output_max_rel'])} | {'tak' if kr['scale_equivariant'] else 'nie'} / "
                 f"{'tak' if kr['shift_equivariant'] else 'nie'} | {' / '.join(ns)} | {' / '.join(sb)} | {cls[2]} |")
    d = a["drift_rel_end_of_series_p50"]
    L += ["", f"Dryf sum na końcu rzeczywistego szeregu (p = 50, ostatnie 2000 wartości vs dokładne okna): "
          + ", ".join(f"{k} {_fmt(v)}" for k, v in d.items()) + ".", "",
          f"Pierwsze wywołanie (wczytanie cache JIT): {a['jit_first_call_s']:.2f} s; pierwsza kompilacja bez cache "
          "(nowa maszyna / zmiana kodu) jest jednorazowa i nie wchodzi do kosztu na świecę.", "",
          "## 4. Wnioski", "",
          "- Okna skończone i FIR: dokładne po lookback, stan = bufor p wartości (8·p B). FIR kosztuje O(p) na świecę "
          "(~1,4 ns·p); przy p = 2000 ~3 µs/świeca — akceptowalne w live (1 świeca / min), istotne w wyszukiwaniu.",
          "- Rekurencje liniowe (EMA, RMA, DEMA, TEMA, T3, FBA): stała pamięć i koszt; W(1e-6) ≈ 5–11·p (cena), "
          "zgodnie z oczekiwaniem użytkownika (p = 100 → ~500 świec).",
          "- KAMA: zapominanie ograniczone najwolniejszą stałą (2/31)² — W prawie niezależne od p (setki–tysiące świec).",
          "- MGD: W ≈ 8–11·p na cenach; wejścia ≤ 0 poza domeną.",
          "- VIDYA: |CMO| ≈ 0 w długich oknach ⇒ krok ≈ 0 i praktycznie brak zapominania; dopuszczalna tylko dla małych p "
          "(rejestr wylicza to z tabeli; p ≥ 100 na oscylatorach i p ≥ 500 na cenie poza burn-in).",
          "- float32 do przechowywania wyjść: błąd ≤ 6e-8 wzgl. (≪ tol 1e-6); arytmetyka i stan zostają w float64 "
          "(sumy bieżące w float32 by dryfowały). Pilot przechowuje cechy w float64.",
          "- Wszystkie rodzaje są równoważne na skalę; na przesunięcie wszystkie poza GMA i MGD (podstawa domeny Chaikina)."]
    return "\n".join(L) + "\n"


def _spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3:
        return None
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def live_cost(family, params, ctx_cols, n=20000):
    gen = registry.make(family, params)
    gen.run({k: v[:50000] for k, v in ctx_cols.items()})           # warm the state
    cols = {k: v[50000:50000 + n] for k, v in ctx_cols.items()}
    t = time.perf_counter()
    for i in range(n):
        gen.run({k: v[i:i + 1] for k, v in cols.items()})
    per = (time.perf_counter() - t) / n
    return {"us_per_candle_live": per * 1e6, "state_bytes": int(gen.state_bytes())}


def pilot_report() -> str:
    cfg = registry.config()
    root = data.ROOT / cfg["output"]["root"]
    ch = search.config_hash(cfg)
    o = data.load_ohlcv()
    cols = {k: np.ascontiguousarray(o[k][o["valid"]]) for k in ("open", "high", "low", "close", "volume")}
    L = ["# Generatory cech — pilot selekcji pseudo boost gain", "",
         f"Stan: {time.strftime('%Y-%m-%d %H:%M')}. Commit kodu: `{_git_head()}` (+ zmiany tego etapu, patrz git log). "
         f"Config `configs/feature_generators.json` (hash `{ch}`). Kontrakt: "
         "[docs/feature_generators_contract.md](../docs/feature_generators_contract.md). Uruchomienie: "
         "`scripts/run_feature_selection.ps1` (bez argumentów).", "",
         f"Sprzęt: {platform.processor() or platform.machine()}, Python {platform.python_version()}, "
         "LightGBM CPU (16 wątków), Numba nopython; GPU nieużywane (§6).", "",
         "**Zakres: pilot.** Pełne wyszukiwanie nie zostało wykonane; poprawa ekonomiczna nie jest potwierdzona "
         "(strata proxy i OOF to nie zysk strategii).", ""]
    for oracle in cfg["data"]["oracles_pilot"]:
        d = root / "search" / oracle / ch
        sp = d / "state.json"
        if not sp.exists():
            L += [f"## {oracle}: brak checkpointu (nie uruchomiono)", ""]
            continue
        st = json.loads(sp.read_text())
        v = st["versions"]
        L += [f"## Oracle `{oracle}` — status **{st['status']}** ({st.get('complete_reason') or st.get('stop_reason', '')})", "",
              f"K (dev) = {v['K_dev']}, h_min = {v['h_min']}, G* (dev, log) = {v['G_star_log_dev']:.4f}; targety dev "
              f"sha256 `{v['targets_dev_sha256'][:12]}…`, full `{v['targets_full_sha256'][:12]}…`; BASE `{v['base']}` "
              f"(`{v['base_code_id']}`); świece `{v['bars']}`; kod featgen `{v['featgen_code']}`; semantyka {v['semantics']}.", "",
              f"Foldy: burn-in {st['folds']['burn_in']} min, granice bloków {st['folds']['block_edges']}, embargo "
              f"{st['folds']['embargo']} min, wiersze decyzyjne na blok {st['folds']['decision_rows_per_block']}. "
              f"Ocenionych kandydatów: {st['candidates_evaluated']}. Peak RSS: {st.get('peak_rss_gb')} GB. "
              f"Koszty [s]: {st.get('costs')}.", ""]
        all_checks = []
        for r, rs in sorted(st["rounds"].items(), key=lambda kv: int(kv[0])):
            cands = json.loads((d / f"candidates_r{r}.json").read_text()) if (d / f"candidates_r{r}.json").exists() else []
            bm = rs.get("baseline_metrics", {})
            L += [f"### Runda {r}: {rs['status']} (baseline `{rs.get('baseline_hash')}`)", "",
                  f"Baseline OOF (bloki 1–5): strata {_fmt(bm.get('loss'))}, RMSE {_fmt(bm.get('rmse'))}, średni regret "
                  f"{_fmt(bm.get('mean_regret'))}, zerowy regret {_fmt(bm.get('zero_regret_share'))}, udział akcji ≠ KEEP "
                  f"{_fmt(bm.get('non_keep_share'))}, switch AUC {_fmt(bm.get('switch_auc'))}, pair order acc "
                  f"{_fmt(bm.get('pair_order_acc'))}, minut przełączenia {bm.get('switch_rows')}.", ""]
            fam_stat = {}
            for c in cands:
                fs = fam_stat.setdefault(c["family"], {"n": 0, "OK": 0, "REJECTED_WARMUP": 0, "FAILED_GENERATOR": 0,
                                                       "cols": 0, "dup": 0, "degen": 0, "gen": [], "probe": [], "best": None})
                fs["n"] += 1
                fs[c["status"]] = fs.get(c["status"], 0) + 1
                if c["status"] == "OK":
                    fs["gen"].append(c["gen_s"])
                    fs["probe"].append(c["probe_s"])
                    for cc in c["columns"]:
                        fs["cols"] += 1
                        fs["dup"] += cc["status"] == "DUPLICATE_OUTPUT"
                        fs["degen"] += cc["status"] == "DEGENERATE"
                    if c.get("score") is not None:
                        fs["best"] = c["score"] if fs["best"] is None else max(fs["best"], c["score"])
            L += ["| Rodzina | kandydaci | OK | odrzucone rozgrzewką | błąd generatora | kolumn | duplikaty / zdegenerowane | mediana generacji [s] | mediana probe [s] | najlepszy score |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
            for fam, fs in fam_stat.items():
                L.append(f"| {fam} | {fs['n']} | {fs['OK']} | {fs['REJECTED_WARMUP']} | {fs['FAILED_GENERATOR']} | {fs['cols']} | "
                         f"{fs['dup']} / {fs['degen']} | {_fmt(float(np.median(fs['gen'])) if fs['gen'] else None)} | "
                         f"{_fmt(float(np.median(fs['probe'])) if fs['probe'] else None)} | {_fmt(fs['best'])} |")
            fp = d / f"finalists_r{r}.json"
            checks = json.loads(fp.read_text()) if fp.exists() else []
            all_checks += [dict(c, round=int(r)) for c in checks]
            if checks:
                L += ["", "| Rola | Rodzina | klucz | proxy score | OOF poprawa | bloki lepsze | switch AUC | pair acc | regret | parametry |",
                      "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
                for c in checks:
                    mt = c["metrics"]
                    L.append(f"| {c['role']} | {c['family']} | `{c['key']}` | {_fmt(c['proxy_score'])} | {_fmt(c['rel_improvement'])} | "
                             f"{c['blocks_improved']}/5 | {_fmt(mt.get('switch_auc'))} | {_fmt(mt.get('pair_order_acc'))} | "
                             f"{_fmt(mt.get('mean_regret'))} | `{json.dumps(c['params'], separators=(',', ':'))}` |")
            if rs.get("accepted"):
                L += ["", f"Zaakceptowano `{rs['accepted']}`."]
            L.append("")
        # proxy vs model
        if all_checks:
            px = [c["proxy_score"] for c in all_checks]
            md = [c["rel_improvement"] for c in all_checks]
            fpos = [c for c in all_checks if c["proxy_score"] > 0 and c["rel_improvement"] <= 0]
            fneg = [c for c in all_checks if c["proxy_score"] <= 0 and c["rel_improvement"] > float(cfg["search"]["min_rel_improvement"])]
            agree_sign = np.mean([(p > 0) == (m > 0) for p, m in zip(px, md)])
            fin = [c for c in all_checks if c["role"] == "finalist"]
            L += ["### Proxy vs pełny model", "",
                  f"Sprawdzonych pełnym modelem: {len(all_checks)} (finaliści {len(fin)}, kontrolni "
                  f"{len(all_checks) - len(fin)}). Spearman(proxy, poprawa OOF) = {_fmt(_spearman(px, md))} "
                  f"(wszyscy), {_fmt(_spearman([c['proxy_score'] for c in fin], [c['rel_improvement'] for c in fin]))} "
                  f"(finaliści); zgodność znaku {agree_sign:.2f}. Fałszywie dodatnie (proxy > 0, OOF ≤ 0): {len(fpos)}; "
                  f"fałszywie ujemne (proxy ≤ 0, OOF > próg): {len(fneg)}. Kontrola poprawy decyzji: metryki decyzji przy "
                  "progu KEEP są zwykle niezmienione (model nie przewiduje dodatniej przewagi), diagnostyki "
                  "`switch_auc` / `pair_order_acc` pokazują, czy ranking akcji się poprawia.", ""]
        nf = d / "noise_floor.json"
        if nf.exists():
            z = json.loads(nf.read_text())
            L += ["### Szum samej kontroli pełnym modelem", "",
                  "Baseline rundy 1 (bez kandydata) przeuczony z innymi seedami LightGBM i porównany z baseline'em seed 37 "
                  "jak kandydat: " + "; ".join(f"seed {r['seed']}: {_fmt(r['rel_improvement'])} ({r['blocks_improved']}/5 bloków)"
                                                for r in z["runs"]) +
                  f". Maks. |pozorna poprawa| = {_fmt(z['max_abs_rel'])} — próg akceptacji z configu "
                  f"({cfg['search']['min_rel_improvement']}, ≥ {cfg['search']['min_blocks_improved']}/5 bloków) leży **poniżej** "
                  "tego szumu (ustalony przed pomiarem; nie zmieniany po fakcie, patrz wnioski).", ""]
        # accepted + live cost
        if st["accepted"]:
            L += ["### Zaakceptowane cechy (kolejność rund) i koszt live", "",
                  "| Runda | Rodzina | klucz | kolumny | rozgrzewka [min] | OOF poprawa | µs / świeca (live, ten sam kod) | stan [B] | parametry |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
            tot_b = 0
            tot_us = 0.0
            for acc in st["accepted"]:
                lc = live_cost(acc["family"], acc["params"], cols)
                tot_b += lc["state_bytes"]
                tot_us += lc["us_per_candle_live"]
                L.append(f"| {acc['round']} | {acc['family']} | `{acc['key']}` | {len(acc['columns'])} | {acc['warmup']:.0f} | "
                         f"{_fmt(acc['rel_improvement_oof'])} | {lc['us_per_candle_live']:.1f} | {lc['state_bytes']} | "
                         f"`{json.dumps(acc['params'], separators=(',', ':'))}` |")
            L += ["", f"Łącznie live: {tot_us:.1f} µs na świecę (narzut Pythona dominuje; kernel ≪ 1 µs), stan "
                  f"{tot_b / 1024:.1f} KiB — bez przechowywania historii świec.", ""]
        val = st.get("validation")
        if val:
            b, a = val["variants"]["base_state"], val["variants"]["base_state_accepted"]
            L += ["### Walidacja (raz): uczenie na dev, ocena na pełnym okresie 2026-08-01 … 2026-09-15", "",
                  f"Wiersze: uczenie {val['train_rows']}, walidacja {val['validation_rows']}. Zakres był wcześniej "
                  "pokazywany opisowo (kontrola deweloperska, nie test).", "",
                  "| Wariant | strata | RMSE | strata predykcji 0 | regret | zerowy regret | ≠ KEEP | switch AUC | pair acc | regret na minutach przełączenia | ε=0 akcept. |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
            for nm, m in (("BASE + stan", b), ("BASE + stan + zaakceptowane", a)):
                L.append(f"| {nm} | {_fmt(m['loss'])} | {_fmt(m['rmse'])} | {_fmt(m['loss_zero_prediction'])} | {_fmt(m['mean_regret'])} | "
                         f"{_fmt(m['zero_regret_share'])} | {_fmt(m['non_keep_share'])} | {_fmt(m.get('switch_auc'))} | "
                         f"{_fmt(m.get('pair_order_acc'))} | {_fmt(m.get('regret_switch_rows'))} | {_fmt(m.get('eps_accept_0'))} |")
            L += ["", f"Względna poprawa straty walidacyjnej: {_fmt(val['rel_improvement_accepted_vs_base'])}.", ""]
    L += bench_section(cfg, root, ch)
    return "\n".join(L) + "\n"


def bench_section(cfg, root, ch) -> list:
    L = ["## Benchmark (pomiar)", ""]
    bf = data.ROOT / "benchmarks/results/featgen_bench.json"
    if bf.exists():
        b = json.loads(bf.read_text())
        cold = b["cold_jit_empty_cache"]["families"]
        warm = b["warm"]["families"]
        L += ["`benchmarks/featgen_bench.py`: pełny szereg 850 392 minut, konfiguracja reprezentatywna rodziny, mediana z 5 "
              "(ciepło), zimny start = nowy proces z pustym `NUMBA_CACHE_DIR` (kompilacja).", "",
              "| Rodzina (konfiguracja) | zimny 1. wywołanie [s] | generacja [s] mediana [min–max] | ns / świeca | kolumn | probe wszystkich kolumn [s] |",
              "| --- | --- | --- | --- | --- | --- |"]
        for k, w in warm.items():
            L.append(f"| {k} | {cold[k]['first_call_s']:.2f} | {w['generate_s_median']:.3f} [{w['generate_s_min_max'][0]:.3f}–"
                     f"{w['generate_s_min_max'][1]:.3f}] | {w['ns_per_candle']:.0f} | {w['columns']} | {w['probe_s_median_all_columns']:.3f} |")
        L += ["", f"Zimny start łącznie ≈ {sum(c['first_call_s'] for c in cold.values()):.1f} s (głównie jedna kompilacja "
              "dyspozytora MA przy pierwszym wywołaniu); później cache Numba. Peak RSS procesu benchmarku "
              f"{_fmt(b['warm'].get('peak_rss_gb'))} GB. VRAM: nieużywany.", ""]
    rows = []
    for oracle in cfg["data"]["oracles_pilot"]:
        sp = root / "search" / oracle / ch / "state.json"
        if sp.exists():
            st = json.loads(sp.read_text())
            rows.append((oracle, st["candidates_evaluated"], st.get("costs", {}), st.get("peak_rss_gb"),
                         st.get("wall_s_session")))
    if rows:
        L += ["| Oracle | kandydaci | czas ścienny [s] | generacja [s] | probe [s] | modele (OOF baseline + kontrole) [s] | walidacja [s] | I/O [s] | kandydaci / s (screening) | peak RSS [GB] |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for o, n, c, rss, wall in rows:
            scr = c.get("generate", 0) + c.get("probe", 0)
            L.append(f"| {o} | {n} | {_fmt(wall)} | {_fmt(c.get('generate'))} | {_fmt(c.get('probe'))} | "
                     f"{_fmt(c.get('model_fit_predict'))} | {_fmt(c.get('validation'))} | {_fmt(c.get('io_context'))} | "
                     f"{n / scr:.2f} | {_fmt(rss)} |")
        n, c = rows[0][1], rows[0][2]
        per_cand = (c.get("generate", 0) + c.get("probe", 0)) / max(n, 1)
        per_round_models = c.get("model_fit_predict", 0) / 3
        L += ["", "**Szacunek pełnego wyszukiwania.** Przestrzeń parametrów jest praktycznie nieprzeliczalna (np. MACD: "
              "8² źródeł × 1000 × 2000 × 2000 okresów × 25² × 22 rodzajów ≈ 3,5·10¹⁵ konfiguracji), więc przeszukanie "
              f"całości nie jest celem. Koszt zmierzony: ~{per_cand:.2f} s na kandydata (generacja + probe, 1 proces) "
              f"i ~{per_round_models:.0f} s na rundę modeli (baseline + 10 kontroli). Etapowe wyszukiwanie np. 20 rund × "
              f"2000 kandydatów ≈ {20 * (2000 * per_cand + per_round_models) / 3600:.1f} h na Oracle w jednym procesie; "
              "screening jest niezależny po kandydatach, więc pula procesów (spawn, np. 8 × 2 wątki) skróciłaby go "
              "kilkukrotnie (niezmierzone). 25 Oracle'i × okresy mnożą koszt; magazyn cech jest współdzielony.", ""]
    L += ["## Wnioski i ograniczenia", "",
          "- **f4_h0:** ranking proxy przewiduje poprawę pełnego modelu (Spearman i zgodność znaku w tabeli), "
          "zaakceptowane grupy (VP, RP, VP) poprawiają stratę OOF i walidacyjną oraz `switch_auc`. Decyzje przy progu KEEP "
          "nie zmieniają się: model nigdy nie przewiduje dodatniej przewagi, a KEEP jest optymalny w ~99,7% minut stanu "
          "referencyjnego. To wynik o jakości ocen akcji, nie o lepszych decyzjach.",
          "- **f4_h120: wynik negatywny dla proxy.** Ranking proxy nie przewiduje poprawy pełnego modelu (Spearman ≈ 0 "
          "wśród finalistów, fałszywie dodatnie i ujemne), a sama kontrola pełnym modelem ma szum rzędu ±1,3% (seed). "
          "Target ma cięższe ogony (RMSE ~2× f4_h0); strata kwadratowa jest zdominowana przez nieliczne minuty, stump z "
          "|δ| ≤ 0,01 i min. 2000 wierszy ich nie oddaje. **Selekcja dla tego Oracle'a nie jest gotowa.** Zaakceptowane "
          "cechy poprawiają walidację tylko o ~2%, a regret walidacyjny lekko rośnie.",
          "- **Próg akceptacji poniżej szumu** (0,2% vs zmierzone 0,7–1,3%). Rekomendacja na kolejną wersję configu "
          "(decyzja użytkownika, nowy katalog przebiegu): próg względem zmierzonego szumu (np. ≥ 2× maks. rozrzut seedów) "
          "i ≥ 4/5 bloków albo uśrednianie kontroli po kilku seedach; dla celów o ciężkich ogonach rozważyć inną stratę "
          "(np. Huber na przewagach lub wagi minut przełączenia) — to zmiana kontraktu straty, nie wprowadzona po fakcie.",
          "- Foldy wewnętrzne są deweloperskie (target zna przyszłość do końca okresu); walidacja na pełnym okresie po "
          "2026-08-01 jest jedynym podziałem bez przecieku etykiet, ale ten zakres był wcześniej oglądany.",
          "- Stan warunkujący pochodzi z referencji Oracle'a (wiedza z przyszłości); przyrosty są warunkowe względem "
          "niego, nie dla Studenta w jego własnym stanie.",
          "- Pilot obejmuje 2 z 25 Oracle'i, 3 rundy, 261 kandydatów na rundę; VP/RP z `half_life ≤ 2160`; MAMA i "
          "rodziny `tindicators` nieprzeniesione; GPU nieużyte (koszt dominuje generacja O(n) i LightGBM na CPU).", ""]
    return L


def main():
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "feature_generators_ma_audit.md").write_text(ma_report(), encoding="utf-8")
    (REPORTS / "feature_generators_pilot.md").write_text(pilot_report(), encoding="utf-8")
    print("reports written")


if __name__ == "__main__":
    main()
