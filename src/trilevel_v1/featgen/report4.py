"""Reports of v4 (reads result JSON only, never recomputes scores):
  reports/feature_generators_v4.md             summary and plain-language conclusions, links
  reports/feature_generators_v4_costs.md       cost of all nine generators, order, budgets 10 / 30 / 60 min
  reports/feature_generators_v4_optimizers.md  random_refine vs tpe vs ga, curves, recommendation per generator
  reports/featgen_v4_export/                   samples.json, cost_evaluations.csv.gz, compare_evaluations.csv.gz,
                                               compare_curves.csv, recommendation.csv, manifest.json (hashes)
  --freeze-plan writes fit_v4 (order, methods, budgets) into configs/feature_generators.json.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import statistics
from pathlib import Path

import numpy as np
import polars as pl

from . import compare4, cost4, data, gen3, metric4, opt4, study4

R = data.ROOT
OUT = R / "reports"
EXP = OUT / "featgen_v4_export"
FAM = cost4.FAMILIES
METHODS = opt4.METHODS
MNAME = {"random_refine": "losowe + perturbacje", "tpe": "TPE", "ga": "GA (pymoo)"}
T_MIN = (10, 30, 60)


def _f(x, d=4):
    if x is None:
        return "—"
    if isinstance(x, float):
        if x != 0 and abs(x) < 1e-3:
            return f"{x:.2e}"
        return f"{x:.{d}g}"
    return str(x)


def _s(x):
    return "—" if x is None else (f"{x:.2f}" if x < 100 else f"{x:.0f}")


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _head():
    try:
        h = (R / ".git/HEAD").read_text().strip()
        if h.startswith("ref:"):
            return (R / ".git" / h[5:]).read_text().strip()[:7]
        return h[:7]
    except OSError:
        return "?"


def gh(path: str) -> str:
    return f"https://github.com/philipzabicki/TrilevelOptTrader/blob/perf/polars-numba/{path}"


# ------------------------------------------------------------------------------------------------ loading
def load_cost(cfg):
    p = cost4.out_dir(cfg) / "cost.json"
    return json.loads(p.read_text()) if p.exists() else None


def load_compare(cfg):
    out = {}
    root = compare4.root(cfg)
    if not root.exists():
        return out
    for p in root.glob("*/*/*.json"):
        if p.name == "extension.json":
            continue
        r = json.loads(p.read_text())
        out[(r["oracle"], r["case"], r["family"], r["method"], r["seed"])] = r
    return out


# ------------------------------------------------------------------------------------------------ cost tables
def cost_rows(cost, cfg):
    W = int(cfg["measurement"]["workers"])
    rows = []
    for cid, cr in cost["cases"].items():
        for fam in FAM:
            for tag in (f"t10_w{W}", f"t100_w{W}", "t10_w1"):
                t = cr["trials"].get(f"{fam}/{tag}")
                if t:
                    rows.append((cid, fam, tag, t))
    return rows


def budgets(cost, cfg, overhead=None):
    """n(T) = (T - prep) / (c + o): c = measured parallel cost of one completed evaluation (100-trial wall / 100),
    prep = stage preparation with the reference cached, o = optimizer propose / tell time per evaluation (from the
    comparison, method of the plan; 0 if unknown)."""
    W = int(cfg["measurement"]["workers"])
    out = {}
    for cid, cr in cost["cases"].items():
        tm = cr["case"]["timing"]
        prep = float(tm.get("x_codes_s", 0) + tm.get("control_s", 0) + tm.get("trace_s", 0)
                     + tm.get("base_plus_generate_s", 0) + tm.get("io_context_s", 0))
        for fam in FAM:
            t = cr["trials"].get(f"{fam}/t100_w{W}")
            if not t:
                continue
            c = t["per_eval_wall_s"]
            o = (overhead or {}).get(fam, 0.0)
            out[(cid, fam)] = {"c": c, "o": o, "prep": prep,
                               "n": {T: max(0, int((T * 60 - prep - c) / (c + o))) for T in T_MIN},
                               "rss": t["peak_rss_gb"]}
    return out


def optimizer_overhead(comp, case="BASE"):
    """Median (propose + tell + replay) seconds per unique evaluation per (family, method)."""
    acc = {}
    for (o, c, fam, m, s), r in comp.items():
        if c != case or not r["evals"]:
            continue
        acc.setdefault((fam, m), []).append((r["propose_s"] + r["tell_s"]) / len(r["evals"]))
    return {k: statistics.median(v) for k, v in acc.items()}


# ------------------------------------------------------------------------------------------------ comparison stats
def best_at(r, n):
    return study4.curve(r, points=(n,))["by_n"].get(n)


def best_by_time(r, t):
    b = None
    for tt, v in study4.curve(r)["by_time"]:
        if tt <= t:
            b = v
    return b


def time_to_n(r, n):
    ev = sorted(r["evals"].values(), key=lambda e: e["order"])
    if len(ev) < n:
        return None
    return max(e["t_done"] for e in ev[:n])


def comp_table(comp, cfg, case, oracles, families, budgets_=(128, 256, 512), seeds=None):
    seeds = seeds or cfg["comparison_v4"]["seeds"]
    tab = {}
    for o in oracles:
        for fam in families:
            for m in METHODS:
                rs = [comp.get((o, case, fam, m, s)) for s in seeds]
                if any(r is None for r in rs):
                    continue
                e = {"best": {}, "conf": {}, "time": {}}
                for n in budgets_ + ((1024,) if all(r.get("n_valid", 0) >= 1024 for r in rs) else ()):
                    v = [best_at(r, n) for r in rs]
                    if None in v:
                        continue
                    e["best"][n] = v
                    cv = []
                    for r in rs:
                        k = r["winners"].get(str(n))
                        cv.append(r["confirm"].get(k, {}).get("score_v4") if k else None)
                    e["conf"][n] = cv
                    e["time"][n] = [time_to_n(r, n) for r in rs]
                e["wall"] = [r["wall_s"] for r in rs]
                e["evals"] = [len(r["evals"]) for r in rs]
                e["propose_tell"] = [r["propose_s"] + r["tell_s"] + r.get("replay_s", 0.0) for r in rs]
                idle, busy = 0.0, 0.0
                for r in rs:
                    for b in r["batches"]:
                        for st in b.get("eval", []):
                            idle += st["idle_worker_s"]
                            busy += st["busy_s"]
                e["idle_share"] = idle / (idle + busy) if idle + busy > 0 else None
                e["duplicates"] = [sum(b.get("duplicates", 0) for b in r["batches"]) for r in rs]
                e["rejected"] = [sum(b.get("rejected", 0) for b in r["batches"]) for r in rs]
                e["batches"] = [len(r["batches"]) for r in rs]
                e["runs"] = rs
                tab[(o, fam, m)] = e
    return tab


def _med(v):
    v = [x for x in v if x is not None]
    return statistics.median(v) if v else None


def recommend(tab, oracles, families, n=512):
    """Per generator: leading method by the median best score_v4 at n in each Oracle. clear = same leader in every
    Oracle and its worst seed >= the best seed of every other method; weak = same leader in every Oracle by median,
    seed ranges overlap; ambiguous otherwise (then: method with the higher pooled median, low confidence)."""
    out = {}
    for fam in families:
        lead, clear = [], True
        pooled = {m: [] for m in METHODS}
        for o in oracles:
            med = {}
            for m in METHODS:
                e = tab.get((o, fam, m))
                if e and n in e["best"]:
                    med[m] = _med(e["best"][n])
                    pooled[m] += e["best"][n]
            if len(med) < len(METHODS):
                continue
            ld = max(med, key=lambda m: med[m])
            lead.append(ld)
            lo = min(tab[(o, fam, ld)]["best"][n])
            if any(max(tab[(o, fam, m)]["best"][n]) > lo for m in METHODS if m != ld):
                clear = False
        if not lead:
            continue
        pm = {m: _med(v) for m, v in pooled.items() if v}
        if len(set(lead)) == 1:
            out[fam] = {"method": lead[0], "confidence": "wyraźna" if clear else "słaba (rozrzut seedów się nakłada)",
                        "leaders": lead, "pooled_median": pm}
        else:
            best = max(pm, key=lambda m: pm[m])
            out[fam] = {"method": best, "confidence": "niejednoznaczna (różni liderzy w Oracle'ach; wybór po łącznej "
                        "medianie)", "leaders": lead, "pooled_median": pm}
    return out


# ------------------------------------------------------------------------------------------------ export
def export(cfg, cost, comp):
    EXP.mkdir(parents=True, exist_ok=True)
    files = []
    sp = cost4.out_dir(cfg) / "samples.json"
    if sp.exists():
        (EXP / "samples.json").write_bytes(sp.read_bytes())
        files.append(EXP / "samples.json")
    if cost:
        rows = []
        for cid, cr in cost["cases"].items():
            bp = cr["case"]["base_plus_hash"]
            for k, t in cr["trials"].items():
                fam, tag = k.split("/")
                for r in t["records"]:
                    s = r.get("s") or [None] * 4
                    vs = r.get("variant_s") or [None] * 4
                    rows.append({"stage": "cost", "trial": tag, "method": "lhs_sample", "oracle": cid.split("/")[0],
                                 "case": cid.split("/")[1], "base_plus_hash": bp, "family": fam, "key": r["key"],
                                 "params": json.dumps(r["params"], sort_keys=True), "s0": s[0], "s1": s[1],
                                 "s2": s[2], "s3": s[3], "penalty": r.get("penalty"), "score_v4": r.get("score_v4"),
                                 "gen_s": r.get("gen_s"), "s0_s": vs[0], "s1_s": vs[1], "s2_s": vs[2], "s3_s": vs[3],
                                 "work_s": r.get("work_s"), "latency_s": r.get("latency_s"),
                                 "z_columns": r.get("z_columns"), "status": r.get("status"), "workers": t["workers"]})
        p = EXP / "cost_evaluations.csv.gz"
        with open(p, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=9, mtime=0) as fh:
            pl.DataFrame(rows, infer_schema_length=None).write_csv(fh)
        files.append(p)
    if comp:
        rows, crow = [], []
        for (o, case, fam, m, seed), r in sorted(comp.items()):
            for e in sorted(r["evals"].values(), key=lambda e: e["order"]):
                s = e.get("s") or [None] * 4
                vs = e.get("variant_s") or [None] * 4
                rows.append({"stage": f"compare/{case}", "method": m, "seed": seed, "oracle": o, "case": case,
                             "base_plus_hash": r["base_plus_hash"], "family": fam, "order": e["order"],
                             "batch": e["batch"], "key": e["key"], "params": json.dumps(e["params"], sort_keys=True),
                             "s0": s[0], "s1": s[1], "s2": s[2], "s3": s[3], "penalty": e.get("penalty"),
                             "score_v4": e.get("score_v4"), "gen_s": e.get("gen_s"), "s0_s": vs[0], "s1_s": vs[1],
                             "s2_s": vs[2], "s3_s": vs[3], "work_s": e.get("work_s"), "t_done_s": e.get("t_done"),
                             "status": e.get("status")})
            c = study4.curve(r, points=(32, 64, 128, 256, 512, 1024))
            for n, v in c["by_n"].items():
                crow.append({"oracle": o, "case": case, "family": fam, "method": m, "seed": seed, "axis": "n",
                             "x": float(n), "best_score_v4": v})
            for t, v in c["by_time"]:
                crow.append({"oracle": o, "case": case, "family": fam, "method": m, "seed": seed, "axis": "wall_s",
                             "x": float(t), "best_score_v4": v})
        p = EXP / "compare_evaluations.csv.gz"
        with open(p, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=9, mtime=0) as fh:
            pl.DataFrame(rows, infer_schema_length=None).write_csv(fh)
        files.append(p)
        p = EXP / "compare_curves.csv"
        pl.DataFrame(crow).write_csv(p)
        files.append(p)
    return files


# ------------------------------------------------------------------------------------------------ figures
def figures(tab, cfg, oracles, families):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:                                              # pragma: no cover
        return []
    out = []
    col = {"random_refine": "#4C72B0", "tpe": "#DD8452", "ga": "#55A868"}
    for o in oracles:
        for axis in ("n", "t"):
            fig, axs = plt.subplots(3, 3, figsize=(12, 9), constrained_layout=True)
            for ax, fam in zip(axs.ravel(), families):
                for m in METHODS:
                    e = tab.get((o, fam, m))
                    if not e:
                        continue
                    for r in e["runs"]:
                        c = study4.curve(r)
                        if axis == "n":
                            ev = sorted(r["evals"].values(), key=lambda x: x["order"])
                            b, xs, ys = None, [], []
                            for i, x in enumerate(ev, 1):
                                v = x.get("score_v4")
                                if v is not None and (b is None or v > b):
                                    b = v
                                if b is not None:
                                    xs.append(i)
                                    ys.append(b)
                        else:
                            xs = [t for t, _ in c["by_time"]]
                            ys = [v for _, v in c["by_time"]]
                        ax.step(xs, ys, where="post", color=col[m], alpha=0.75, lw=1.1,
                                label=MNAME[m] if r is e["runs"][0] else None)
                ax.set_title(fam, fontsize=10)
                ax.set_xscale("log")
                ax.grid(alpha=0.3)
                ax.tick_params(labelsize=8)
            axs[0, 0].legend(fontsize=8)
            fig.suptitle(f"{o} / BASE: najlepszy score_v4 vs "
                         + ("liczba unikalnych ocen" if axis == "n" else "czas ścienny wyszukiwania [s]")
                         + " (3 seedy na metodę)", fontsize=11)
            p = EXP / f"curves_{o}_{axis}.png"
            fig.savefig(p, dpi=80)
            plt.close(fig)
            out.append(p)
    return out


# ------------------------------------------------------------------------------------------------ reports
def cost_report(cfg, cost, comp, rec):
    W = int(cfg["measurement"]["workers"])
    L = []
    mc = cost["machine"]
    L.append("# Generatory cech v4 — koszt pełnej oceny wszystkich generatorów, kolejność i budżety\n")
    L.append(f"Wygenerowano z `data/results/featgen/v4/cost/cost.json` (`featgen/report4.py`), commit bazowy `{_head()}`. "
             f"Metryka `{metric4.METRIC4_VERSION}`. Config [`configs/feature_generators.json`](../configs/feature_generators.json) "
             "v4.0 (`measurement`). Komenda: `PYTHONPATH=src .venv/Scripts/python.exe -m trilevel_v1.featgen.cost4` "
             "(w łańcuchu `scripts/run_feature_selection.ps1`).\n")
    L.append(f"Sprzęt: {mc['cpu']}, {mc['physical_cores']} rdzeni fizycznych / {mc['logical_cpus']} logicznych, RAM "
             f"{mc['ram_gb']} GB, {mc['os']}. Python {mc['python']}, NumPy {mc['numpy']}, Numba {mc['numba']}, Polars "
             f"{mc['polars']}, Optuna {mc['optuna']}, pymoo {mc['pymoo']}. GPU obecne: {mc['gpu_present']}; "
             "**GPU nieużywane w tych próbach** (brak implementacji GPU oceny v4; osobny mikropomiar histogramu: "
             "[raport statusu](feature_generators_v4_status_20261109.md) §3.4).\n")
    L.append("## 1. Co jest mierzone\n")
    L.append("- **Pełna ocena v4 jednej konfiguracji** = generator uruchomiony raz (cały zestaw wyjść; VP/RP cztery "
             "horyzonty) + cztery oceny tego samego zestawu: s0 na właściwych minutach i s1, s2, s3 na kolumnach "
             "przesuniętych wspólnie o trzy stałe odległości. Każda ocena dopasowuje własną małą korektę kandydata na "
             "swojej części C (biny z tej części) i ocenia ją na V. F0 i korekta kontrolna są wspólne i liczone raz na etap.")
    L.append("- Próba 10 i próba 100 to osobne, zimne przebiegi: każda konfiguracja jest generowana i oceniana od "
             "zera, bez gotowego score i bez zapisanej macierzy Z. Próba 100 liczy całą pracę, łącznie z pierwszymi 10.")
    L.append(f"- Równoległość: jedna pula wątków (`workers` = {W}), zadanie „generator” na konfigurację, a po nim "
             "cztery zadania „wariant”. Kernele Numba zwalniają GIL i działają jednowątkowo, bez zagnieżdżonych pul Numba/BLAS.")
    L.append("- **Koszt jednej ukończonej oceny w rzeczywistym wykonaniu równoległym** = czas ścienny próby / liczba "
             "ocen. Na tej podstawie ustalana jest kolejność i budżety. Kolumny `praca` to suma czasów zadań jednej "
             "konfiguracji (generator + 4 warianty); nie dzielę jej przez liczbę rdzeni.")
    L.append("- Próbki: po 100 poprawnych, unikalnych konfiguracji na generator. Pierwsze 10 to hiperkostka "
             "łacińska z 10 punktami, kolejne 90 — z 90 punktami. Okresy są losowane w skali log, kategorie "
             "w zbalansowanych cyklach. Seed 37, zapisane przed wynikami: "
             "[`featgen_v4_export/samples.json`](featgen_v4_export/samples.json).\n")
    L.append("## 2. Przypadki i przygotowanie etapu\n")
    L.append("| Przypadek | Kolumny X (BASE+ + C) | hash BASE+ | Przygotowanie zimne [s] | w tym F0 ×3 [s] | kody X [s] | kontrola [s] | ślad kontroli [s] | przesunięcia (ranking / potwierdzenie) |")
    L.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for cid, cr in cost["cases"].items():
        c = cr["case"]
        tm = c["timing"]
        L.append(f"| {cid} | {c['x_columns']} | `{c['base_plus_hash']}` | {_s(cr.get('prepare_cold_s'))} | "
                 f"{_s(tm.get('reference_s'))} | {_s(tm.get('x_codes_s'))} | {_s(tm.get('control_s'))} | "
                 f"{_s(tm.get('trace_s'))} | {c['shifts']} / {c['confirm_shifts']} |")
    L.append("")
    for cid, cr in cost["cases"].items():
        if cid.endswith("BASEPLUS_V3"):
            acc = cr["case"]["accepted"]
            L.append(f"- {cid}: BASE + techniczny zestaw v3 tego samego Oracle'a: "
                     + ", ".join(f"{a[0]} `{a[1]}` ({a[2]} kol.)" for a in acc)
                     + ". To wejście techniczne większego przypadku, a nie zatwierdzony zestaw v4.")
    L.append("\nCzas „ślad kontroli” w pierwszym przypadku zawiera ładowanie/kompilację kerneli (JIT). Pomiar JIT jest "
             "w §3. F0 policzono od zera, w pustym cache, a później jest ono reużywane z cache, gdy wszystkie "
             "rzeczywiste wejścia są identyczne.\n")
    if "jit" in cost:
        j = cost["jit"]
        L.append("## 3. JIT (osobne procesy)\n")
        L.append("| Generator | pierwsza ocena, pusty cache Numba [s] | druga ocena [s] | pierwsza ocena, ciepły cache [s] | druga [s] |")
        L.append("| --- | --- | --- | --- | --- |")
        a, b = j.get("compile_empty_cache", {}), j.get("warm_cache", {})
        for fam in FAM:
            L.append(f"| {fam} | {_s(a.get('first', {}).get(fam))} | {_s(a.get('second', {}).get(fam))} | "
                     f"{_s(b.get('first', {}).get(fam))} | {_s(b.get('second', {}).get(fam))} |")
        L.append(f"\nBudowa przypadku (z kompilacją kerneli metryki): pusty cache {_s(a.get('case_build_s'))} s, "
                 f"ciepły cache {_s(b.get('case_build_s'))} s. Cały proces: {_s(a.get('process_s'))} s / "
                 f"{_s(b.get('process_s'))} s. Pierwsza ocena generatora w procesie zawiera kompilację lub ładowanie "
                 "jego kerneli. W próbach 10/100 JIT był już rozgrzany, bo każdy przypadek zaczyna się od zbudowania etapu.\n")
    L.append(f"## 4. Koszt wszystkich generatorów ({W} workerów)\n")
    L.append("Czasy w sekundach. „/ocena” = czas ścienny próby / liczba ocen; „oc./s” = ukończone unikalne oceny na "
             "sekundę. „praca” = generator + 4 warianty jednej konfiguracji (mediana / średnia / p90 / max). "
             "„gen”, „s0” i „s1–s3” to mediany czasów zadań. Kolumna „RSS” to szczyt pamięci procesu w czasie próby.\n")
    L.append("| Przypadek | Gen. | Próba | ściennie | /ocena | oc./s | praca med / śr / p90 / max | gen | s0 | s1+s2+s3 | latencja med | kol. Z med | RSS [GB] | bezczynność | drzewa z kontroli |")
    L.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for cid, fam, tag, t in cost_rows(cost, cfg):
        if tag == "t10_w1":
            continue
        w = t["work_s"]
        L.append(f"| {cid} | {fam} | {t['n']} | {_s(t['wall_s'])} | {t['per_eval_wall_s']:.3f} | {t['evals_per_s']:.2f} | "
                 f"{_s(w['median'])} / {_s(w['mean'])} / {_s(w['p90'])} / {_s(w['max'])} | {_s(t['gen_s']['median'])} | "
                 f"{_s(t['s0_s']['median'])} | {_s(t['shifted_s']['median'])} | {_s(t['latency_s']['median'])} | "
                 f"{_f(t['z_columns']['median'])} | {t['peak_rss_gb']:.2f} | "
                 f"{t['idle_worker_s'] / (W * t['wall_s']):.0%} | {t['trees_replayed_share']:.0%} |")
    L.append("\n„drzewa z kontroli” to udział drzew korekty kandydata odtworzonych dokładnie z kontroli, bo żadna "
             "kolumna Z nie wygrała podziału. Dla słabych lub przesuniętych zestawów to dokładna oszczędność "
             "obliczeń (wynik bitowo równy v3).\n")
    L.append("## 5. Jeden wątek a 8 workerów (próba 10, BASE)\n")
    L.append("| Przypadek | Gen. | 1 worker: ściennie / ocena | 8 workerów: ściennie / ocena | przyspieszenie |")
    L.append("| --- | --- | --- | --- | --- |")
    for cid, cr in cost["cases"].items():
        for fam in FAM:
            a, b = cr["trials"].get(f"{fam}/t10_w1"), cr["trials"].get(f"{fam}/t10_w{W}")
            if a and b:
                L.append(f"| {cid} | {fam} | {_s(a['wall_s'])} / {a['per_eval_wall_s']:.3f} | {_s(b['wall_s'])} / "
                         f"{b['per_eval_wall_s']:.3f} | {a['wall_s'] / b['wall_s']:.1f}× |")
    sc = cost["cases"].get("f4_h0/BASE", {}).get("trials", {})
    if any(k.endswith("_w16") for k in sc):
        L.append("\n## 6. Skalowanie liczby workerów (f4_h0, BASE, próba 10)\n")
        L.append("| Gen. | 1 | 4 | 8 | 12 | 16 | [s / ocena] |")
        L.append("| --- | --- | --- | --- | --- | --- | --- |")
        for fam in ("MA", "ADX", "VP", "RP"):
            v = [sc.get(f"{fam}/t10_w{w}") for w in (1, 4, 8, 12, 16)]
            L.append(f"| {fam} | " + " | ".join(f"{x['per_eval_wall_s']:.3f}" if x else "—" for x in v) + " | |")
        L.append("\nWniosek o liczbie workerów jest w §8. Próba 10 jest krótka: końcówka partii (mniej zadań niż "
                 "workerów) zaniża zysk przy 12–16 workerach. Rdzenie wydajnościowe i energooszczędne mają różną szybkość.")
    cb = cost["cases"].get("f4_h0/BASE", {}).get("cache_benefit")
    if cb:
        L.append("\n## 7. Korzyść cache (f4_h0, BASE, próba 10)\n")
        L.append("| Gen. | zimno [s] | z Z w pamięci (bez generatora) [s] | oszczędność | cache wyniku (trafienia / czas) | wyniki identyczne | rozmiar Z [MB] |")
        L.append("| --- | --- | --- | --- | --- | --- | --- |")
        for fam in FAM:
            x = cb.get(fam)
            if x:
                L.append(f"| {fam} | {_s(x['cold_wall_s'])} | {_s(x['z_cached_wall_s'])} | {x['z_cache_saving_share']:.0%} | "
                         f"{x['score_cache_hits']} / {x['score_cache_lookup_s'] * 1e3:.2f} ms | {x['identical_scores']} | "
                         f"{x['z_cache_bytes'] / 1e6:.0f} |")
        L.append("\nCache Z oszczędza tylko czas generatora; cztery oceny i tak trzeba policzyć. Cache wyniku "
                 "(ten sam zakres: Oracle, BASE+, referencja, metryka, przesunięcia) eliminuje ocenę całkowicie; w "
                 "badaniu metod używam go tylko w obrębie jednego study (duplikaty kanoniczne).")
    s = cost.get("summary") or cost4.summarize(cost, cfg)
    L.append("\n## 8. Kolejność: od najdroższego do najtańszego\n")
    L.append("Reguła (zapisana w configu przed analizą jakości): koszt = czas ścienny próby 100 / 100 przy "
             f"{W} workerach. Dla każdego generatora liczę medianę z czterech przypadków (2 Oracle × BASE/BASE+), "
             "sortuję malejąco, a remisy rozstrzyga stały identyfikator generatora.\n")
    cids = list(cost["cases"])
    L.append("| Pozycja | Gen. | " + " | ".join(cids) + " | mediana [s/ocena] |")
    L.append("| --- | --- | " + " | ".join("---" for _ in cids) + " | --- |")
    for i, fam in enumerate(s["order_slowest_first"], 1):
        L.append(f"| {i} | {fam} | " + " | ".join(f"{s['cost_per_eval_parallel_s'][fam].get(c, float('nan')):.3f}"
                                                for c in cids) + f" | **{s['median_cost_s'][fam]:.3f}** |")
    L.append("\nKolejność w poszczególnych przypadkach:\n")
    for cid, r in s["order_per_case"].items():
        L.append(f"- {cid}: " + " > ".join(r))
    stab = stability(s)
    L.append(f"\nStabilność: {stab['text']}\n")
    L.append("## 9. Budżety konfiguracji przy podobnym czasie na generator (propozycje, nie polecenie uruchomienia)\n")
    over = optimizer_overhead(comp) if comp else {}
    meth = {f: rec.get(f, {}).get("method") for f in FAM} if rec else {}
    oh = {f: over.get((f, meth.get(f)), 0.0) for f in FAM} if over else {}
    bud = budgets(cost, cfg, oh)
    L.append("n(T) = (T − przygotowanie etapu − jedna ocena potwierdzenia) / (c + o). c = zmierzony koszt jednej "
             "ukończonej oceny przy równoległym wykonaniu (próba 100); o = czas proponowania i aktualizacji "
             "optymalizatora na ocenę, zmierzony w porównaniu metod dla metody rekomendowanej (mediana); "
             "przygotowanie = I/O + BASE+ + kody X + kontrola + ślad (F0 z cache). Podstawą jest przepustowość, "
             "nie suma czasów workerów.\n")
    for kind in ("BASE", "BASEPLUS_V3"):
        L.append(f"**{kind}** (n konfiguracji na generator; mediana z obu Oracle'i):\n")
        L.append("| Gen. | c [s] | o [s] | 10 min | 30 min | 60 min | RSS [GB] |")
        L.append("| --- | --- | --- | --- | --- | --- | --- |")
        for fam in s["order_slowest_first"]:
            xs = [bud[(c, fam)] for c in cids if c.endswith("/" + kind) and (c, fam) in bud]
            if not xs:
                continue
            L.append(f"| {fam} | {_med([x['c'] for x in xs]):.3f} | {_med([x['o'] for x in xs]):.3f} | "
                     + " | ".join(str(int(_med([x['n'][T] for x in xs]))) for T in T_MIN)
                     + f" | {max(x['rss'] for x in xs):.2f} |")
        L.append("")
    preps = [bud[k]["prep"] for k in bud]
    L.append(f"Czas całej sekwencji 9 generatorów ≈ 9·T + przygotowania 9 etapów ({_s(_med(preps))} s mediana na "
             "etap, z F0 z cache; zimne F0 dla nowego BASE+ kosztuje dodatkowo czas z §2). Wychodzi około 1 h 30 min, "
             "4 h 30 min lub 9 h na Oracle'a dla T = 10/30/60 min, przy 8 workerach i RAM jak w kolumnie RSS. "
             "Dla 25 Oracle'i to 25× więcej przy pracy sekwencyjnej. Tańsze generatory dostają więcej konfiguracji "
             "wyłącznie z mierzonego kosztu; nie dodaję mnożnika „każdy następny dwa razy więcej”. W rzeczywistym "
             "fitowaniu BASE+ rośnie, a koszt oceny rośnie z liczbą kolumn X (różnica BASE → BASE+ w §4). Prognozę "
             "etapu można zaktualizować z jego BASE+; zmianę trzeba zapisać, a cel optymalizacji pozostaje bez zmian.\n")
    return "\n".join(L), bud


def stability(s):
    per = s["cost_per_eval_parallel_s"]
    order = s["order_slowest_first"]
    ranks = {cid: r for cid, r in s["order_per_case"].items()}
    moves = {f: [r.index(f) + 1 for r in ranks.values() if f in r] for f in order}
    spread = {f: max(v) - min(v) for f, v in moves.items() if v}
    unstable = [f for f, d in spread.items() if d >= 2]
    txt = ("pozycje w przypadkach: " + ", ".join(f"{f} {min(moves[f])}–{max(moves[f])}" for f in order)
           + ". " + ("Kolejność jest stabilna (żaden generator nie przesuwa się o 2 lub więcej pozycji)."
                     if not unstable else
                     f"Niestabilne (przesunięcie ≥ 2 pozycji między przypadkami): {', '.join(unstable)}; "
                     "kolejność tych generatorów to wariant, a nie precyzyjny ranking. Wariant alternatywny: "
                     "kolejność z przypadków BASE+ (bliższa późniejszym etapom).") )
    return {"moves": moves, "unstable": unstable, "text": txt}


def opt_report(cfg, comp, tab, rec, ext, oracles, families):
    c = cfg["comparison_v4"]
    L = []
    L.append("# Generatory cech v4 — porównanie optymalizatorów: losowe + perturbacje, TPE, GA\n")
    L.append(f"Wygenerowano z checkpointów `data/results/featgen/v4/compare` (`featgen/report4.py`), commit bazowy "
             f"`{_head()}`. Metryka `{metric4.METRIC4_VERSION}`: wszystkie metody dostają ten sam score_v4, tę samą "
             "przestrzeń, kanonizację i te same trzy przesunięcia w danym przypadku Oracle+BASE+. Komenda: "
             "`PYTHONPATH=src .venv/Scripts/python.exe -m trilevel_v1.featgen.compare4`.\n")
    L.append("## 1. Ustawienia\n")
    o = cfg["optimizers"]
    L.append(f"- **Losowe + perturbacje** (kod v3 `tpe3._rand_raw` / `_mutate_raw`): faza 0 to {o['random_refine']['n_random']} "
             f"losowych konfiguracji, z czego pierwsze {o['shared_start']} to wspólny start. Potem rundy: "
             f"{o['random_refine']['top']} najlepszych × {o['random_refine']['per_top']} perturbacje (σ "
             f"{o['random_refine']['sigma']} w log dla okresów, kategorie z p {o['random_refine']['p_cat']}). Partia = faza.")
    L.append(f"- **TPE** (Optuna {o['tpe']['optuna_version']}): multivariate, group, constant liar, "
             f"n_ei_candidates {o['tpe']['n_ei_candidates']}, n_startup {o['tpe']['n_startup']} (= wspólny start), "
             f"partie po {o['tpe']['batch']}. Sampler jest odtwarzany co partię z seeda (deterministyczne ask/tell); "
             "ten koszt wchodzi do czasu.")
    pops = ", ".join(f"{f} {opt4.ga_pop_size(f, cfg)}" for f in families)
    L.append(f"- **GA** (pymoo {o['ga']['pymoo_version']}, definicja z `5min_up_down_pred/fit_indicators.py`): "
             "MixedVariableGA, MixedVariableSampling, RandomSelection, FitnessSurvival, SBX(eta 3), PM(eta 7) z "
             "RoundingRepair dla liczb całkowitych, UX i ChoiceRandomMutation dla kategorii oraz eliminacja duplikatów. "
             f"Populacja według reguły źródła (base_pop_size {o['ga']['base_pop_size']} × wielkość przestrzeni / "
             f"średnia): {pops}; potomstwo = populacja. Liczby całkowite są liniowe, jak w źródle. Zakończenie: "
             "budżet unikalnych ocen zamiast tolerancji źródła. Minimalizuje −score_v4; znak sprawdza test.")
    L.append(f"- Seedy {c['seeds']}. Seed zmienia tylko propozycje, a nie dane, metrykę ani przesunięcia. Wspólny "
             "start (32 konfiguracje) dla losowania i TPE; GA ma własną, naturalną populację startową.")
    L.append(f"- Budżety: {c['budgets']} unikalnych poprawnych ocen (prefiksy jednego przebiegu), {c['workers']} "
             "workerów, jedno study naraz. Rozszerzenie do 1024 tylko według zamrożonej reguły (§5).")
    L.append("- Potwierdzenie zwycięzcy każdego study przy 128/256/512 liczę na bloku potwierdzającym z trzema "
             "innymi przesunięciami. Nie trafia do optymalizatora; to ocena metod, nie test końcowy.\n")
    L.append("## 2. Najlepszy score_v4 względem liczby unikalnych ocen (mediana [min–max] z 3 seedów)\n")
    for oo in oracles:
        L.append(f"### {oo} / BASE\n")
        L.append("| Gen. | Metoda | 32 | 64 | 128 | 256 | 512 | potwierdzenie zwycięzcy @512 (mediana [min–max]) |")
        L.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for fam in families:
            for m in METHODS:
                e = tab.get((oo, fam, m))
                if not e:
                    continue
                cells = []
                for n in (32, 64, 128, 256, 512):
                    v = [best_at(r, n) for r in e["runs"]]
                    v = [x for x in v if x is not None]
                    cells.append(f"{_f(_med(v))} [{_f(min(v))}–{_f(max(v))}]" if v else "—")
                cf = [x for x in e["conf"].get(512, []) if x is not None]
                L.append(f"| {fam} | {MNAME[m]} | " + " | ".join(cells) + " | "
                         + (f"{_f(_med(cf))} [{_f(min(cf))}–{_f(max(cf))}]" if cf else "—") + " |")
        L.append("")
    L.append(f"Wykresy przebiegów (każda linia = jeden seed): " + ", ".join(
        f"[{oo} vs n](featgen_v4_export/curves_{oo}_n.png), [{oo} vs czas](featgen_v4_export/curves_{oo}_t.png)"
        for oo in oracles) + ".\n")
    L.append("## 3. Najlepszy score_v4 względem całego czasu wyszukiwania\n")
    L.append("Czas ścienny study obejmuje proponowanie (z odtwarzaniem samplera), ocenę partii z oczekiwaniem na "
             "najwolniejszą konfigurację, duplikaty i zapis checkpointu, przy tych samych 8 workerach. Wartość w "
             "komórce to najlepszy wynik osiągnięty do danego czasu (mediana z 3 seedów; „—”, gdy żaden seed nie miał "
             "jeszcze wyniku).\n")
    for oo in oracles:
        L.append(f"### {oo} / BASE\n")
        tps = (60, 180, 600, 1800, 3600)
        L.append("| Gen. | Metoda | " + " | ".join(f"{t // 60} min" for t in tps) + " | czas do 512 (mediana) [s] | "
                 "unik. oc./s | propose+tell [s] | bezczynność workerów | duplikaty / odrzucone |")
        L.append("| --- | --- | " + " | ".join("---" for _ in tps) + " | --- | --- | --- | --- | --- |")
        for fam in families:
            for m in METHODS:
                e = tab.get((oo, fam, m))
                if not e:
                    continue
                cells = [_f(_med([best_by_time(r, t) for r in e["runs"]])) for t in tps]
                t512 = _med(e["time"].get(512, []))
                L.append(f"| {fam} | {MNAME[m]} | " + " | ".join(cells) + f" | {_s(t512)} | "
                         f"{(512 / t512) if t512 else 0:.2f} | {_s(_med(e['propose_tell']))} | "
                         f"{e['idle_share']:.0%} | {_med(e['duplicates']):.0f} / {_med(e['rejected']):.0f} |")
        L.append("")
    L.append("## 4. Rekomendacja per generator\n")
    L.append("Reguła: lider = metoda z najwyższą medianą najlepszego score_v4 przy 512 ocenach. „Wyraźna”: ten sam "
             "lider w obu Oracle'ach, a jego najgorszy seed jest nie gorszy od najlepszego seeda każdej innej metody. "
             "„Słaba”: ten sam lider według mediany, ale rozrzuty seedów się nakładają. „Niejednoznaczna”: różni "
             "liderzy; wtedy wybór po łącznej medianie, z niską pewnością. Nie ogłaszam przewagi na podstawie "
             "pojedynczego seeda.\n")
    L.append("| Gen. | Metoda rekomendowana | Pewność | liderzy (per Oracle) | łączna mediana @512: " + " / ".join(MNAME[m] for m in METHODS)
             + " | koszt c [s/ocena] | przebieg (mediana lidera 128 → 256 → 512) |")
    L.append("| --- | --- | --- | --- | --- | --- | --- |")
    for fam in families:
        r = rec.get(fam)
        if not r:
            continue
        curve_ = []
        for n in (128, 256, 512):
            v = []
            for oo in oracles:
                e = tab.get((oo, fam, r["method"]))
                if e and n in e["best"]:
                    v += e["best"][n]
            curve_.append(_f(_med(v)))
        costs = [x for (oo, f, m), e in tab.items() if f == fam for x in
                 [e["time"].get(512, [None])[0] and _med(e["time"][512]) / 512]]
        L.append(f"| {fam} | **{MNAME[r['method']]}** | {r['confidence']} | {', '.join(MNAME[x] for x in r['leaders'])} | "
                 + " / ".join(_f(r["pooled_median"].get(m)) for m in METHODS)
                 + f" | {_f(_med(costs), 3)} | {' → '.join(curve_)} |")
    L.append("")
    if ext:
        L.append("## 5. Rozszerzenie do 1024\n")
        L.append(f"Reguła (zamrożona): {c['extend_rule']}\n")
        L.append("| Oracle | Gen. | rozszerzyć | powód | lider / drugi | wzrost lidera 256→512 | mediany @512 | rozrzut seedów @512 |")
        L.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for e in ext["cases"]:
            L.append(f"| {e['oracle']} | {e['family']} | {'tak' if e['extend'] else 'nie'} | {e['reason'] or '—'} | "
                     f"{MNAME[e['lead']]} / {MNAME[e['second']]} | {_f(e['growth_256_512'])} | "
                     + ", ".join(f"{MNAME[m]} {_f(v)}" for m, v in e["median_512"].items()) + " | "
                     + ", ".join(f"{_f(v)}" for v in e["seed_range_512"].values()) + " |")
        L.append("")
        ex_rows = [(o_, f_, m_) for (o_, f_, m_), e in tab.items() if 1024 in e["best"]]
        if ex_rows:
            L.append("| Oracle | Gen. | Metoda | @512 | @1024 (mediana [min–max]) | potwierdzenie @1024 |")
            L.append("| --- | --- | --- | --- | --- | --- |")
            for o_, f_, m_ in sorted(ex_rows):
                e = tab[(o_, f_, m_)]
                v = e["best"][1024]
                cf = [x for x in e["conf"].get(1024, []) if x is not None]
                L.append(f"| {o_} | {f_} | {MNAME[m_]} | {_f(_med(e['best'][512]))} | {_f(_med(v))} [{_f(min(v))}–{_f(max(v))}] | "
                         f"{_f(_med(cf)) if cf else '—'} |")
            L.append("")
    bp = cfg["comparison_v4"]["baseplus_check"]
    tb = comp_table(comp, cfg, bp["case"], [bp["oracle"]], bp.get("families_selected", []))
    if tb:
        L.append("## 6. Sprawdzenie na większym BASE+ (f4_h0, BASEPLUS_V3)\n")
        L.append(f"Generatory wybrane przed wynikami jakości: {bp.get('selection_rule')}\n")
        L.append("| Gen. | Metoda | BASE: @128 / @256 / @512 (mediana) | BASE+: @128 / @256 / @512 (mediana [min–max] @512) | potwierdzenie @512 BASE+ | czas do 512: BASE / BASE+ [s] |")
        L.append("| --- | --- | --- | --- | --- | --- |")
        for fam in bp.get("families_selected", []):
            for m in METHODS:
                e1, e2 = tab.get((bp["oracle"], fam, m)), tb.get((bp["oracle"], fam, m))
                if not e2:
                    continue
                a = " / ".join(_f(_med(e1["best"].get(n, []))) for n in (128, 256, 512)) if e1 else "—"
                v = e2["best"].get(512, [])
                b = " / ".join(_f(_med(e2["best"].get(n, []))) for n in (128, 256, 512)) + \
                    (f" [{_f(min(v))}–{_f(max(v))}]" if v else "")
                cf = [x for x in e2["conf"].get(512, []) if x is not None]
                L.append(f"| {fam} | {MNAME[m]} | {a} | {b} | {_f(_med(cf)) if cf else '—'} | "
                         f"{_s(_med(e1['time'].get(512, []))) if e1 else '—'} / {_s(_med(e2['time'].get(512, [])))} |")
        rb = recommend(tb, [bp["oracle"]], bp.get("families_selected", []))
        ra = recommend(tab, [bp["oracle"]], bp.get("families_selected", []))
        L.append("\nLider na f4_h0 (mediana @512): " + "; ".join(
            f"{f}: BASE {MNAME[ra[f]['method']] if f in ra else '—'}, BASE+ {MNAME[rb[f]['method']] if f in rb else '—'}"
            for f in bp.get("families_selected", [])) + ".\n")
    L.append("## 7. Ograniczenia porównania\n")
    L.append("- Ograniczony budżet (do 512, wybrane do 1024) i trzy seedy na metodę: to porównanie zbieżności w tym "
             "zakresie, nie dowód globalnego optimum ani przewagi przy innych budżetach.")
    L.append("- score_v4 to ocena na blokach development; potwierdzenie używa innego bloku i innych przesunięć, ale "
             "nadal jest to development, nie test końcowy. Holdout nie był czytany.")
    L.append("- GA ma liniowe kodowanie okresów (jak w źródle), a TPE i losowanie — logarytmiczne. To część "
             "naturalnych definicji metod i wpływa na wynik zwłaszcza dla krótkich okresów.")
    L.append("- Czas zależy od natury partii: TPE ocenia po 8 konfiguracji (synchronizacja), GA całą generację, "
             "losowanie całą fazę. Bezczynność workerów pokazuję osobno.")
    L.append("- Optymalizator może dopasować się do trzech stałych przesunięć. Kontrole na szumie są w raporcie "
             "zbiorczym. Wynik metryki nie jest wynikiem tradingowym Studenta.")
    return "\n".join(L)


def summary_report(cfg, cost, comp, tab, rec, bud, ext, ctrl, links):
    L = []
    L.append("# Generatory cech v4 — wyniki: ocena z trzema przesunięciami, koszty, kolejność, optymalizatory\n")
    L.append(f"Commit bazowy `{_head()}`, metryka `{metric4.METRIC4_VERSION}`, config v4.0. Kontrakt: "
             "[`docs/feature_generators_contract.md`](../docs/feature_generators_contract.md) §18–§24. Szczegóły: "
             "[koszty](feature_generators_v4_costs.md), [stan i wydajność](feature_generators_v4_status_20261109.md), "
             + ("[optymalizatory](feature_generators_v4_optimizers.md), " if tab else "")
             + "[eksport](featgen_v4_export/).\n")
    L.append("## Wnioski prostym językiem\n")
    for x in links:
        L.append(f"- {x}")
    L.append("")
    if ctrl:
        L.append("## Kontrole score_v4 na danych development (BASE)\n")
        L.append("| Oracle | kontrola | n | udział score_v4 > 0 | mediana | p90 | max |")
        L.append("| --- | --- | --- | --- | --- | --- | --- |")
        for o, cc in ctrl.items():
            s = cc["summary"]
            for k in ("copies_exact", "copies_set", "noise_iid_single", "noise_iid_set28", "random_walk_single",
                      "random_walk_set28", "shifted_base_set"):
                q = s.get(k)
                if q:
                    L.append(f"| {o} | {k} | {q['n']} | {q['share_pos']:.0%} | {_f(q['q50'])} | {_f(q['q90'])} | {_f(q['max'])} |")
        L.append("")
        for o, cc in ctrl.items():
            s = cc["summary"]
            L.append(f"- {o}: znana zależność (score_v4 przy szumie k = 0,5 … 32): "
                     + ", ".join(f"{k}: {_f(v)}" for k, v in s["known_dep_score_v4"].items())
                     + f"; monotoniczna: {s['known_dep_monotone']}. Kopie BASE: s0 zawsze 0 "
                     f"({s['copies_exact_s0_all_zero']}), maks. score_v4 kopii {_f(s['copies_exact_score_v4_max'])} "
                     f"(≤ 0 z konstrukcji). Powtórzenie identyczne: {s['repeat_identical']}.")
        L.append("\nNie wymagam, żeby każda losowa kolumna miała score_v4 ≤ 0. Pokazuję rozkład. Dodatni score_v4 "
                 "szumu oznacza, że w tej skończonej próbie s0 przewyższył wszystkie trzy przesunięte oceny; "
                 "optymalizator przeszukujący setki konfiguracji może trafić taki układ. Dlatego dochodzi "
                 "potwierdzenie z innymi przesunięciami na innym bloku.\n")
    L.append("## Testy\n")
    L.append("`tests/test_featgen_v4.py`: wzór score_v4 i znak dla minimalizacji (GA), generator uruchamiany raz "
             "na konfigurację, a cztery oceny dotyczą tego samego zestawu; przesunięcie całej grupy bez zmiany "
             "BASE+/targetów/masek; stałe przesunięcia między kandydatami i metodami, osobne dla potwierdzenia; "
             "powtarzalność, ujemne wyniki bez obcinania, brak premii przy s1..s3 < 0; rozdzielenie zakresów cache "
             "(Oracle, BASE+, referencja/metryka, przesunięcia); restart w połowie partii i w trakcie czterech "
             "wariantów daje te same parametry i score (trzy metody); pełne 28 kolumn RP; brak odczytu danych od "
             "2026-08-01; szybka korekta i binning bitowo równe v3.\n")
    L.append("## Czego ten etap nie robi\n")
    L.append("- Nie trenuje Studentów, nie liczy PnL i nie handluje. score_v4 nie jest wynikiem tradingowym.")
    L.append("- Nie uruchamia sekwencyjnego fitu 25 Oracle'i. Config `fit_v4` zawiera kolejność i budżety 10/30/60 "
             "min z pomiaru kosztów; metody per generator czekają na porównanie. Sterownik `featgen/search4.py` "
             "istnieje, ale nie był uruchamiany ani testowany.")
    L.append("- Nie czyta holdoutu (2026-08-01 … teraz). Wyniki v3 z odczytem holdoutu pozostają nieobowiązujące.")
    return "\n".join(L)


def conclusions(cfg, cost, tab, rec, bud, ext, oracles, families):
    out = []
    if cost:
        s = cost.get("summary") or cost4.summarize(cost, cfg)
        med = s["median_cost_s"]
        o = s["order_slowest_first"]
        out.append(f"**Co jest wolne:** najdroższe pełne oceny to {o[0]} ({med[o[0]]:.2f} s na ocenę przy 8 workerach) "
                   f"i {o[1]} ({med[o[1]]:.2f} s), najtańsze {o[-1]} ({med[o[-1]]:.2f} s). Kolejność od "
                   f"najwolniejszego: {' > '.join(o)}. Czas VP i RP to głównie generator (cztery horyzonty) plus "
                   "biny 28 kolumn × 4 warianty; dla prostych wskaźników dominują korekty, z których duża część jest "
                   "dokładnie odtwarzana z kontroli.")
        b30 = {f: _med([x["n"][30] for (c, ff), x in bud.items() if ff == f and c.endswith("/BASE")]) for f in o}
        out.append("**Ile konfiguracji mieści się w czasie** (jedno study na 8 workerach, mediana obu Oracle'i, bez "
                   "narzutu optymalizatora; równoległe study dają 1,3–1,6× więcej): przy 30 min na generator i BASE: "
                   + ", ".join(f"{f} ≈ {int(b30[f])}" for f in o if b30[f] is not None)
                   + ". 10 min daje około 1/3, a 60 min około 2× tyle (tabela w raporcie kosztów, także dla większego BASE+).")
    if rec:
        parts = [f"{f}: {MNAME[r['method']]} ({r['confidence'].split(' ')[0]})" for f, r in rec.items()]
        cnt = {m: sum(1 for r in rec.values() if r["method"] == m) for m in METHODS}
        out.append("**Która metoda daje lepsze wyniki:** " + "; ".join(parts) + ". Łącznie: "
                   + ", ".join(f"{MNAME[m]} {cnt[m]}" for m in METHODS)
                   + ". Rekomendacja dotyczy budżetu do 512 ocen i tych dwóch Oracle'i.")
    if rec:
        out.append("**Gdzie brakuje dowodów:** tylko 2 Oracle'e i 3 seedy; budżety ≤ 512. Potwierdzenie jest "
                   "wielokrotnie używanym blokiem development. score_v4 może być dopasowany do trzech stałych "
                   "przesunięć (rozkład kontroli na szumie).")
    else:
        out.append("**Która metoda jest lepsza: brak rozstrzygnięcia.** Porównanie optymalizatorów wstrzymano na "
                   "polecenie użytkownika po 9 pełnych study (f4_h0, seed 37: MA, MACD, BB × 3 metody) i jednym "
                   "przerwanym; jeden seed nie wystarcza do wniosku. Stan, pomiary wydajności (CPU, równoległe "
                   "study, RAM, GPU) i mniejszy plan: [raport statusu](feature_generators_v4_status_20261109.md).")
        out.append("**Gdzie brakuje dowodów:** rekomendacja metody per generator; większy BASE+ w porównaniu metod; "
                   "drugi Oracle w porównaniu metod. score_v4 może być dopasowany do trzech stałych przesunięć "
                   "(rozkład kontroli na szumie niżej).")
    return out


def freeze_plan(cfg, cost, rec, bud, oracles):
    s = cost.get("summary") or cost4.summarize(cost, cfg)
    p = R / "configs/feature_generators.json"
    c = json.loads(p.read_text(encoding="utf-8"))
    order = s["order_slowest_first"]
    meth = {f: rec[f]["method"] for f in order}
    bvar = {}
    for T in T_MIN:
        bvar[f"{T}min"] = {"minutes_per_generator": T, "unique_valid": {
            f: int(_med([x["n"][T] for (cc, ff), x in bud.items() if ff == f and cc.endswith("/BASE")])) for f in order}}
    c["fit_v4"] = {
        "status": "PLAN (from reports/feature_generators_v4_costs.md and _optimizers.md; not run)",
        "order": order, "order_rule": c["measurement"]["order_rule"],
        "order_stability": stability(s)["text"],
        "methods": meth, "methods_confidence": {f: rec[f]["confidence"] for f in order},
        "methods_rule": "recommendation table of the comparison (median best score_v4 at 512, both Oracles); "
                        "ambiguous -> higher pooled median (low confidence)",
        "seed": 37, "default_variant": None,
        "default_variant_note": "no final T chosen (instruction §7): pass the variant explicitly",
        "budgets": bvar,
        "budget_rule": "unique_valid = (T - stage preparation - one confirmation) / (c + o), c = measured parallel cost "
                       "per evaluation at BASE (median of both Oracles), o = optimizer overhead per evaluation of "
                       "the recommended method; a stage may update its forecast from its own BASE+ (recorded)",
        "acceptance": "score_v4 > 0 and confirmation score_v4 > 0 -> ACCEPTED_V4 (whole set enters BASE+)",
        "campaign": "NOT RUN (25 Oracles): planned per Oracle sequentially with 8 workers"}
    json.dump(c, open(p, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    return c["fit_v4"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze-plan", action="store_true")
    a = ap.parse_args(argv)
    cfg = gen3.config()
    cost = load_cost(cfg)
    comp = load_compare(cfg)
    oracles = cfg["comparison_v4"]["oracles"]
    tab = comp_table(comp, cfg, cfg["comparison_v4"]["case"], oracles, list(FAM))
    rec = recommend(tab, oracles, list(FAM))
    extp = compare4.root(cfg) / "extension.json"
    ext = json.loads(extp.read_text()) if extp.exists() else None
    ctrl = {}
    for o in cfg["measurement"]["oracles"]:
        p = R / cfg["output"]["search_root_v4"] / f"controls_{o}.json"
        if p.exists():
            ctrl[o] = json.loads(p.read_text())
    EXP.mkdir(parents=True, exist_ok=True)
    bud = {}
    if cost:
        md, bud = cost_report(cfg, cost, comp, rec)
        (OUT / "feature_generators_v4_costs.md").write_text(md, encoding="utf-8")
    if a.freeze_plan and cost and rec:
        freeze_plan(cfg, cost, rec, bud, oracles)
        cfg = gen3.config()
    if tab:
        (OUT / "feature_generators_v4_optimizers.md").write_text(
            opt_report(cfg, comp, tab, rec, ext, oracles, list(FAM)), encoding="utf-8")
        figures(tab, cfg, oracles, list(FAM))
        rows = [{"family": f, "method": r["method"], "confidence": r["confidence"],
                 "leaders": "|".join(r["leaders"]), **{f"pooled_median_512_{m}": r["pooled_median"].get(m)
                                                       for m in METHODS}} for f, r in rec.items()]
        if rows:
            pl.DataFrame(rows).write_csv(EXP / "recommendation.csv")
    files = export(cfg, cost, comp)
    con = conclusions(cfg, cost, tab, rec, bud, ext, oracles, list(FAM))
    (OUT / "feature_generators_v4.md").write_text(summary_report(cfg, cost, comp, tab, rec, bud, ext, ctrl, con),
                                                 encoding="utf-8")
    man = {"commit_base": _head(), "metric4": metric4.METRIC4_VERSION,
           "files": {p.name: {"sha256": _sha(p), "bytes": p.stat().st_size}
                     for p in sorted(EXP.glob("*")) if p.name != "manifest.json"}}
    (EXP / "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    print(json.dumps({k: v["bytes"] for k, v in man["files"].items()}, indent=1))


if __name__ == "__main__":
    main()
