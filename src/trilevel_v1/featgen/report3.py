"""Reports of the v3 pilot (reads checkpoints / result JSON only, never recomputes):
  reports/feature_generators_tpe_v3_pilot.md      table per Oracle and generator, shift control, comparison, costs
  reports/feature_generators_metric_v3_controls.md  metric controls on the development data
  reports/featgen_v3_pilot_export/                 trials_<oracle>.csv (one row per told trial, incl. shift replicas),
                                                   comparison_<oracle>_<family>.csv, manifest.json (hashes)
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import polars as pl

from . import common, data, gen3, metric3, search3

R = data.ROOT
OUT_MD = R / "reports/feature_generators_tpe_v3_pilot.md"
OUT_CTRL = R / "reports/feature_generators_metric_v3_controls.md"
OUT_DIR = R / "reports/featgen_v3_pilot_export"
RES = R / "data/results/featgen"


def _f(x, d=4):
    if x is None:
        return "—"
    if isinstance(x, float):
        return f"{x:.{d}g}"
    return str(x)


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


def load(cfg):
    runs = {}
    for o in cfg["data"]["oracles_trial"]:
        s = search3.Search3(o, cfg, log=lambda *a: None)
        p = s.dir / "state.json"
        if not p.exists():
            runs[o] = None
            continue
        st = json.loads(p.read_text())
        studies = {}
        for f in sorted(s.dir.glob("stage*.json")):
            studies[f.stem] = json.loads(f.read_text())
        runs[o] = {"dir": s.dir, "state": st, "studies": studies}
    return runs


def _space_summary(fam, cfg):
    d = gen3.space_description(fam, cfg)
    ps = d["parameters"]
    if fam in ("VP", "RP"):
        per_h = sorted({k.split("_", 1)[1] for k in ps if k.split("_", 1)[0] in gen3.HORIZONS})
        shared = [k for k in ps if k.split("_", 1)[0] not in gen3.HORIZONS]
        fixed = list(d["fixed"])
        return (f"{len(ps)} param.: wspólne {', '.join(shared)}"
                + (f" (+ stałe {', '.join(fixed)})" if fixed else "")
                + f"; per horyzont {', '.join(per_h)}; `all` bez zaniku")
    cat = [k for k, v in ps.items() if v["type"] == "categorical"]
    num = [f"{k} [{v['lo']}, {v['hi']}]{' log' if v.get('log') else ''}" for k, v in ps.items()
           if v["type"] != "categorical"]
    extra = ("; warunkowy slowK_ma_type" if fam == "STOCH" else "")
    return f"{len(ps) + (1 if fam == 'STOCH' else 0)} param.: {', '.join(num)}; kategorie {', '.join(cat)}{extra}"


def export(cfg, runs, comp):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    man = {"generated_on_commit": _head(), "config_version": cfg["version"],
           "config_hash": common.config_hash(cfg), "code_hash_v3": search3.code_hash3(),
           "metric_version": metric3.METRIC_VERSION, "files": {}, "oracles": {}}
    for o, run in runs.items():
        if run is None:
            continue
        rows = []
        for name, rec in run["studies"].items():
            if name.endswith("_randref"):
                continue
            tag = "shift" + name.split("_shift")[1] if "_shift" in name else "real"
            for t in rec["trials"]:
                e = rec["evals"].get(t["key"]) if t["key"] else None
                r = (e or {}).get("result", {}) if t["status"] not in ("DUPLICATE", "REJECTED") else {}
                sch = r.get("schemes", {})
                rows.append({
                    "oracle": o, "stage": rec["stage"], "family": rec["family"], "study": tag,
                    "shift": rec.get("shift", 0), "study_key": rec["study_key"], "trial": t["number"],
                    "batch": t["batch"], "proposal": t["mode"], "state": t["state"], "status": t["status"],
                    "config_key": t["key"], "score": t["value"], "duplicate_of_trial": t.get("duplicate_of"),
                    "L_control": r.get("L_control"), "L_candidate": r.get("L_candidate"),
                    "score_V3": sch.get("ranking1", {}).get("score_block"),
                    "score_V4": sch.get("ranking2", {}).get("score_block"),
                    "z_columns": r.get("z_columns"),
                    "z_kept_V3": sch.get("ranking1", {}).get("z_kept"),
                    "z_kept_V4": sch.get("ranking2", {}).get("z_kept"),
                    "z_splits_V3": sch.get("ranking1", {}).get("z_splits"),
                    "z_splits_V4": sch.get("ranking2", {}).get("z_splits"),
                    "gen_s": r.get("gen_s"), "metric_s": r.get("metric_s"),
                    "reason": t.get("reason"), "params_json": json.dumps(t["params"], sort_keys=True)})
        f = OUT_DIR / f"trials_{o}.csv"
        pl.DataFrame(rows, infer_schema_length=None).write_csv(f)
        man["files"][f.name] = {"sha256": _sha(f), "rows": len(rows)}
        st = run["state"]
        man["oracles"][o] = {"status": st["status"], "versions": st["versions"], "run_dir": str(run["dir"].relative_to(R)),
                             "stages": {k: {"family": v["family"], "status": v.get("status"),
                                            "study_key": v.get("study_key"), "metric_key": v.get("metric_key"),
                                            "base_plus_hash": v.get("base_plus_hash"),
                                            "best_key": v.get("best", {}).get("key")}
                                        for k, v in st["stages"].items()},
                             "state_sha256": _sha(run["dir"] / "state.json")}
    for (o, fam), rec in comp.items():
        f = OUT_DIR / f"comparison_{o}_{fam}.csv"
        pl.DataFrame([{"order": i, "phase": r["phase"], "proposal": r["mode"], "config_key": r["key"],
                       "score": r["value"], "status": r["status"], "parent": r.get("parent"),
                       "params_json": json.dumps(r["params"], sort_keys=True)}
                      for i, r in enumerate(rec["records"])], infer_schema_length=None).write_csv(f)
        man["files"][f.name] = {"sha256": _sha(f), "rows": len(rec["records"])}
    (OUT_DIR / "manifest.json").write_text(json.dumps(man, indent=1, sort_keys=True), encoding="utf-8")
    return man


def _best_so_far(vals, ks=(32, 64, 96, 128)):
    out = {}
    best = None
    for i, v in enumerate(vals, 1):
        if v is not None:
            best = v if best is None else max(best, v)
        if i in ks:
            out[i] = best
    return out


def comparison(cfg, runs):
    c = cfg["comparison"]
    o = c["oracle"]
    run = runs.get(o)
    res = {}
    if run is None:
        return res
    for fam in c["families"]:
        si = cfg["search"]["order"].index(fam)
        f = run["dir"] / f"stage{si}_{fam}_randref.json"
        if f.exists():
            res[(o, fam)] = json.loads(f.read_text())
    return res


def report(cfg, runs, comp, man):
    L = []
    a = L.append
    bench = json.loads((RES / "v3_bench.json").read_text()) if (RES / "v3_bench.json").exists() else None
    a("# Generatory cech v3 — TPE i metryka całych zestawów: pilot techniczny (development)")
    a("")
    a(f"Wygenerowano z checkpointów (`featgen/report3.py`) na commicie bazowym `{_head()}` (plus zmiany tego zadania). Config "
      f"[`configs/feature_generators.json`](../configs/feature_generators.json) v{cfg['version']} (hash "
      f"`{man['config_hash']}`), kod v3 `{man['code_hash_v3']}`, metryka `{man['metric_version']}`. Kontrakt: "
      "[`docs/feature_generators_contract.md`](../docs/feature_generators_contract.md) §11–§17. Kontrole metryki: "
      "[`feature_generators_metric_v3_controls.md`](feature_generators_metric_v3_controls.md). Eksport prób: "
      "[`featgen_v3_pilot_export/`](featgen_v3_pilot_export/) (CSV + `manifest.json` z hashami).")
    a("")
    a("## 0. Status w skrócie")
    a("")
    for o, run in runs.items():
        if run is None:
            a(f"- **{o}**: brak przebiegu.")
            continue
        st = run["state"]
        acc = ", ".join(f"{x['family']} ({len(x['columns'])} kol.)" for x in st["accepted"]) or "brak"
        a(f"- **{o}**: przebieg `{st['status']}`; {st.get('unique_evaluations')} unikalnych ocen; przyjęte "
          f"(technicznie, prowizorycznie): {acc}.")
        for k, g in st["stages"].items():
            sc = g.get("shift_control")
            if sc and g.get("status") == "ACCEPTED_TECHNICAL" and sc["p_emp"] > cfg["shift_control"]["alpha"]:
                a(f"  - Uwaga: {g['family']} przyjęte technicznie, ale techniczna kontrola przesunięć dała p_emp "
                  f"{sc['p_emp']:.2f} (repliki M_b {', '.join(_f(v) for v in sc['M_b'])} przy s {_f(sc['s'])}). "
                  "Pełna reguła z kalibracją odrzuciłaby ten zestaw w tej postaci; 3 repliki to jednak tylko "
                  "rozdzielczość 1/4.")
    a("- **COMPLETE oznacza wyłącznie wykonanie zadeklarowanego przebiegu.** Osobno:")
    a("  - *sprawdzenie metryki*: testy jednostkowe i kontrole na danych (raport kontroli) — wyniki niżej i w raporcie "
      "kontroli; to sprawdzenie zachowania, nie dowód, że metryka mierzy „informację”;")
    a("  - *kalibracja progu*: **niewykonana**. Tło pełnego wyszukiwania liczono technicznie: 3 repliki dla RP przy "
      "f4_h0, rozdzielczość 1/4. Pełny tryb B = 39 nie był uruchamiany, więc akceptacje mają status "
      "`ACCEPTED_TECHNICAL`;")
    a("  - *gotowość dużej kampanii*: konfiguracja i koszt są niżej (§7). Kampanii nie uruchamiano.")
    a("- Nie jest to wybór cech Studenta, test na holdoucie ani potwierdzenie rentowności. Holdout (2026-08-01 … "
      "teraz) nie był czytany: tylko tabela `calibration` i wiersze OHLCV/BASE sprzed 2026-08-01.")
    a("")
    a("## 1. Co mierzy wynik")
    a("")
    a("- Strata `adv-sq-minute-1.0`: L_i = (1/k_i)·Σ_{a legalne} (F−y)², równa waga minut, wiersze bez legalnej akcji "
      "nie-KEEP poza maską. Target bez zmian: y = Q_log(a) − Q_log(KEEP).")
    a("- F0 = deterministyczny hist_gbdt (64 biny, głębokość 4, 150 rund, lr 0,1, bez losowania) na X = [BASE+, "
      "kontekst C], dopasowany na R i zamrożony. Kontrola D_X i kandydat D_XZ to 8 drzew o głębokości 3 na 32 binach, "
      "lr 0,1, λ 1, min. 2000 minut w liściu, krok ≤ 0,01. Obie korekty mają identyczny budżet i reguły; różnią się "
      "wyłącznie dostępem do Z.")
    a("- Role bloków: ranking 1 to R 0–1 → C 2 → V 3; ranking 2 to R 0–2 → C 3 → V 4; potwierdzenie to R 0–3 → C 4 → "
      "V 5 (nie trafia do TPE ani do rankingu).")
    a("- score = (ΣL_kontrola − ΣL_kandydat)/ΣL_kontrola po V3+V4. Wynik 0,03 oznacza 3% mniej błędu niż korekta "
      "kontrolna w tej ocenie, a nie PnL. To przyrostowa użyteczność dla tej klasy korekt, nie dowód informacji "
      "niewyprowadzalnej z X.")
    a("- Kandydat to cała konfiguracja generatora: wszystkie wyjścia, a dla VP/RP 4 horyzonty (28 kolumn przy "
      "domyślnym neighbor_bins). Po akceptacji cały zestaw wchodzi do BASE+.")
    a("")
    a("## 2. Generatory i przestrzenie TPE")
    a("")
    t = cfg["search"]["tpe"]
    pg = cfg["search"]["per_generator"]
    a(f"Optymalizator: Optuna {cfg['search']['optuna_version']} `TPESampler(multivariate={t['multivariate']}, "
      f"group={t['group']}, constant_liar={t['constant_liar']}, n_ei_candidates={t['n_ei_candidates']}, "
      f"n_startup_trials={pg['n_startup']})`. Partie po {pg['batch']} prób, do {cfg['search']['workers']} wątków, "
      f"seed {cfg['search']['seed']} (sampler partii b etapu s: `SeedSequence([37, s, b])`), budżet "
      f"{pg['unique_valid']} unikalnych poprawnych konfiguracji na generator i Oracle (limit techniczny). Pierwsze "
      f"{pg['n_startup']} prób z zakończonym wynikiem to losowanie startowe samego samplera, dalej propozycje TPE. "
      "Każdy generator ma nowe study; nic nie przechodzi między generatorami ani Oracle'ami.")
    a("")
    a("| Etap | Generator | Plik / klasa | Przestrzeń TPE | Kolumny konfiguracji |")
    a("| --- | --- | --- | --- | --- |")
    files = {"VP": "gen3.VolumeProfile4 (4 × profiles.VolumeProfile)", "RP": "gen3.ReactionProfile4 (4 × profiles.ReactionProfile)"}
    for si, fam in enumerate(cfg["search"]["order"]):
        ncol = "4 × (2·neighbor_bins + 3) = 20/28/36" if fam == "VP" else             str(len(gen3.outputs(fam, gen3.source_default(fam) if fam == "RP" else {})))
        a(f"| {si} | {fam} | `{files.get(fam, 'indicators.' + ('MADIST' if fam == 'MA' else fam))}` | "
          f"{_space_summary(fam, cfg)} | {ncol} |")
    a("")
    a("VP: wspólne neighbor_bins; per horyzont step [1, 400] log, local_window [1, 8], sigma_divisor [2, 8], "
      "min_sigma [0,5, 10], half_life short [30, 4320], medium [4321, 21600], long [21601, 200000] (log). RP: wspólne "
      "bin_size [1, 200] log i neighbor_bins [0, 6]; wick_power = distance_power = 1 i min_reaction_strength = 0 jak "
      "w źródle; per horyzont local_window [4, 128] i half_life short [30, 720], medium [721, 10080], long "
      "[10081, 200000] (log). Rozłączne zakresy zachowują znaczenie nazw horyzontów; `all` ma zawsze zanik 1. "
      "Zgodność pakietu ze źródłem (domyślne VP 1440/10080/43200/all, RP 60/3600/20000/all oraz wariant z innymi "
      "parametrami per horyzont) jest bitowa: `tests/test_featgen_v3.py::test_vp_rp_package_equals_source_all_horizons`.")
    a("")
    for o, run in runs.items():
        if run is None:
            continue
        st = run["state"]
        a(f"## 3.{list(runs).index(o) + 1} Oracle {o} — sekwencja etapów")
        a("")
        a("Czas etapu obejmuje F0 (jeśli nie było w cache), study, potwierdzenie i ewentualne repliki przesunięć. "
          "„Plan” to budżet unikalnych poprawnych konfiguracji; „prop.” to wszystkie propozycje samplera, także "
          "duplikaty i propozycje ponad budżet w ostatniej partii.")
        a("")
        a("| Etap | Gen. | Plan / wykonane unikalne | Losowe / TPE | Duplikaty / odrzucone / błędy | Kolumny Z | "
          "BASE+ przed → po | Czas etapu [s] |")
        a("| --- | --- | --- | --- | --- | --- | --- | --- |")
        cols_before = None
        for si, fam in enumerate(cfg["search"]["order"]):
            g = st["stages"].get(str(si))
            if not g:
                a(f"| {si} | {fam} | — | — | — | — | — | — |")
                continue
            c = g.get("counts", {})
            nb = g.get("base_plus_columns")
            add = len(g["best"]["columns"]) if g.get("status", "").startswith("ACCEPTED") else 0
            zc = len(g["best"]["columns"]) if g.get("best") else "—"
            hz = " (4 horyzonty)" if fam in ("VP", "RP") and g.get("best") else ""
            a(f"| {si} | {fam} | {pg['unique_valid']} / {c.get('unique_valid')} (prop. {c.get('proposed')}) | "
              f"{c.get('startup_random_trials')} / {c.get('tpe_trials')} | {c.get('duplicates')} / "
              f"{c.get('rejected')} / {c.get('errors')} | {zc}{hz} | {nb} → {nb + add if nb is not None else '—'} | "
              f"{_f(g.get('stage_s'), 4)} |")
        a("")
        a("| Etap | Gen. | L kontrola V3 / V4 | L kandydat V3 / V4 | score V3 / V4 | score | potwierdzenie V5 | "
          "tło (repliki) | status |")
        a("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for si, fam in enumerate(cfg["search"]["order"]):
            g = st["stages"].get(str(si))
            if not g or "best" not in g:
                a(f"| {si} | {fam} | — | — | — | — | — | — | {g.get('status') if g else '—'} |")
                continue
            sch = g["best"]["result"]["schemes"]
            conf = g["best"]["confirm"]
            sc = g.get("shift_control")
            bg = (f"p_emp {sc['p_emp']:.2f}, M_b {', '.join(_f(v) for v in sc['M_b'])} (techn.)" if sc else "brak")
            a(f"| {si} | {fam} | {_f(sch['ranking1']['L_control'], 6)} / {_f(sch['ranking2']['L_control'], 6)} | "
              f"{_f(sch['ranking1']['L_candidate'], 6)} / {_f(sch['ranking2']['L_candidate'], 6)} | "
              f"{_f(sch['ranking1']['score_block'])} / {_f(sch['ranking2']['score_block'])} | "
              f"**{_f(g['best']['score'])}** | {_f(conf['score'])} | {bg} | `{g['status']}` |")
        a("")
        a("Najlepsze konfiguracje (kanoniczne parametry; dla przyjętych cały zestaw kolumn wszedł do BASE+):")
        a("")
        for si, fam in enumerate(cfg["search"]["order"]):
            g = st["stages"].get(str(si))
            if not g or "best" not in g:
                continue
            b = g["best"]
            zu = sorted(set(b["result"]["schemes"]["ranking1"]["z_used"]) | set(b["result"]["schemes"]["ranking2"]["z_used"]))
            short = [z.split("_", 2)[2] for z in zu]
            a(f"- **{si} {fam}** (`{b['key']}`, próba #{b['number']}, {g['status']}; {g.get('reason')}): "
              f"`{json.dumps(b['params'], sort_keys=True)}`; kolumny Z użyte przez korektę w V3/V4: "
              f"{', '.join(short) if short else 'żadna'}.")
        a("")
    a("## 4. Kontrola całego wyszukiwania (przesunięcia, techniczna)")
    a("")
    tech = cfg["shift_control"]["technical"]
    for o, run in runs.items():
        if run is None:
            continue
        for si, g in run["state"]["stages"].items():
            if "shift_control" not in g:
                continue
            sc = g["shift_control"]
            reps = g["shift_replicas"]
            a(f"{o}, etap {si} {g['family']}: {sc['replicas']} repliki pełnego wyszukiwania TPE "
              f"({pg['unique_valid']} unikalnych konfiguracji każda), wspólne przesunięcie wszystkich 28 kolumn Z "
              "o o_b wierszy dev (kołowo, maska NaN przesuwa się z wartościami), X, targety i maski stałe.")
            a("")
            a("| Replika | Przesunięcie [wiersze] | M_b (max score repliki) | unikalne / duplikaty | czas [s] |")
            a("| --- | --- | --- | --- | --- |")
            for b, r in sorted(reps.items(), key=lambda kv: int(kv[0])):
                a(f"| {b} | {r['shift']} | {_f(r['M_b'])} | {r['counts']['unique_valid']} / {r['counts']['duplicates']} | "
                  f"{_f(r['seconds'], 4)} |")
            a("")
            a(f"Wynik rzeczywisty s = {_f(sc['s'])}; p_emp = (1 + #{{M_b ≥ s}})/(B + 1) = {sc['p_emp']:.3f}, "
              f"rozdzielczość {sc['resolution']:.2f}. To test działania i kosztu, nie kalibracja progu (pełny tryb: "
              f"B = {cfg['shift_control']['replicas_full']}, α = {cfg['shift_control']['alpha']}).")
            a("")
    a(f"Konfiguracja: `shift_control.technical` = {tech['replicas']} repliki dla {tech['family']} przy {tech['oracle']}.")
    a("")
    a("## 5. TPE a losowanie z perturbacjami (ta sama metryka, ten sam budżet unikalnych ocen)")
    a("")
    rr = cfg["comparison"]["random_refine"]
    res_cmp = []
    a(f"Losowanie z perturbacjami w stylu v2, przeskalowane do budżetu TPE: {rr['n_random']} losowych, potem "
      f"{rr['rounds']} rundy po {rr['top']} najlepszych × {rr['per_top']} perturbacje (log-normalne σ {rr['sigma']}, "
      f"kategorie z p {rr['p_cat']}). Ta sama referencja i metryka etapu co study TPE.")
    a("")
    a("| Oracle / generator | Metoda | najlepszy po 32 / 64 / 96 / 128 unikalnych | unikalne | czas ścienny ocen [s] | "
      "w tym ask/tell [s] |")
    a("| --- | --- | --- | --- | --- | --- |")
    for (o, fam), rec in comp.items():
        si = cfg["search"]["order"].index(fam)
        g = runs[o]["state"]["stages"][str(si)]
        stu = runs[o]["studies"][f"stage{si}_{fam}"]
        vals = []
        seen = set()
        for tt in stu["trials"]:
            if tt["status"] in ("DUPLICATE", "REJECTED") or tt["key"] in seen:
                continue
            seen.add(tt["key"])
            vals.append(tt["value"])
        bt = _best_so_far(vals)
        wall_tpe = (g.get("search_s") or 0) - g.get("metric_timing", {}).get("init_s", 0)
        a(f"| {o} / {fam} | TPE | {' / '.join(_f(bt.get(k)) for k in (32, 64, 96, 128))} | {len(vals)} | "
          f"{_f(wall_tpe, 4)} | {_f(stu['ask_tell_s'], 3)} |")
        rv = [r["value"] for r in rec["records"]]
        br = _best_so_far(rv)
        a(f"| {o} / {fam} | losowe + perturbacje | {' / '.join(_f(br.get(k)) for k in (32, 64, 96, 128))} | "
          f"{len(rv)} | {_f(rec['wall_s'], 4)} | — |")
        tb, rb = bt.get(128), br.get(128)
        if tb is not None and rb is not None:
            res_cmp.append(f"{fam}: TPE {_f(tb)} vs losowe + perturbacje {_f(rb)}")
    a("")
    if res_cmp:
        a("W tym pilocie po 128 unikalnych ocenach: " + "; ".join(res_cmp) + ". TPE nie dał tu lepszego maksimum niż "
          "losowanie z perturbacjami. Czas ścienny TPE jest dłuższy, bo partie po 8 prób synchronizują wątki i "
          "dochodzi ask/tell, a losowanie ocenia całe fazy naraz (80 i po 24 konfiguracje).")
        a("")
    a("Porównanie dotyczy jednego Oracle'a, jednego seeda i dwóch generatorów. Nie dowodzi przewagi żadnej metody, "
      "zbieżności ani optimum globalnego. Nie porównuję wyników nowej metryki ze starym stumpem.")
    a("")
    a("## 6. Koszt (pomiar)")
    a("")
    if bench:
        ev = bench["evaluate"]
        a(f"Maszyna: {bench['machine']}; Python {bench['python']}, NumPy {bench['versions']['numpy']}, Numba "
          f"{bench['versions']['numba']}, Optuna {bench['versions']['optuna']}. Etap 0 f4_h0 (X = {bench['x_columns']} "
          f"kolumn). Komenda: `PYTHONPATH=src .venv/Scripts/python.exe benchmarks/featgen_v3_bench.py` → "
          "`data/results/featgen/v3_bench.json`.")
        a("")
        t = bench["stage_metric_timing"]
        a(f"- Referencja F0 (3 schematy, zimno): {t['reference_s']:.1f} s; z cache {bench['stage_metric_cached_timing']['reference_s']:.1f} s. "
          f"Kody X: {t['x_codes_s']:.2f} s. Korekty kontrolne D_X (3 schematy): {t['control_s']:.2f} s.")
        a("- Ocena jednej konfiguracji (mediana 2 powtórzeń po rozgrzaniu JIT, 1 wątek):")
        a("")
        a("| Konfiguracja | kolumny | generator [s] | metryka (2 schematy) [s] | razem [s] |")
        a("| --- | --- | --- | --- | --- |")
        for k, v in ev.items():
            a(f"| {k} | {v['columns']} | {v['gen_s_median']:.2f} | {v['metric_s_median']:.2f} | {v['total_s_median']:.2f} |")
        a("")
        bw = bench["batch8_wall_s"]
        a(f"- Partia 8 konfiguracji, czas ścienny przy 1/4/8 wątkach: MA {bw['MA_w1']:.1f}/{bw['MA_w4']:.1f}/{bw['MA_w8']:.1f} s, "
          f"VP {bw['VP_w1']:.1f}/{bw['VP_w4']:.1f}/{bw['VP_w8']:.1f} s, RP {bw['RP_w1']:.1f}/{bw['RP_w4']:.1f}/{bw['RP_w8']:.1f} s.")
        a(f"- TPE ask/tell dla 128 prób VP (16 partii, sampler odtwarzany co partię): {bench['tpe_ask_tell_VP_128_s']:.1f} s.")
        a(f"- Szczyt RSS benchmarku: {bench['peak_rss_gb']:.2f} GB. GPU: nieużywane i niemierzone. Praca na kandydata to "
          "histogramy na około 110 tys. minut × (X + Z) kolumn uint8; równoległość jest po kandydatach (wątki, kernele "
          "Numba `nogil`). Wariant GPU nie został zaimplementowany ani zweryfikowany.")
    a("")
    for o, run in runs.items():
        if run is None:
            continue
        st = run["state"]
        a(f"- Pilot {o}: koszty sumaryczne {json.dumps(st.get('costs'))}; szczyt RSS {st.get('peak_rss_gb')} GB; "
          f"czas sesji {_f(st.get('wall_s_session'), 5)} s.")
    a("")
    a("## 7. Duża kampania (nie uruchamiana)")
    a("")
    camp = cfg["campaign"]
    if bench:
        ev = bench["evaluate"]
        per_simple = ev["MA_KAMA367"]["total_s_median"]
        per_vp = ev["VP_source_default"]["total_s_median"]
        per_rp = ev["RP_source_default"]["total_s_median"]
        eff = {"simple": bench["batch8_wall_s"]["MA_w8"] / 8, "VP": bench["batch8_wall_s"]["VP_w8"] / 8,
               "RP": bench["batch8_wall_s"]["RP_w8"] / 8}
        n = camp["unique_valid_per_generator"]
        per_oracle = 7 * n * eff["simple"] + n * eff["VP"] + n * eff["RP"]
        a(f"Konfiguracja gotowa w configu (`campaign`): wszystkie Oracle'e rejestru, {n} unikalnych konfiguracji na "
          f"generator, kalibracja B = {camp['shift_replicas']} replik. Szacunek z pomiaru (8 wątków, X = 18 kolumn; "
          f"przy większym BASE+ koszt metryki rośnie liniowo z liczbą kolumn): {eff['simple']:.2f} s na prosty "
          f"generator, {eff['VP']:.2f} s na VP, {eff['RP']:.2f} s na RP na konfigurację → około "
          f"{per_oracle / 3600:.1f} h na Oracle bez kalibracji. Kalibracja B = 39 pełnych replik mnoży koszt etapu "
          f"40-krotnie, czyli około {40 * per_oracle / 3600:.0f} h na Oracle. Ponadto przy 10 000 prób TPE (Optuna, "
          "sampler odtwarzany co partię) koszt ask/tell rośnie z liczbą prób i wymaga osobnego pomiaru.")
        a(f"(Jednowątkowo jedna ocena trwa: prosty {per_simple:.2f} s, VP {per_vp:.2f} s, RP {per_rp:.2f} s.) "
          "Zmiana budżetu z 128 na 10 000 wymaga ponownego rozliczenia efektu wyszukiwania (kalibracja przy tym "
          "budżecie).")
    a("")
    a("## 8. Ograniczenia przybliżonej metryki (zapisane osobno, niezależnie od zaliczonych testów)")
    a("")
    for s in LIMITATIONS:
        a(f"- {s}")
    a("")
    a("## 9. Dane i holdout")
    a("")
    a("- Czytane: OHLCV i BASE wiersze [0, 715 032) (do 2026-08-01) oraz tabela targetów `calibration`. "
      "`data.load_targets` odmawia innego okresu; test `test_featgen_v3_search` sprawdza, że przebieg czyta tylko "
      "`calibration`.")
    a("- Holdout 2026-08-01 … teraz pozostaje nienaruszony i nieprzesunięty. Wcześniejsze wyniki z odczytem holdoutu "
      "(pilot 2026-11-08) są nieobowiązujące; ich ponowne dopasowanie na development to osobne zadanie, "
      "nieuruchamiane tutaj.")
    a("- Bloki wewnętrzne development służą do oceny stabilności wyszukiwania. Nie są niezależnym testem: target "
      "każdej minuty zależy od przyszłości do końca calibration, a embargo 1440 min tej zależności nie usuwa.")
    a("")
    OUT_MD.write_text("\n".join(L) + "\n", encoding="utf-8")


LIMITATIONS = [
    "Referencja F0 i małe korekty to jedna klasa modeli (płytkie drzewa histogramowe). Wynik oznacza przyrostową "
    "użyteczność Z dla tej klasy przy tej referencji, a nie informację niewyprowadzalną z X. Złożone przekształcenia "
    "BASE+, których F0 i D_X nie uchwyciły, mogą dawać kandydatowi zasługę.",
    "Kontrola D_X ogranicza przypisywanie Z zasługi za samo „dopasowanie referencji na znanych danych”, ale nie daje "
    "idealnego warunkowania ani informacji wzajemnej.",
    "Płytkie zachłanne drzewa (głębokość 3, 8 drzew) nie gwarantują wykrycia czystych interakcji typu XOR. Ograniczenie "
    "jest zmierzone w raporcie kontroli, nie zaliczone przez samo ustawienie głębokości.",
    "Bloki V3, V4 i V5 to development. Target zależy od przyszłości do końca calibration, a potwierdzenie V5 jest "
    "używane wielokrotnie w adaptacyjnej sekwencji, więc nie stanowi niezależnego testu końcowego.",
    "Wybór maksimum ze 128 konfiguracji zawyża score. Bez pełnej kalibracji tła (B = 39) akceptacje są techniczne i "
    "prowizoryczne. p_emp z 3 replik ma rozdzielczość 0,25 i nie jest testem statystycznym, a przesunięcia kołowe "
    "tylko przybliżają tło dla autokorelacji niestacjonarnego rynku.",
    "Strata kwadratowa odtwarza znak i wielkość przewag w jednostkach logarytmicznych. Nie optymalizuje tradingu "
    "Studenta; ciężkie ogony są raportowane (udział top 1% minut w stracie), nie przycinane.",
    "Kontekst C (stan ścieżki referencyjnej Oracle'a) niesie wiedzę z przyszłości i jest potrzebny do interpretacji "
    "targetu. Nie jest cechą rynkową Studenta.",
    "Wartości korekty (lr 0,1, λ 1, 2000 minut, krok 0,01) i referencji zapisano przed wynikami. Inne wartości to inna "
    "wersja metryki; nie wolno porównywać wyników między wersjami w jednym study.",
]


def controls_report(cfg):
    L = []
    a = L.append
    a("# Kontrole metryki zestawów v3 (development)")
    a("")
    a(f"Wygenerowano z `data/results/featgen/v3_controls_<oracle>.json` (`featgen/controls3.py`) na commicie "
      f"`{_head()}`. Metryka `{metric3.METRIC_VERSION}`, etap 0 (X = BASE + kontekst C), F0 z cache referencji. Testy "
      "jednostkowe: `tests/test_featgen_v3.py` (dane syntetyczne) i `tests/test_featgen_v3_search.py` (dane "
      "development).")
    a("")
    for f in sorted(RES.glob("v3_controls_*.json")):
        c = json.loads(f.read_text())
        s = c["summary"]
        a(f"## Oracle {c['oracle']}")
        a("")
        ms = c["metric"]
        a("| Schemat | R → C → V | minut C / V | L(F=0) V | L(F0) V | L kontrola V | podziały D_X | top 1% minut w L kontroli |")
        a("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for r, v in ms.items():
            a(f"| {r} | {v['R']} → {v['C']} → {v['V']} | {v['C_rows']} / {v['V_rows']} | {_f(v['L_zero_V'], 6)} | "
              f"{_f(v['L_ref_V'], 6)} | {_f(v['L_control_V'], 6)} | {v['control_splits']} | "
              f"{_f(v['tail_share_top1pct_control'], 3)} |")
        a("")
        kd = s["known_dependence_scores"]
        a("| Kontrola | Wynik |")
        a("| --- | --- |")
        a(f"| znana nowa zależność x = r + k·sd·szum, k = {', '.join(kd)} | "
          f"{', '.join(_f(v) for v in kd.values())}; malejąca: {s['known_dependence_monotone']} |")
        a(f"| dokładna kopia każdej kolumny X ({s['copies_n']}) | wszystkie score = 0: {s.get('copies_exact_all_zero')} "
          "(usunięte przez deduplikację kodów) |")
        nz = s.get("copies_nonzero", {})
        a(f"| zestaw {{kopia, 2x + 3, sześcian}} każdej kolumny X | score = 0 dla {s['copies_n'] - len(nz)}/{s['copies_n']}; "
          + ("; ".join(f"`{k}`: {_f(v['score'])} (pozostawione kolumny {v['z_kept']})" for k, v in nz.items()) or "—")
          + " |")
        a(f"| grupa 5 redundantnych wersji vs jedna | {_f(s['redundant_group']['5x'])} vs {_f(s['redundant_group']['1x'])} |")
        for k, lab in (("noise_iid_single", "szum iid, 1 kolumna"), ("noise_iid_set28", "szum iid, zestaw 28 kolumn"),
                       ("random_walk_single", "błądzenie losowe, 1 kolumna"),
                       ("random_walk_set28", "błądzenie losowe, zestaw 28 kolumn"),
                       ("shifted_base_set", "cały BASE przesunięty kołowo (zestaw)")):
            q = s[k]
            a(f"| {lab} | n {q['n']}, udział > 0 {q['share_pos']:.2f}, mediana {_f(q['q50'])}, q90 {_f(q['q90'])}, "
              f"max {_f(q['max'])} |" if q else f"| {lab} | — |")
        fl = s["interaction_flip"]
        a(f"| zależność odwracana przez stronę referencji (kontekst C) | bez odwrócenia {_f(fl['unflipped'])}, z "
          f"odwróceniem {_f(fl['flipped'])} (kontekst: strona referencji long, udział {fl['share_context_true']:.2f}) |")
        x = s["interaction_xor"]
        a(f"| XOR: wzorzec [r>0] / v sama / para (u, v) | {_f(x.get('oracle_sign'))} / {_f(x.get('v_alone'))} / "
          f"{_f(x.get('pair_u_v'))} |")
        a(f"| powtórzenie i liczba wątków | identyczne: {s['repeat_identical']} |")
        a("")
        a(f"Czas kontroli: {c['seconds']:.0f} s.")
        a("")
    a("## Interpretacja")
    a("")
    a("- Dokładne kopie X mają score dokładnie 0: identyczne kody binów (z maską braków) są usuwane z obliczeń, a przy "
      "remisach wygrywa X (stała kolejność kolumn). Przekształcenie rosnące daje te same kody, chyba że zaokrąglenie "
      "zmiennoprzecinkowe scala różne wartości. Przykład: `time_of_day_sin` ma 1280 różnych wartości, m.in. sin(a) i "
      "sin(π − a) różniące się o 1 ulp. Po 2x + 3 zostaje 1141 różnych wartości, po sześcianie 1229, więc kody różnią "
      "się w kilkuset minutach (sprawdzone na wierszach etapu). Taka kopia jest naprawdę zgrubniejsza i jest oceniana; "
      "jej wynik jest pomijalny (rzędu 1e-7) i podany w tabeli.")
    a("- Znana zależność: score maleje wraz z szumem tak długo, jak korekta korzysta z Z. Przy dużym szumie korekta "
      "przestaje używać Z (score dokładnie 0) albo dopasowuje go na C i lekko traci na V (wynik ujemny). Dlatego "
      "ścisła flaga monotoniczności może być fałszywa przy wartościach bliskich zera.")
    a("- Szum iid i błądzenia losowe, także w zestawach 28 kolumn, pokazują, ile score daje sama selekcja podziałów "
      "przy tej klasie korekt. To tło dla pojedynczej oceny; wybór maksimum ze 128 konfiguracji kalibruje dopiero "
      "kontrola całego wyszukiwania (raport pilota §4).")
    a("- XOR: wynik pary w stosunku do wzorca mierzy ograniczenie płytkich, zachłannych drzew. Nie jest to test "
      "zaliczony z definicji.")
    a("")
    OUT_CTRL.write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    cfg = gen3.config_v3()
    runs = load(cfg)
    comp = comparison(cfg, runs)
    man = export(cfg, runs, comp)
    report(cfg, runs, comp, man)
    controls_report(cfg)
    print("wrote", OUT_MD, OUT_CTRL, OUT_DIR)


if __name__ == "__main__":
    main()
