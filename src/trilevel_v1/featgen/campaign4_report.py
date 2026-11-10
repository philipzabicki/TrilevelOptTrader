"""Report of the v4 feature-set campaign (reads only the campaign directory; no computation of scores).

    PYTHONPATH=src .venv/Scripts/python.exe -m trilevel_v1.featgen.campaign4_report --copy
        -> copies the small per-Oracle files (selected_features.json, stages.csv, verification.json), the manifest,
           resources and a joint stages table to reports/featgen_v4_campaign/<campaign_id>/
    PYTHONPATH=src .venv/Scripts/python.exe -m trilevel_v1.featgen.campaign4_report --report --sha <full sha>
        -> reports/feature_generators_v4_campaign_<date>.md with GitHub links at that commit
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from datetime import datetime
from pathlib import Path

from . import campaign4, data, gen3

REPO = "https://github.com/philipzabicki/TrilevelOptTrader/blob"


def _load(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def campaign(cfg=None):
    cfg = cfg or gen3.config()
    plan, root = campaign4.write_plan(cfg)
    return cfg, plan, root


def copy_small(cfg=None) -> Path:
    cfg, plan, root = campaign(cfg)
    dst = data.ROOT / "reports" / "featgen_v4_campaign" / plan["campaign_id"]
    rows = []
    for o in plan["oracles_fit"] + [plan["control"]]:
        od = root / "oracles" / o
        for f in ("selected_features.json", "stages.csv", "verification.json"):
            if (od / f).exists():
                (dst / "oracles" / o).mkdir(parents=True, exist_ok=True)
                shutil.copy2(od / f, dst / "oracles" / o / f)
        if (od / "stages.csv").exists():
            with open(od / "stages.csv", encoding="utf-8") as fh:
                rows += list(csv.DictReader(fh))
    for f in ("manifest.json", "resources.json", "plan.json", "start_measurement.json"):
        if (root / f).exists():
            shutil.copy2(root / f, dst / f)
    if rows:
        with open(dst / "stages_all.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=campaign4.STAGE_COLS)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k, "") for k in campaign4.STAGE_COLS})
    return dst


def _paused_s(od: Path, pauses) -> float:
    """System pauses inside the stage wall times of one Oracle: a batch whose evaluation wall covers a recorded pause
    (>= 90% of its length) -> that pause is subtracted once per affected study."""
    out = 0.0
    for f in od.glob("stage*_*.json"):
        try:
            r = json.loads(f.read_text())
        except Exception:                                    # noqa: BLE001
            continue
        for p in pauses:
            if any(float(e.get("wall_s", 0)) >= 0.9 * p["seconds"] for b in r.get("batches", []) for e in b.get("eval", [])):
                out += p["seconds"]
    return out


def _f(x, nd=4):
    try:
        return f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return "–"


def report(sha: str, cfg=None) -> Path:
    cfg, plan, root = campaign(cfg)
    cid = plan["campaign_id"]
    man = _load(root / "manifest.json") or {}
    res = _load(root / "resources.json") or {"sessions": []}
    sm = _load(root / "start_measurement.json") or {}
    status = _load(root / "status.json") or {}
    rel = f"reports/featgen_v4_campaign/{cid}"
    pauses = (_load(root / "pauses.json") or {}).get("pauses", [])
    L = []
    L.append(f"# Generatory cech v4 — kampania zestawów cech per Oracle (`{cid}`)\n")
    L.append(f"Instrukcja: `{plan['instruction']}`. Specyfikacje i linki: commit `{sha}`. Kontrakt §25, config `fit_v4.campaign`, "
             f"kod `featgen/campaign4.py`, `search4.py`, `study4.py`.\n")
    # ---- summary table
    L.append("## 1. Wynik: 25 zestawów\n")
    L.append("| Oracle | Status | Przyjęte generatory (kolejność) | Pominięte | BASE | Dodane | Razem | Czas etapów [h] | Weryfikacja | Specyfikacja |")
    L.append("| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |")
    tot_valid = 0
    per_gen = {f: [] for f in plan["order"]}
    fallbacks, sessions_max, near = [], 0, []
    for o in plan["oracles_fit"] + [plan["control"]]:
        od = root / "oracles" / o
        spec = _load(od / "selected_features.json")
        ver = _load(od / "verification.json")
        st = _load(od / "state.json")
        if spec is None:
            L.append(f"| {o} | {(st or {}).get('status', 'PENDING')} | – | – | – | – | – | – | – | – |")
            continue
        acc = " → ".join(g["family"] for g in spec["generators"]) or "—"
        sk = ", ".join(s["family"] for s in spec.get("skipped", [])) if o != plan["control"] else "(kontrola)"
        hours = sum(float(s.get("stage_s") or 0) for s in (st or {}).get("stages", {}).values()) / 3600
        hours -= _paused_s(od, pauses) / 3600
        vtxt = ("OK" if ver and ver.get("ok") else ("n/d (kontrola: BASE)" if o == plan["control"] else "BRAK"))
        link = f"[json]({REPO}/{sha}/{rel}/oracles/{o}/selected_features.json)"
        if (od / "stages.csv").exists():
            link += f" · [etapy]({REPO}/{sha}/{rel}/oracles/{o}/stages.csv)"
        L.append(f"| {o} | {spec['status']} | {acc} | {sk} | {spec['n_base']} | {spec['n_added']} | {spec['n_total']} | "
                 f"{_f(hours, 2) if st else '–'} | {vtxt} | {link} |")
        for k, s in (st or {}).get("stages", {}).items():
            run = s.get("runs", {}).get(s.get("exec"), {})
            per_gen[s["family"]].append((o, run.get("n_valid"), s.get("budget"), run.get("duplicates"),
                                         run.get("rejected"), run.get("failed"), s["status"]))
            tot_valid += sum(int(r.get("n_valid") or 0) for r in s.get("runs", {}).values())
            if s.get("exec_fallback"):
                fallbacks.append((o, s["family"], s["exec_fallback"]))
            sessions_max = max(sessions_max, int(run.get("sessions") or 0))
            b = s.get("best") or {}
            v = b.get("verification") or {}
            for nm, x in (("ranking", (v.get("ranking") or {}).get("score_v4")),
                          ("confirm", (v.get("confirm") or {}).get("score_v4"))):
                if x is not None and abs(x) <= 1e-5 + 1e-3 * abs(x):
                    near.append((o, s["family"], nm, x))
    L.append("")
    L.append(f"Kontrola `f0_h0`: K = 0, zero legalnych akcji poza KEEP na wszystkich wierszach calibration → zestaw BASE "
             f"bez wyszukiwania (specyfikacja wskazuje wspólne BASE i jego stan, bez kopii danych).\n")
    # ---- budgets
    L.append("## 2. Budżet wykonany per generator\n")
    L.append("| Generator | Budżet / Oracle | Oracle'e z pełnym budżetem | Poprawne oceny (suma) | Duplikaty | Odrzucone | Błędy generatora | Przyjęty u | Pominięty u |")
    L.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for fam in plan["order"]:
        rows = per_gen[fam]
        B = plan["budgets_unique_valid"][fam]
        full = sum(1 for r in rows if r[1] == B)
        L.append(f"| {fam} | {B} | {full}/24 | {sum(int(r[1] or 0) for r in rows)} | {sum(int(r[3] or 0) for r in rows)} | "
                 f"{sum(int(r[4] or 0) for r in rows)} | {sum(int(r[5] or 0) for r in rows)} | "
                 f"{sum(1 for r in rows if r[6] == 'ACCEPTED_V4')} | {sum(1 for r in rows if r[6] == 'SKIPPED')} |")
    L.append("")
    L.append(f"Poprawne oceny razem (wszystkie przebiegi): **{tot_valid}** (plan: {plan['budget_per_oracle']} × 24 = "
             f"{plan['budget_per_oracle'] * 24}). Pełna macierz Oracle × generator: "
             f"[stages_all.csv]({REPO}/{sha}/{rel}/stages_all.csv).\n")
    L.append(f"Techniczne powtórki: przejścia na cpu-f64 w tej kampanii: {len(fallbacks)}; maks. liczba sesji jednego "
             f"study: {sessions_max} (sesja > 1 = wznowienie po przerwie, bez ponownych ocen).\n")
    if near:
        L.append("Wyniki bliskie zeru (|score_v4| w paśmie tolerancji): " +
                 "; ".join(f"{o} {f} {n} {x:.2e}" for o, f, n, x in near) + "\n")
    # ---- time and resources
    L.append("## 3. Czas, wykonanie, zasoby\n")
    main = [s for s in res["sessions"] if s.get("processes")]
    work = [s for s in main if float(s.get("wall_s") or 0) > 60]
    t0 = min(datetime.fromisoformat(s["started"]) for s in work)
    t1 = max(datetime.fromisoformat(s["ended"]) for s in work)
    tw = (t1 - t0).total_seconds()                     # span of the sessions (sessions 1 and 2 overlapped)
    ps = sum(p["seconds"] for p in pauses)
    L.append(f"Sesje kampanii `{cid}`: {len(main)}; od {t0.isoformat()[:19]}Z do {t1.isoformat()[:19]}Z: czas ścienny **{tw / 3600:.2f} h**, w tym przerwy systemowe "
             f"{ps / 3600:.2f} h → czas pracy **{(tw - ps) / 3600:.2f} h**. Czasy etapów w tabeli §1 są pomniejszone o "
             "przerwy.\n")
    for p in pauses:
        L.append(f"- Przerwa: {p['kind']}, {p['start_utc']} – {p['end_utc']} ({p['seconds'] / 3600:.2f} h): "
                 f"{p['effect']}; {p['action']}.")
    L.append("")
    L.append("| Sesja | Start | Procesy × wątki × Oracle'e | EcoQoS wyłączone | Czas [h] | Kody wyjścia |")
    L.append("| --- | --- | --- | --- | ---: | --- |")
    for i, s in enumerate(main):
        L.append(f"| {i + 1} | {s.get('started', '')[:19]} | {s.get('processes')} × {s.get('workers_per_process', s.get('workers'))}"
                 f" × {s.get('active_per_process', s.get('active_oracles'))} | {(s.get('qos') or {}).get('applied')} | "
                 f"{_f((s.get('wall_s') or 0) / 3600, 2)} | {s.get('exit_codes', '')} |")
    L.append("")
    if sm:
        L.append("Pomiar startowy (ta sama praca RP pierwszych Oracle'i):\n")
        L.append("| Sesja | Ustawienie | Oceny RP/s | CPU % |")
        L.append("| --- | --- | ---: | ---: |")
        for s in sm.get("sessions", []):
            L.append(f"| {s['id']} | {s['setting']} | {s.get('rp_evals_per_s', s.get('finding', ''))} | {s.get('cpu_pct', '')} |")
        L.append("")
    L.append("## 4. Kontrole\n")
    vers = {o: _load(root / "oracles" / o / "verification.json") for o in plan["oracles_fit"]}
    keys = ["schema", "rows", "unique_names", "row_key", "time_grid", "no_holdout_rows", "base_equal", "float64",
            "reproduce_columns", "final_states", "state_continuation", "spec_table_sha256"]
    L.append("| Kontrola | Zaliczone |")
    L.append("| --- | ---: |")
    for k in keys:
        L.append(f"| {k} | {sum(1 for v in vers.values() if v and v['checks'].get(k) is True)}/24 |")
    hr = [v for v in vers.values() if v and v["reads"]["holdout_read"]]
    L.append(f"| odczyt holdoutu (targety tylko calibration, OHLCV/BASE tylko < 2026-08-01) | {'BRAK' if not hr else 'WYKRYTY'} |")
    L.append("")
    L.append(f"Manifest: [manifest.json]({REPO}/{sha}/{rel}/manifest.json) (complete = {man.get('complete')}).\n")
    L.append("## 5. Lokalne artefakty (poza Gitem)\n")
    L.append(f"- katalog kampanii: `{root}`")
    L.append(f"- tabela per Oracle: `{root}\\oracles\\<oracle>\\features_development.parquet`")
    L.append(f"- stany generatorów: `{root}\\oracles\\<oracle>\\generators_state\\*.npz`; stan BASE na końcu development: "
             f"`{root}\\shared\\base_state_dev_end.json`")
    L.append(f"- checkpointy study: `{root}\\oracles\\<oracle>\\stage<i>_<gen>_<exec>.json`\n")
    L.append("## 6. Komendy\n")
    L.append("Wznowienie (dokończy brakujące etapy / eksporty, sprawdza zgodność planu przed pominięciem gotowych):\n")
    L.append("    PYTHONPATH=src .venv/Scripts/python.exe -m trilevel_v1.featgen.campaign4 --run\n")
    L.append("Odtworzenie gotowego zestawu z jego specyfikacji (bez wyszukiwania, porównanie z zapisaną tabelą):\n")
    L.append("    PYTHONPATH=src .venv/Scripts/python.exe -m trilevel_v1.featgen.campaign4 --reproduce f4_h0 [--out plik.parquet]\n")
    L.append("## 7. Zastrzeżenia\n")
    L.append("- Zestawy są wynikiem selekcji wewnętrznej metryki (score_v4) na development; nie mają potwierdzonej wartości "
             "tradingowej ani gwarancji globalnego optimum. Holdout pozostaje zamknięty.")
    L.append("- Targety każdego Oracle'a zależą od przyszłości do końca calibration (z definicji Oracle'a); bloki są "
             "kontrolą stabilności wyszukiwania, nie niezależnym testem.\n")
    out = data.ROOT / "reports" / f"feature_generators_v4_campaign_{datetime.now().strftime('%Y%m%d')}.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--copy", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--sha", default="HEAD")
    a = ap.parse_args(argv)
    if a.copy:
        print(copy_small())
    if a.report:
        print(report(a.sha))


if __name__ == "__main__":
    main()
