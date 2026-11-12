"""Report of one finished expanding stage (student_expanding_v1): reports/student_expanding_<stage>_<date>.md and a
machine table (.csv, one row per model x fold). Reads the stage artefacts only (plan / comparison / times / fold
inputs / train.json); nothing is trained, no reference is computed, no holdout row is read.

    python -m trilevel_v1.students.market_only.report_stage [--stage stage1] [--date 20261112]"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from .. import common as C
from . import expanding as EX


def _f(x, n=4):
    return "—" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{n}f}"


def _n(x):
    return f"{int(x):,}".replace(",", " ")


def _hm(s):
    s = float(s)
    return f"{int(s // 3600)} h {int(s % 3600 // 60):02d} min" if s >= 3600 else f"{s / 60:.1f} min"


def collect(rd: Path, plan: dict) -> list[dict]:
    out = []
    for f in plan["folds"]:
        for s in plan["specs"]:
            r = json.loads((rd / f"fold{f['fold']}" / s["id"] / "train.json").read_text())
            if not r.get("complete"):
                raise RuntimeError(f"fold {f['fold']} {s['id']}: not complete")
            bv, ss = r["best_validation"], r["stopping"]
            hist = ss["history"]
            cap = "max_epochs" in (ss["stop_reason"] or "")
            last3 = [h["improved"] for h in hist[-3:]]
            eps = r["epochs"]
            out.append({
                "fold": f["fold"], "valid_from": f["valid_utc"][0], "valid_to": f["valid_utc"][1], "id": s["id"],
                "family": s["family"], "W": s["L"], "params": r["params"], "support_rows": r["support_rows"],
                "J": bv["J"], "L_position": bv["L_position"], "F1_TOL5": bv["F1_TOL5"],
                "precision_TOL5": bv["precision_TOL5"], "recall_TOL5": bv["recall_TOL5"],
                "events_ref": bv["events_ref"], "events_pred": bv["events_pred"], "matched": bv["matched_TOL5"],
                "missed": bv["missed_TOL5"], "extra": bv["extra_TOL5"], "rows": bv["rows"],
                "error_rows": bv["error_rows"], "best_epoch": r["best_epoch"], "epochs": r["epochs_done"],
                "stop_reason": ss["stop_reason"], "at_cap": cap, "improved_in_last_3": any(last3) if cap else None,
                "skipped_steps": r["skipped_steps"], "oom_events": r["oom_events"],
                "seconds": r["seconds_total"],
                "train_s": sum(e["train_seconds"] for e in eps), "validation_s": sum(e["validation_seconds"] for e in eps),
                "checkpoint_s": sum(e.get("checkpoint_seconds", 0.0) for e in eps),
                "train_metrics_s": r.get("train_metrics_seconds", 0.0),
                "peak_vram_gb": max((e["peak_vram_gb"] or 0) for e in eps),
                "J_curve": [h["value"] for h in hist], "loss_curve": [e["train_loss_mean"] for e in eps],
                "train_best": r.get("train_metrics_best"), "pred_rows": bv["predicted_class_rows"],
                "confusion": bv["confusion_ref_rows_pred_cols_FLAT_LONG_SHORT"]})
    return out


CSV_COLS = ["fold", "valid_from", "valid_to", "id", "family", "W", "params", "support_rows", "J", "L_position",
            "F1_TOL5", "precision_TOL5", "recall_TOL5", "events_ref", "events_pred", "matched", "missed", "extra",
            "rows", "error_rows", "best_epoch", "epochs", "stop_reason", "at_cap", "improved_in_last_3",
            "skipped_steps", "oom_events", "seconds", "train_s", "validation_s", "checkpoint_s", "train_metrics_s",
            "peak_vram_gb", "train_J_best", "train_L_position_best", "train_F1_TOL5_best", "train_error_rows_best",
            "train_rows_best"]


def later_stage_eta(cfg: dict, plan: dict, rows: list[dict]) -> dict:
    """Profile estimate of the not-yet-approved configs (W32 / W64 L, all S) at the cap and at the measured mean
    epoch count, scaled by the measured / estimated ratio of stage 1 (an estimate; nothing is run)."""
    from . import plan_es as PE
    prof = PE.latest_profile(cfg)
    fr = PE.fold_rows(cfg, cfg["folds"])
    E_cap = int(plan["early_stopping"]["max_epochs"])
    ids1 = [s["id"] for s in plan["specs"]]
    est1 = PE.cost(cfg, prof, fr, ["L"], E_cap, ids=ids1)["per_config_s"]
    ratio, per_epoch = {}, {}
    for sid in ids1:
        rr = [r for r in rows if r["id"] == sid]
        meas_per_epoch = sum(r["seconds"] for r in rr) / sum(r["epochs"] for r in rr) * len(rr)  # s per epoch over folds
        ratio[sid] = meas_per_epoch / (est1[sid] / E_cap)
        per_epoch[sid] = meas_per_epoch
    k = float(np.median(list(ratio.values())))
    E_mean = float(np.mean([r["epochs"] for r in rows]))
    rest = {}
    for size in ("L", "S"):
        ids = [s["id"] for s in prof["specs"] if s["size"] == size and s["id"] not in ids1]
        c = PE.cost(cfg, prof, fr, [size], E_cap, ids=ids)
        rest[size] = {"configs": ids, "fits": len(ids) * len(fr),
                      "cap_s": c["fits_s"] * k, "mean_epochs_s": c["fits_s"] * k * E_mean / E_cap}
    return {"ratio_measured_over_profile": ratio, "ratio_used": k, "mean_epochs": E_mean, "rest": rest,
            "stage1_measured_s_per_epoch_all_folds": per_epoch}


def build(cfg: dict, stage: str, date: str) -> Path:
    st = cfg["stages"][stage]
    rd = EX.run_dir(cfg, "compare") / st["run_label"]
    plan = json.loads((rd / "plan.json").read_text())
    comp = json.loads((rd / "comparison.json").read_text())
    times = json.loads((rd / "times.json").read_text())
    starts = json.loads((rd / "starts.json").read_text())
    rows = collect(rd, plan)
    if len(rows) != plan["n_fits"]:
        raise RuntimeError("incomplete stage")
    inputs = {f["fold"]: json.loads((rd / f"fold{f['fold']}" / "inputs.json").read_text()) for f in plan["folds"]}
    rep = C.ROOT / "reports"
    csvp = rep / f"student_expanding_{stage}_{date}.csv"
    with open(csvp, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(CSV_COLS)
        for r in rows:
            tb = r["train_best"] or {}
            w.writerow([r.get(c) if not c.startswith("train_") or c in ("train_s", "train_metrics_s") else
                        tb.get(c[len("train_"):-len("_best")]) for c in CSV_COLS])
    eta = later_stage_eta(cfg, plan, rows)
    rk = comp["ranking"]
    lead = rk[0]
    rel = lambda p: str(p.relative_to(C.ROOT)).replace("\\", "/")  # noqa: E731
    L = [f"# Student z rynku — expanding, etap 1: 4 konfiguracje × 9 foldów ({date[:4]}-{date[4:6]}-{date[6:]})", "",
         f"Protokół `student_expanding_v1` ([kontrakt §11](../docs/student_expanding_performance_contract.md)), "
         f"config `configs/student_expanding_v1.json` (`stages.{stage}`), instrukcja "
         f"`TRILEVELOPTTRADER_STUDENT_STAGE1_EXPANDING_20261112.md` v1. Wyniki: `{rel(rd)}/` "
         f"(`plan.json`, `config_snapshot.json`, `comparison.json`, `times.json`, `fold*/<model>/train.json`, "
         f"`best.pt` / `last.pt` — wagi poza Git). Tabela maszynowa: [{csvp.name}]({csvp.name}).", "",
         f"Kod etapu: commit `{plan['git_first']['head']}` (gałąź `{plan['git_first']['branch']}`, "
         f"zmiany w śledzonych plikach przy starcie: {len(plan['git_first']['dirty_tracked'])}); config sha256 "
         f"`{plan['config_sha256_first'][:16]}…`; uruchomień (wznowień) procesu: {len(starts)}.", "",
         "**Status: COMPLETE — 36/36 fitów.** Lider etapu 1 jest liderem tylko wśród tych czterech konfiguracji; to nie "
         "jest zwycięzca całego porównania. Kampania zatrzymana po raporcie: bez etapu 2, refitu, holdoutu, PnL i rodziny.",
         "", "## 1. Zastrzeżenia", "",
         "- Etap nie czytał holdoutu (2026-08-01 …): tylko siatka developmentu (`DevGrid`, `load_base(dev_only=True)`).",
         "- Specyfikację BASE+ f4_h120 (57 kolumn) wybrano wcześniej na developmencie zawierającym te bloki walidacji: "
         "to porównanie sieci na zamrożonym zestawie cech, **nie** niezależna walidacja całej selekcji cech.",
         "- Holdout był historycznie oglądany i nie staje się ponownie ślepym testem.",
         "- Dziewięć foldów ma wspólny początek treningu — nie są to niezależne historie; zdarzeń nie łączono przez "
         "granice foldów (każdy blok walidacji osobno, od FLAT).",
         "- J = 0,5·L_position + 0,5·(1 − F1_TOL5); PnL nie był liczony ani używany.", "",
         "## 2. Modele i wejścia", "",
         "| model | historia | parametry | szerokość | wejście `forward(x)` |", "|---|---:|---:|---:|---|"]
    for s in plan["specs"]:
        L.append(f"| {s['id']} | {s['L']} min | {_n(s['params'])} | {s['width']} | okno rynku (B, {s['L']}, 57): "
                 f"15 BASE + VP 36 + ADX 5 + KC 1 |")
    L += ["", "Brak parametrów / stanu Oracle'a, konta, pozycji, budżetu i poprzednich predykcji. Etykiety: pozycja "
          "referencji f4_h120 (mtm_v2) po fillu na open t+1; referencja treningowa każdego foldu zna przyszłość "
          "tylko do końca treningu foldu, walidacyjna liczona osobno na bloku od FLAT.", "",
          "## 3. Ranking (średnie J walidacji po 9 foldach)", "",
          "| # | model | średnie J | sd | min | max | śr. L_position | śr. F1_TOL5 | parametry |",
          "|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for i, r in enumerate(rk, 1):
        L.append(f"| {i} | {r['id']} | **{_f(r['J_mean'])}** | {_f(r['J_sd'])} | {_f(r['J_min'])} | {_f(r['J_max'])} | "
                 f"{_f(r['L_position_mean'])} | {_f(r['F1_TOL5_mean'])} | {_n(r['params'])} |")
    n_e1 = sum(1 for r in rows if r["best_epoch"] == 1)
    wins = {s["id"]: 0 for s in plan["specs"]}
    for f in plan["folds"]:
        rr = [r for r in rows if r["fold"] == f["fold"]]
        wins[min(rr, key=lambda r: (r["J"], r["L_position"], -r["F1_TOL5"], r["params"], r["W"], r["id"]))["id"]] += 1
    ratio_ev = [r["events_pred"] / max(1, r["events_ref"]) for r in rows]
    gap = rk[1]["J_mean"] - rk[0]["J_mean"]
    L += ["", "Reguła remisów (bez zmian): niższe średnie L_position → wyższe średnie F1_TOL5 → mniej parametrów → "
          "krótsze okno → stabilny identyfikator.", "",
          "### Obserwacje (fakty z artefaktów, bez nowych prób)", "",
          f"- Różnica średniego J lidera i drugiej konfiguracji: {gap:.4f} przy sd po foldach "
          f"{_f(rk[0]['J_sd'])} / {_f(rk[1]['J_sd'])}; liczba foldów wygranych: "
          + ", ".join(f"{k} {v}" for k, v in sorted(wins.items(), key=lambda kv: -kv[1])) + ". Foldy mają wspólny "
          "początek treningu, więc nie są niezależnymi powtórzeniami — różnic nie należy czytać jako testu istotności.",
          f"- Najlepsza epoka = 1 w {n_e1} z {len(rows)} fitów; strata treningowa spada szybko (np. ~0,62 → ~0,13 w 4 "
          "epokach), a J walidacji zwykle rośnie od 2. epoki — przeuczenie względem bloku walidacji pojawia się wcześnie. "
          "Zatrzymanie po 1. epoce oznacza też, że harmonogram LR (warm-up 5 % z 15 epok, cosinus) był wtedy jeszcze na "
          "początku; to cecha zatwierdzonej procedury, nie zmieniano jej.",
          f"- F1_TOL5 jest bliskie zera dla wszystkich (śr. {min(r['F1_TOL5_mean'] for r in rk):.4f} … "
          f"{max(r['F1_TOL5_mean'] for r in rk):.4f}): modele zmieniają pozycję {min(ratio_ev):.0f}–{max(ratio_ev):.0f}× "
          f"częściej niż referencja (precision {min(r['precision_TOL5'] for r in rows):.3f}–{max(r['precision_TOL5'] for r in rows):.3f}), więc J ≈ 0,5·L_position + ~0,5 i ranking wyznacza głównie "
          "L_position.", ""]
    L += ["## 4. J po foldach (okresy walidacji)", "",
          "| fold | walidacja (UTC) | " + " | ".join(s["id"] for s in plan["specs"]) + " | najlepszy w foldzie |",
          "|---:|---|" + "---:|" * len(plan["specs"]) + "---|"]
    for f in plan["folds"]:
        rr = {r["id"]: r for r in rows if r["fold"] == f["fold"]}
        b = min(rr.values(), key=lambda r: (r["J"], r["L_position"], -r["F1_TOL5"], r["params"], r["W"], r["id"]))
        L.append(f"| {f['fold']} | {f['valid_utc'][0][:10]} → {f['valid_utc'][1][:10]} | "
                 + " | ".join(_f(rr[s["id"]]["J"]) for s in plan["specs"]) + f" | {b['id']} |")
    L += ["", "## 5. Wszystkie pary model × fold", "",
          "Zmiany pozycji TOL5: trafione / pominięte / dodatkowe względem referencji walidacji; błędne minuty = dokładna "
          "liczba minut z inną pozycją niż referencja (z wierszy bloku). L_position to błąd zbalansowany po klasach referencji "
          "(średnia z błędów FLAT / LONG / SHORT; rzadki FLAT waży tyle co LONG), dlatego nie równa się udziałowi błędnych minut.", "",
          "| fold | model | J | L_pos | F1 | prec | rec | zm. ref / pred | traf. / pom. / dod. | błędne min / wiersze | "
          "najl. ep. | epoki | powód | czas |", "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|"]
    for r in rows:
        why = r["stop_reason"] + (f" (ostatnie 3 epoki z poprawą: {'tak' if r['improved_in_last_3'] else 'nie'})"
                                  if r["at_cap"] else "")
        L.append(f"| {r['fold']} | {r['id']} | {_f(r['J'])} | {_f(r['L_position'])} | {_f(r['F1_TOL5'])} | "
                 f"{_f(r['precision_TOL5'], 3)} | {_f(r['recall_TOL5'], 3)} | {r['events_ref']} / {r['events_pred']} | "
                 f"{r['matched']} / {r['missed']} / {r['extra']} | {_n(r['error_rows'])} / {_n(r['rows'])} | "
                 f"{r['best_epoch']} | {r['epochs']} | {why} | {_hm(r['seconds'])} |")
    capped = [r for r in rows if r["at_cap"]]
    L += ["", f"Fity zakończone na pułapie 15 epok: {len(capped)}"
          + (" — " + ", ".join(f"fold {r['fold']} {r['id']} (najl. ep. {r['best_epoch']}, poprawa w ostatnich 3: "
                                f"{'tak' if r['improved_in_last_3'] else 'nie'})" for r in capped) if capped else "")
          + ". Dojście do pułapu nie jest dowodem zakończonego uczenia; fitów nie przedłużano.",
          f"Pominięte kroki (NaN/inf): {sum(r['skipped_steps'] for r in rows)}; zdarzenia OOM: "
          f"{sum(r['oom_events'] for r in rows)}.", "",
          "## 6. Krzywe: J walidacji i diagnostyczna strata treningowa (CE, średnia z kroków epoki)", "",
          "| fold | model | J walidacji po epokach (* = nowe najlepsze) | strata treningowa po epokach |",
          "|---:|---|---|---|"]
    for r in rows:
        best, js = math.inf, []
        for v in r["J_curve"]:
            js.append(f"{v:.4f}{'*' if v < best else ''}")
            best = min(best, v)
        L.append(f"| {r['fold']} | {r['id']} | {' '.join(js)} | {' '.join(f'{v:.4f}' for v in r['loss_curve'])} |")
    L += ["", "## 7. Metryki treningowe najlepszych wag (pełny zakres uczący foldu)", "",
          "| fold | model | J | L_pos | F1 | błędne min / wiersze | zm. ref / pred | traf. / pom. / dod. |",
          "|---:|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        t = r["train_best"] or {}
        L.append(f"| {r['fold']} | {r['id']} | {_f(t.get('J'))} | {_f(t.get('L_position'))} | {_f(t.get('F1_TOL5'))} | "
                 f"{_n(t.get('error_rows', 0))} / {_n(t.get('rows', 0))} | {t.get('events_ref')} / "
                 f"{t.get('events_pred')} | {t.get('matched_TOL5')} / {t.get('missed_TOL5')} / {t.get('extra_TOL5')} |")
    L += ["", "## 8. Foldy: liczności i referencje", "",
          "| fold | trening (UTC) | wiersze uczące | FLAT / LONG / SHORT | K tren. | K wal. |", "|---:|---|---:|---|---:|---:|"]
    for f in plan["folds"]:
        c = inputs[f["fold"]]
        cr = c["class_rows"]
        L.append(f"| {f['fold']} | {f['train_utc'][0][:16]} → {f['train_utc'][1][:10]} | {_n(c['support_rows'])} | "
                 f"{_n(cr['FLAT'])} / {_n(cr['LONG'])} / {_n(cr['SHORT'])} | {c['K_train']} | {c['K_valid']} |")
    refs = times.get("references", [])
    n_comp = sum(1 for x in refs if not x["reused"])
    fit_s = sum(r["seconds"] for r in rows)
    L += ["", "## 9. Czas i cache", "",
          f"- Dane (siatka + cechy + audyt): {_hm(times['data_s'])}.",
          f"- Referencje: {_hm(times['references_s'])} — policzone {n_comp}, z cache {len(refs) - n_comp} z {len(refs)} "
          f"(ostatni start procesu; cache `data/results/students/expanding/references/`).",
          f"- Przygotowanie foldów (etykiety, preprocessing, host→GPU): "
          f"{_hm(sum(times.get('prep_s', {}).values()))} łącznie (ostatni start).",
          f"- Fity (suma zapisanych epok): {_hm(fit_s)} — trening {_hm(sum(r['train_s'] for r in rows))}, walidacja + "
          f"podpróbka {_hm(sum(r['validation_s'] for r in rows))}, zapisy {_hm(sum(r['checkpoint_s'] for r in rows))}, "
          f"pełne J treningu najlepszych wag {_hm(sum(r['train_metrics_s'] for r in rows))}.",
          f"- Zegar ostatniego startu procesu: {_hm(times['total_wall_s'])} ({times['t_start']} → {times['t_end']}).",
          f"- Kosztorys przed startem (profil `{plan['estimate']['profile']}`): "
          f"{_hm(plan['estimate']['scenario_6']['total_s'])} (E = 6) … {_hm(plan['estimate']['cap']['total_s'])} (E = 15); "
          f"średnio zrealizowano {eta['mean_epochs']:.2f} epoki / fit.", "",
          "| model | suma czasu 9 fitów | epoki łącznie | s / epokę (średnio na fit) | pomiar / profil | szczyt VRAM |",
          "|---|---:|---:|---:|---:|---:|"]
    for s in plan["specs"]:
        rr = [r for r in rows if r["id"] == s["id"]]
        L.append(f"| {s['id']} | {_hm(sum(r['seconds'] for r in rr))} | {sum(r['epochs'] for r in rr)} | "
                 f"{eta['stage1_measured_s_per_epoch_all_folds'][s['id']] / len(rr):.1f} | "
                 f"{eta['ratio_measured_over_profile'][s['id']]:.2f} | {max(r['peak_vram_gb'] for r in rr):.2f} GB |")
    re_ = eta["rest"]
    L += ["", "## 10. Poprawione ETA dalszych etapów (szacunek, nic nie uruchomiono)", "",
          f"Profil przeskalowany medianą stosunku pomiar / profil etapu 1 ({eta['ratio_used']:.2f}); 9 foldów; "
          f"„średnio” = {eta['mean_epochs']:.2f} epoki / fit jak w etapie 1, „pułap” = 15.", "",
          "| zakres (niezatwierdzony) | konfiguracje | fity | średnio | pułap |", "|---|---|---:|---:|---:|"]
    for size, lab in (("L", "pozostałe L (W32 / W64)"), ("S", "wszystkie S")):
        x = re_[size]
        L.append(f"| {lab} | {', '.join(x['configs'])} | {x['fits']} | {_hm(x['mean_epochs_s'])} | {_hm(x['cap_s'])} |")
    L += ["", "Referencje dziewięciu foldów są w cache i nie będą liczone ponownie w kolejnych etapach (te same granice, "
          "klucz kodu nauczyciela, K, h).", ""]
    p = rep / f"student_expanding_{stage}_{date}.md"
    p.write_text("\n".join(L), encoding="utf-8")
    return p


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="stage1")
    ap.add_argument("--date", default="20261112")
    a = ap.parse_args(argv)
    print(build(EX.load_config(), a.stage, a.date))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
