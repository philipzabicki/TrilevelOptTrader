"""Report of one finished expanding stage (student_expanding_v1): reports/student_expanding_<stage>_<date>.md and a
machine table (.csv, one row per model x fold). Reads the stage artefacts only (plan / comparison / times / fold
inputs / train.json); nothing is trained, no reference is computed, no holdout row is read.

    python -m trilevel_v1.students.market_only.report_stage [--stage stage1] [--date 20261112]
    python -m trilevel_v1.students.market_only.report_stage --stage stage2 --date 20261112   (joint 7-config report)
    python -m trilevel_v1.students.market_only.report_stage --stage stage3 --date 20261112 --tests "..."
        (short execution note of stage 3 only: no joint ranking, no W16 / W32 / W64 comparison)"""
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
    if s < 60:
        return f"{s:.1f} s"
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


def _key(r):
    return (r["J"], r["L_position"], -r["F1_TOL5"], r["params"], r["W"], r["id"])


def _sgn(x, n=4):
    return "—" if x is None else f"{x:+.{n}f}"


def later_eta_joint(cfg: dict, stage_rows: dict, plans: dict) -> dict:
    """Profile estimate of the configs not yet run (W64 L, all S), scaled by the median measured / profile ratio
    of every config run so far (stages 1 + 2) and the mean epoch count of all finished fits (nothing is run)."""
    from . import plan_es as PE
    prof = PE.latest_profile(cfg)
    fr = PE.fold_rows(cfg, cfg["folds"])
    E_cap = int(plans["stage1"]["early_stopping"]["max_epochs"])
    rows = [r for nm in stage_rows for r in stage_rows[nm]]
    done_ids = sorted({r["id"] for r in rows})
    est = PE.cost(cfg, prof, fr, ["L"], E_cap, ids=done_ids)["per_config_s"]
    ratio, per_epoch = {}, {}
    for sid in done_ids:
        rr = [r for r in rows if r["id"] == sid]
        per_epoch[sid] = sum(r["seconds"] for r in rr) / sum(r["epochs"] for r in rr)  # s per epoch, mean fold
        ratio[sid] = per_epoch[sid] * len(rr) / (est[sid] / E_cap)
    k = float(np.median(list(ratio.values())))
    E_mean = float(np.mean([r["epochs"] for r in rows]))
    rest = {}
    for size, lab in (("L", "W64 L"), ("S", "S")):
        ids = [x["id"] for x in prof["specs"] if x["size"] == size and x["id"] not in done_ids]
        c = PE.cost(cfg, prof, fr, [size], E_cap, ids=ids)
        rest[lab] = {"configs": ids, "fits": len(ids) * len(fr), "cap_s": c["fits_s"] * k,
                     "mean_epochs_s": c["fits_s"] * k * E_mean / E_cap}
    return {"ratio": ratio, "ratio_used": k, "mean_epochs": E_mean, "rest": rest, "s_per_epoch": per_epoch,
            "profile_cap_s": est}


def build_stage2(cfg: dict, date: str) -> Path:
    """Joint report of stage 2 (27 new W32 L fits) with the preserved stage 1 (36 fits): 7 configs, 63 pairs.
    Stage-1 numbers are read from its saved train.json files (full precision), never recomputed."""
    jo = EX.joint_comparison(cfg, "stage2")
    plans, rows_by, rds, times, starts, inputs = {}, {}, {}, {}, {}, {}
    for nm in ("stage1", "stage2"):
        rd = EX.run_dir(cfg, "compare") / cfg["stages"][nm]["run_label"]
        rds[nm] = rd
        plans[nm] = json.loads((rd / "plan.json").read_text())
        rows_by[nm] = collect(rd, plans[nm])
        for r in rows_by[nm]:
            r["stage"] = nm
            r["source"] = f"{rd.relative_to(C.ROOT).as_posix()}/fold{r['fold']}/{r['id']}/train.json"
        times[nm] = json.loads((rd / "times.json").read_text())
        starts[nm] = json.loads((rd / "starts.json").read_text())
        inputs[nm] = {f["fold"]: json.loads((rd / f"fold{f['fold']}" / "inputs.json").read_text())
                      for f in plans[nm]["folds"]}
    p2 = plans["stage2"]
    new = rows_by["stage2"]
    if len(new) != 27 or len(rows_by["stage1"]) != 36 or jo["n_pairs"] != 63 or jo["n_configs"] != 7:
        raise RuntimeError("incomplete joint comparison")
    allr = rows_by["stage1"] + new
    R = {(r["id"], r["fold"]): r for r in allr}
    folds = p2["folds"]
    specs = {s["id"]: dict(s, stage=nm) for nm in plans for s in plans[nm]["specs"]}
    rk = jo["ranking"]
    rep = C.ROOT / "reports"
    csvp = rep / f"student_expanding_stage2_{date}.csv"
    cols = ["stage", "source"] + CSV_COLS
    with open(csvp, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for r in sorted(allr, key=lambda r: (r["fold"], r["stage"], r["id"])):
            tb = r["train_best"] or {}
            w.writerow([r.get(c) if not c.startswith("train_") or c in ("train_s", "train_metrics_s") else
                        tb.get(c[len("train_"):-len("_best")]) for c in cols])
    lead = rk[0]
    g16 = next(x for x in rk if x["id"] == "GRU__W16__L")
    # identical reference events per fold for every model: count them once per fold
    ref_ev = {f["fold"]: {R[(sid, f["fold"])]["events_ref"] for sid in specs} for f in folds}
    if any(len(v) != 1 for v in ref_ev.values()):
        raise RuntimeError(f"reference events differ between models of one fold: {ref_ev}")
    ref_ev = {k: v.pop() for k, v in ref_ev.items()}
    ref_total = sum(ref_ev.values())
    rel = lambda q: q.relative_to(C.ROOT).as_posix()  # noqa: E731
    g1, g2 = plans["stage1"]["git_first"], p2["git_first"]
    L = [f"# Student z rynku — expanding, etap 2: W32 (27 fitów) + wspólna tabela 7 konfiguracji "
         f"({date[:4]}-{date[4:6]}-{date[6:]})", "",
         "Protokół `student_expanding_v1` ([kontrakt §12](../docs/student_expanding_performance_contract.md)), config "
         "`configs/student_expanding_v1.json` (`stages.stage2`), instrukcja "
         "`TRILEVELOPTTRADER_STUDENT_STAGE2_EXPANDING_20261112.md` v1. Raport etapu 1 bez zmian: "
         "[student_expanding_stage1_20261112.md](student_expanding_stage1_20261112.md).", "",
         f"- Etap 2: `{rel(rds['stage2'])}/` (`plan.json`, `config_snapshot.json`, `comparison.json`, "
         f"`comparison_joint.json`, `times.json`, `fold*/<model>/train.json`; wagi poza Git), kod `{g2['head']}` "
         f"(zmiany w śledzonych plikach przy starcie: {len(g2['dirty_tracked'])}), config sha256 "
         f"`{p2['config_sha256_first'][:16]}…`, startów procesu: {len(starts['stage2'])}.",
         f"- Etap 1 (odczyt, bez ponownego fitu i inferencji): `{rel(rds['stage1'])}/`, kod `{g1['head']}`, config "
         f"sha256 `{plans['stage1']['config_sha256_first'][:16]}…` (inny pełny hash wynika z dopisania zgody etapu 2).",
         f"- Tabela maszynowa (63 wiersze model × fold, z etapem i ścieżką artefaktu): [{csvp.name}]({csvp.name}).", "",
         f"**Status: COMPLETE — 27/27 nowych fitów; wspólne zestawienie {jo['n_configs']} konfiguracji / "
         f"{jo['n_pairs']} par model–fold.** Lider po etapie 2 jest liderem tylko siedmiu sprawdzonych konfiguracji, "
         "nie zwycięzcą całego zaplanowanego porównania. Kampania zatrzymana po raporcie: bez etapu 3, W64, S, refitu, "
         "holdoutu, PnL i rodziny.", "",
         "## 1. Zastrzeżenia", "",
         "- Etap nie czytał holdoutu (2026-08-01 …): tylko siatka developmentu (`DevGrid`). Historycznie oglądany "
         "holdout nie staje się ślepym testem.",
         "- Cechy BASE+ f4_h120 (57 kolumn) wybrano wcześniej na developmencie obejmującym te walidacje — to porównanie "
         "sieci na zamrożonym zestawie cech, nie niezależna walidacja całej selekcji cech.",
         "- Foldy mają wspólny początek treningu: nie są niezależnymi powtórzeniami; zdarzeń nie łączono przez granice "
         "bloków. Odstęp średnich przy osobnych sd nie jest testem istotności — porównania poniżej są w parach "
         "(ten sam fold).",
         "- J = 0,5·L_position + 0,5·(1 − F1_TOL5); L_position = błąd zbalansowany po klasach. PnL nie był liczony.", "",
         "## 2. Zgodność etapów (sprawdzona przez `joint_comparison`)", "",
         "- Granice 9 foldów, podpisy wejść foldów (cechy, kolumny, preprocessing, wiersze / etykiety, referencje "
         "treningowa i walidacyjna: klucz, K, h, cel), stopping, ustawienia uczenia (`training`), nauczyciel i tryb kroku "
         "— identyczne w obu etapach; każdy `train.json` kompletny, a jego podpis zgodny z foldem, stoppingiem i "
         "recepturą.",
         "- Jedyna zmiana: okno 32 zamiast 16 minut (TCN / GRU / TRANSFORMER; ta sama szerokość i reguła głębokości).", "",
         "## 3. Modele i wejścia", "",
         "| model | etap | historia | parametry | szerokość | głębokość | pole recepcyjne / tokeny | wejście `forward(x)` |",
         "|---|---|---:|---:|---:|---:|---:|---|"]
    for sid in [x["id"] for x in sorted(specs.values(), key=lambda s: (s["family"] != "MLP", s["family"], s["L"]))]:
        s = specs[sid]
        rf = s.get("receptive_field") or s.get("tokens") or "—"
        L.append(f"| {sid} | {s['stage'][-1]} | {s['L']} min | {_n(s['params'])} | {s['width']} | "
                 f"{s.get('depth', '—')} | {rf} | okno (B, {s['L']}, 57): 15 BASE + VP 36 + ADX 5 + KC 1 |")
    L += ["", "Brak parametrów / stanu Oracle'a, konta, pozycji, budżetu, poprzednich predykcji i ich proxy. Etykiety: "
          "pozycja referencji f4_h120 (mtm_v2) po fillu na open t+1; referencja treningowa foldu zna przyszłość tylko "
          "do końca treningu foldu, walidacyjna osobno na bloku od FLAT. Scaler / imputer od zera na wierszach uczących "
          "foldu; modele W32 od zera w każdym foldzie (bez wag W16 i innych foldów).", "",
          "| fold | trening (UTC) | walidacja (UTC) | wiersze uczące | wiersze walidacji | FLAT / LONG / SHORT (tren.) | "
          "K tren. / wal. | zmiany ref. w walidacji |", "|---:|---|---|---:|---:|---|---:|---:|"]
    for f in folds:
        c = inputs["stage2"][f["fold"]]
        cr = c["class_rows"]
        L.append(f"| {f['fold']} | {f['train_utc'][0][:16]} → {f['train_utc'][1][:10]} | {f['valid_utc'][0][:10]} → "
                 f"{f['valid_utc'][1][:10]} | {_n(c['support_rows'])} | {_n(R[(lead['id'], f['fold'])]['rows'])} | "
                 f"{_n(cr['FLAT'])} / {_n(cr['LONG'])} / {_n(cr['SHORT'])} | {c['K_train']} / {c['K_valid']} | "
                 f"{ref_ev[f['fold']]} |")
    L += ["", "## 4. Ranking 7 konfiguracji (średnie J walidacji po 9 foldach)", "",
          "| # | model | etap | średnie J | sd | min | max | śr. L_position | śr. F1_TOL5 | parametry |",
          "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for i, r in enumerate(rk, 1):
        L.append(f"| {i} | {r['id']} | {r['stage'][-1]} | **{r['J_mean']:.6f}** | {_f(r['J_sd'])} | {_f(r['J_min'])} | "
                 f"{_f(r['J_max'])} | {r['L_position_mean']:.6f} | {r['F1_TOL5_mean']:.6f} | {_n(r['params'])} |")
    wins = {r["id"]: 0 for r in rk}
    for f in folds:
        wins[min((R[(sid, f["fold"])] for sid in specs), key=_key)["id"]] += 1
    L += ["", "Reguła remisów (bez zmian): niższe średnie L_position → wyższe średnie F1_TOL5 → mniej parametrów → "
          "krótsze okno → stabilny identyfikator.", "",
          "Foldy wygrane (najniższe J w foldzie wśród 7): "
          + ", ".join(f"{k} {v}" for k, v in sorted(wins.items(), key=lambda kv: (-kv[1], kv[0])) if v) + ".", "",
          "## 5. J każdego modelu w każdym foldzie", "",
          "| fold | " + " | ".join(f"{r['id']} ({r['stage'][-1]})" for r in rk) + " | najlepszy |",
          "|---:|" + "---:|" * len(rk) + "---|"]
    for f in folds:
        b = min((R[(sid, f["fold"])] for sid in specs), key=_key)
        L.append(f"| {f['fold']} | " + " | ".join(_f(R[(r['id'], f['fold'])]["J"]) for r in rk) + f" | {b['id']} |")
    L += ["", "Źródło każdej komórki: `<katalog etapu>/fold<k>/<model>/train.json` (`best_validation`), ścieżki w CSV.", "",
          "## 6. W32 względem W16 w tej samej architekturze i tym samym foldzie", "",
          "Δ = W32 − W16 (ujemne ΔJ = poprawa). Rozbicie: ΔJ = 0,5·ΔL_position − 0,5·ΔF1_TOL5 (dokładne). "
          "Remis = identyczne J.", "",
          "| architektura | śr. ΔJ | lepsze / gorsze / remisy | śr. 0,5·ΔL_pos | śr. −0,5·ΔF1 | ΔJ min … max | "
          "Σ trafione W16 → W32 | Σ zmiany pred. W16 → W32 |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    pair_rows = []
    summ = {}
    for fam in ("TCN", "GRU", "TRANSFORMER"):
        a16, a32 = f"{fam}__W16__L", f"{fam}__W32__L"
        d = []
        for f in folds:
            x, y = R[(a16, f["fold"])], R[(a32, f["fold"])]
            dd = {"fold": f["fold"], "fam": fam, "dJ": y["J"] - x["J"], "dL": 0.5 * (y["L_position"] - x["L_position"]),
                  "dF": -0.5 * (y["F1_TOL5"] - x["F1_TOL5"]), "m16": x["matched"], "m32": y["matched"],
                  "p16": x["events_pred"], "p32": y["events_pred"], "e16": x["error_rows"], "e32": y["error_rows"],
                  "rows": x["rows"], "J16": x["J"], "J32": y["J"]}
            d.append(dd)
            pair_rows.append(dd)
        dJ = np.array([x["dJ"] for x in d])
        nb, nw, nt = int((dJ < 0).sum()), int((dJ > 0).sum()), int((dJ == 0).sum())
        summ[fam] = {"dJ": float(dJ.mean()), "better": nb, "worse": nw, "ties": nt}
        L.append(f"| {fam} | {dJ.mean():+.6f} | {nb} / {nw} / {nt} | {np.mean([x['dL'] for x in d]):+.6f} | "
                 f"{np.mean([x['dF'] for x in d]):+.6f} | {dJ.min():+.4f} … {dJ.max():+.4f} | "
                 f"{sum(x['m16'] for x in d)} → {sum(x['m32'] for x in d)} | "
                 f"{_n(sum(x['p16'] for x in d))} → {_n(sum(x['p32'] for x in d))} |")
    L += ["", "| fold | arch. | J W16 | J W32 | ΔJ | 0,5·ΔL_pos | −0,5·ΔF1 | błędne min W16 → W32 (z wierszy) | "
          "trafione W16 → W32 | zmiany pred. W16 → W32 |", "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for x in sorted(pair_rows, key=lambda x: (x["fam"], x["fold"])):
        L.append(f"| {x['fold']} | {x['fam']} | {x['J16']:.4f} | {x['J32']:.4f} | {x['dJ']:+.4f} | {x['dL']:+.4f} | "
                 f"{x['dF']:+.4f} | {_n(x['e16'])} → {_n(x['e32'])} ({_n(x['rows'])}) | {x['m16']} → {x['m32']} | "
                 f"{_n(x['p16'])} → {_n(x['p32'])} |")
    L += ["", "## 7. Nowe modele względem MLP W1 L i dotychczasowego lidera GRU W16 L (te same foldy)", "",
          "| model | ref. | śr. ΔJ (model − ref.) | lepsze / gorsze / remisy | ΔJ min … max |", "|---|---|---:|---:|---:|"]
    for sid in [x["id"] for x in rk if x["stage"] == "stage2"]:
        for ref in ("GRU__W16__L", "MLP__W1__L"):
            dJ = np.array([R[(sid, f["fold"])]["J"] - R[(ref, f["fold"])]["J"] for f in folds])
            L.append(f"| {sid} | {ref} | {dJ.mean():+.6f} | {int((dJ < 0).sum())} / {int((dJ > 0).sum())} / "
                     f"{int((dJ == 0).sum())} | {dJ.min():+.4f} … {dJ.max():+.4f} |")
    L += ["", f"GRU W16 L (etap 1): średnie J {g16['J_mean']:.7f}.", "",
          "## 8. Zmiany pozycji: odzyskane zmiany referencji i nadmiar zmian predykcji (suma 9 bloków)", "",
          f"Zmiany referencji liczone raz na fold (identyczne dla wszystkich modeli): łącznie **{ref_total}** "
          "w 9 blokach walidacji. Precision = trafione / zmiany predykcji, recall = trafione / zmiany referencji "
          "(sumy bloków, dopasowanie ±5 minut w obrębie bloku). Zgodność pozycji = 1 − błędne minuty / wiersze.", "",
          "| model | etap | zmiany pred. | pred. / ref. | trafione | pominięte | dodatkowe | precision | recall | "
          "błędne min / wiersze | zgodność pozycji |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rk:
        rr = [R[(r["id"], f["fold"])] for f in folds]
        pe, m = sum(x["events_pred"] for x in rr), sum(x["matched"] for x in rr)
        er, rw = sum(x["error_rows"] for x in rr), sum(x["rows"] for x in rr)
        L.append(f"| {r['id']} | {r['stage'][-1]} | {_n(pe)} | {pe / ref_total:.1f} | {m} | "
                 f"{sum(x['missed'] for x in rr)} | {_n(sum(x['extra'] for x in rr))} | {m / max(1, pe):.4f} | "
                 f"{m / ref_total:.4f} | {_n(er)} / {_n(rw)} | {1 - er / rw:.4f} |")
    L += ["", "## 9. Wszystkie pary model × fold", "",
          "| fold | model | etap | J | L_pos | F1 | prec | rec | zm. ref / pred | traf. / pom. / dod. | "
          "błędne min / wiersze | najl. ep. | epoki | powód |", "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for r in sorted(allr, key=lambda r: (r["fold"], r["stage"], r["id"])):
        why = r["stop_reason"] + (f" (poprawa w ostatnich 3: {'tak' if r['improved_in_last_3'] else 'nie'})"
                                  if r["at_cap"] else "")
        L.append(f"| {r['fold']} | {r['id']} | {r['stage'][-1]} | {r['J']:.4f} | {r['L_position']:.4f} | "
                 f"{r['F1_TOL5']:.4f} | {r['precision_TOL5']:.3f} | {r['recall_TOL5']:.3f} | {r['events_ref']} / "
                 f"{r['events_pred']} | {r['matched']} / {r['missed']} / {r['extra']} | {_n(r['error_rows'])} / "
                 f"{_n(r['rows'])} | {r['best_epoch']} | {r['epochs']} | {why} |")
    capped = [r for r in new if r["at_cap"]]
    n_e1 = sum(1 for r in new if r["best_epoch"] == 1)
    L += ["", f"Etap 2: najlepsza epoka = 1 w {n_e1} z {len(new)} fitów; średnio "
          f"{np.mean([r['epochs'] for r in new]):.2f} epoki / fit; zatrzymane przez pułap 15 epok: {len(capped)}"
          + (" — " + ", ".join(f"fold {r['fold']} {r['id']}" for r in capped) if capped else "")
          + f". Pominięte kroki NaN/inf: {sum(r['skipped_steps'] for r in new)}; OOM: "
          f"{sum(r['oom_events'] for r in new)}.", "",
          "## 10. Krzywe nowych fitów: J walidacji i diagnostyczna strata treningowa (CE)", "",
          "| fold | model | J walidacji po epokach (* = nowe najlepsze) | strata treningowa po epokach |", "|---:|---|---|---|"]
    for r in new:
        best, js = math.inf, []
        for v in r["J_curve"]:
            js.append(f"{v:.4f}{'*' if v < best else ''}")
            best = min(best, v)
        L.append(f"| {r['fold']} | {r['id']} | {' '.join(js)} | {' '.join(f'{v:.4f}' for v in r['loss_curve'])} |")
    L += ["", "## 11. Metryki treningowe najlepszych wag nowych fitów (pełny zakres uczący foldu)", "",
          "| fold | model | J | L_pos | F1 | błędne min / wiersze | zm. ref / pred | traf. / pom. / dod. |",
          "|---:|---|---:|---:|---:|---:|---:|---:|"]
    for r in new:
        t = r["train_best"] or {}
        L.append(f"| {r['fold']} | {r['id']} | {_f(t.get('J'))} | {_f(t.get('L_position'))} | {_f(t.get('F1_TOL5'))} | "
                 f"{_n(t.get('error_rows', 0))} / {_n(t.get('rows', 0))} | {t.get('events_ref')} / "
                 f"{t.get('events_pred')} | {t.get('matched_TOL5')} / {t.get('missed_TOL5')} / {t.get('extra_TOL5')} |")
    t2 = times["stage2"]
    refs = t2.get("references", [])
    n_comp = sum(1 for x in refs if not x["reused"])
    eta = later_eta_joint(cfg, rows_by, plans)
    est = p2["estimate"]
    L += ["", "## 12. Czas, cache i zasoby (etap 2)", "",
          f"- Dane (siatka + cechy + audyt): {_hm(t2['data_s'])}.",
          f"- Referencje: {_hm(t2['references_s'])} — z cache {len(refs) - n_comp} / {len(refs)}, policzone {n_comp} "
          "(ten sam katalog i klucz co etap 1).",
          f"- Przygotowanie foldów (etykiety, preprocessing, host→GPU): {_hm(sum(t2.get('prep_s', {}).values()))}.",
          f"- Fity (suma zapisanych epok): {_hm(sum(r['seconds'] for r in new))} — trening "
          f"{_hm(sum(r['train_s'] for r in new))}, walidacja {_hm(sum(r['validation_s'] for r in new))}, zapisy "
          f"{_hm(sum(r['checkpoint_s'] for r in new))}, pełne J treningu najlepszych wag "
          f"{_hm(sum(r['train_metrics_s'] for r in new))}.",
          f"- Zegar ostatniego startu procesu: {_hm(t2['total_wall_s'])} ({t2['t_start']} → {t2['t_end']}).",
          f"- Kosztorys przed startem (tylko 27 fitów W32 L; profil przeskalowany stosunkiem pomiar / profil tej samej "
          f"architektury W16): ok. 0,96 h fitów przy 4,83 epoki / fit … 2,99 h przy pułapie; surowy profil w logu "
          f"{_hm(est['scenario_6']['total_s'])} (E = 6, ze stałą referencji 1062 s) … {_hm(est['cap']['total_s'])} (E = 15).", "",
          "| model | suma czasu 9 fitów | epoki łącznie | s / epokę (średnio) | pomiar / profil | szczyt VRAM |",
          "|---|---:|---:|---:|---:|---:|"]
    for sid in [s["id"] for s in p2["specs"]]:
        rr = [r for r in new if r["id"] == sid]
        L.append(f"| {sid} | {_hm(sum(r['seconds'] for r in rr))} | {sum(r['epochs'] for r in rr)} | "
                 f"{eta['s_per_epoch'][sid]:.1f} | {eta['ratio'][sid]:.2f} | {max(r['peak_vram_gb'] for r in rr):.2f} GB |")
    L += ["", "## 13. Poprawione ETA późniejszych etapów (szacunek, nic nie uruchomiono)", "",
          f"Profil przeskalowany medianą stosunku pomiar / profil 7 wykonanych konfiguracji ({eta['ratio_used']:.2f}); "
          f"9 foldów; „średnio” = {eta['mean_epochs']:.2f} epoki / fit (63 fity), „pułap” = 15; referencje z cache.", "",
          "| zakres (niezatwierdzony) | konfiguracje | fity | średnio | pułap |", "|---|---|---:|---:|---:|"]
    for lab, x in eta["rest"].items():
        L.append(f"| {lab} | {', '.join(x['configs'])} | {x['fits']} | {_hm(x['mean_epochs_s'])} | {_hm(x['cap_s'])} |")
    # ---- answer
    imp = [fam for fam in summ if summ[fam]["dJ"] < 0]
    L += ["", "## 14. Czy okno 32 pomaga? (opis faktów, bez nowego progu uznania)", ""]
    for fam, x in summ.items():
        d = [p for p in pair_rows if p["fam"] == fam]
        L.append(f"- **{fam}**: średnie ΔJ {x['dJ']:+.6f} (W32 lepsze w {x['better']}, gorsze w {x['worse']}, remis "
                 f"{x['ties']} z 9 foldów); część pozycyjna {np.mean([p['dL'] for p in d]):+.6f}, część zdarzeń "
                 f"{np.mean([p['dF'] for p in d]):+.6f}; trafione zmiany referencji {sum(p['m16'] for p in d)} → "
                 f"{sum(p['m32'] for p in d)} (z {ref_total}), zmiany predykcji {_n(sum(p['p16'] for p in d))} → "
                 f"{_n(sum(p['p32'] for p in d))}; błędne minuty {_n(sum(p['e16'] for p in d))} → "
                 f"{_n(sum(p['e32'] for p in d))}.")
    L += ["", f"Średnio W32 obniża J w {len(imp)} z 3 architektur ({', '.join(imp) if imp else 'żadnej'}). "
          f"Lider 7 konfiguracji: **{lead['id']}** (etap {lead['stage'][-1]}), średnie J {lead['J_mean']:.7f}; "
          f"różnica względem GRU W16 L: {lead['J_mean'] - g16['J_mean']:+.7f}. Foldy nie są niezależne, a różnice "
          "są rzędu rozrzutu po foldach — to opis, nie test istotności; lider nie jest zwycięzcą całego porównania.", ""]
    p = rep / f"student_expanding_stage2_{date}.md"
    p.write_text("\n".join(L), encoding="utf-8")
    return p


def build_stage3(cfg: dict, date: str, tests: str) -> Path:
    """Short execution note of stage 3 (TCN / GRU W64 L) and its 18-row machine table. By the user's decision the
    summary of the whole comparison comes at the end: no joint ranking, no comparison with W16 / W32, no winner."""
    stage = "stage3"
    st = cfg["stages"][stage]
    rd = EX.run_dir(cfg, "compare") / st["run_label"]
    plan = json.loads((rd / "plan.json").read_text())
    status = json.loads((rd / "status.json").read_text())
    times = json.loads((rd / "times.json").read_text())
    starts = json.loads((rd / "starts.json").read_text())
    if (rd / "comparison_joint.json").exists():
        raise RuntimeError("stage 3 must not have a joint comparison")
    rows = collect(rd, plan)
    if len(rows) != plan["n_fits"] or len(rows) != int(st["n_fits"]) or status.get("phase") != "complete":
        raise RuntimeError(f"incomplete stage: {len(rows)} / {st['n_fits']} fits, phase {status.get('phase')}")
    rep = C.ROOT / "reports"
    csvp = rep / f"student_expanding_{stage}_{date}.csv"
    cols = ["stage", "source"] + CSV_COLS + ["J_curve", "loss_curve"]
    with open(csvp, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for r in rows:
            tb = r["train_best"] or {}
            src = f"{_rel(rd)}/fold{r['fold']}/{r['id']}/train.json"
            vals = [r.get(c) if not c.startswith("train_") or c in ("train_s", "train_metrics_s") else
                    tb.get(c[len("train_"):-len("_best")]) for c in CSV_COLS]
            w.writerow([stage, src] + [repr(v) if isinstance(v, float) else v for v in vals]
                       + [" ".join(repr(v) for v in r["J_curve"]), " ".join(repr(v) for v in r["loss_curve"])])
    refs = times.get("references", [])
    n_comp = sum(1 for x in refs if not x["reused"])
    fit_s = sum(r["seconds"] for r in rows)
    capped = [r for r in rows if r["at_cap"]]
    E_mean = float(np.mean([r["epochs"] for r in rows]))
    L = [f"# Student z rynku — expanding, etap 3: TCN / GRU W64 L × 9 foldów — notatka wykonania "
         f"({date[:4]}-{date[4:6]}-{date[6:]})", "",
         f"Protokół `student_expanding_v1` ([kontrakt §13](../docs/student_expanding_performance_contract.md)), config "
         f"`configs/student_expanding_v1.json` (`stages.stage3`), instrukcja "
         f"`TRILEVELOPTTRADER_STUDENT_STAGE3_EXPANDING_20261112.md` v1.", "",
         f"**Status: COMPLETE — {len(rows)}/{st['n_fits']} fitów.** Zgodnie z decyzją użytkownika ten etap **nie** "
         "zawiera wspólnego rankingu, tabeli dziewięciu konfiguracji, porównania z W16 / W32 ani oceny zwycięzcy — "
         "podsumowanie całego porównania powstanie na końcu. Kampania zatrzymana: bez etapu 4 (TRANSFORMER W64), "
         "refitu, holdoutu, PnL i rodziny.", "",
         "## 1. Wykonanie", "",
         f"- Kod: commit `{plan['git_first']['head']}` (gałąź `{plan['git_first']['branch']}`, zmiany w śledzonych "
         f"plikach przy starcie: {len(plan['git_first']['dirty_tracked'])}); config sha256 "
         f"`{plan['config_sha256_first'][:16]}…`; startów procesu: {len(starts)}.",
         f"- Testy przed startem: {tests}.",
         f"- Referencje: {len(refs) - n_comp}/{len(refs)} z cache, policzone {n_comp} ({_hm(times['references_s'])}).",
         f"- Zegar: {_hm(times['total_wall_s'])} ({times['t_start']} → {times['t_end']}); dane {_hm(times['data_s'])}, "
         f"przygotowanie foldów {_hm(sum(times.get('prep_s', {}).values()))}; fity {_hm(fit_s)} (trening "
         f"{_hm(sum(r['train_s'] for r in rows))}, walidacja {_hm(sum(r['validation_s'] for r in rows))}, pełne J "
         f"treningu najlepszych wag {_hm(sum(r['train_metrics_s'] for r in rows))}).",
         f"- Kosztorys przed startem (`stages.stage3.budget`): ok. 0,74 h fitów przy 5 epokach / fit … 2,22 h przy "
         f"pułapie; zrealizowano średnio {E_mean:.2f} epoki / fit, {sum(r['epochs'] for r in rows)} epok łącznie.",
         f"- Fity na pułapie 15 epok: {len(capped)}; najlepsza epoka = 1 w "
         f"{sum(1 for r in rows if r['best_epoch'] == 1)} z {len(rows)}; pominięte kroki (NaN/inf): "
         f"{sum(r['skipped_steps'] for r in rows)}; OOM: {sum(r['oom_events'] for r in rows)}; szczyt VRAM "
         f"{max(r['peak_vram_gb'] for r in rows):.2f} GB.", "",
         "## 2. Konfiguracje", "",
         "| model | historia | parametry | szerokość | głębokość | pole recepcyjne | s / epokę (śr.) |",
         "|---|---:|---:|---:|---:|---:|---:|"]
    for sp in plan["specs"]:
        rr = [r for r in rows if r["id"] == sp["id"]]
        L.append(f"| {sp['id']} | {sp['L']} min | {_n(sp['params'])} | {sp['width']} | {sp.get('depth')} | "
                 f"{sp.get('receptive_field')} | {sum(r['seconds'] for r in rr) / sum(r['epochs'] for r in rr):.1f} |")
    L += ["", "TCN W64 ma głębokość wg reguły pola recepcyjnego i szerokość dopasowaną do budżetu ~2 mln parametrów "
          "(receptura inna niż przy W16 / W32), więc późniejsze porównanie okien TCN nie izoluje samej historii.", "",
          "## 3. J walidacji (9 foldów)", "",
          "| fold | walidacja (UTC) | " + " | ".join(sp["id"] for sp in plan["specs"]) + " |",
          "|---:|---|" + "---:|" * len(plan["specs"])]
    for f in plan["folds"]:
        rr = {r["id"]: r for r in rows if r["fold"] == f["fold"]}
        L.append(f"| {f['fold']} | {f['valid_utc'][0][:10]} → {f['valid_utc'][1][:10]} | "
                 + " | ".join(f"{rr[sp['id']]['J']:.6f} (ep. {rr[sp['id']]['best_epoch']}/{rr[sp['id']]['epochs']})"
                              for sp in plan["specs"]) + " |")
    agg = {}
    for sp in plan["specs"]:
        J = np.array([r["J"] for r in rows if r["id"] == sp["id"]])
        agg[sp["id"]] = (J.mean(), J.std(ddof=1), J.min(), J.max(),
                         np.mean([r["L_position"] for r in rows if r["id"] == sp["id"]]),
                         np.mean([r["F1_TOL5"] for r in rows if r["id"] == sp["id"]]))
    L.append("| **średnia (sd)** | | " + " | ".join(f"**{a[0]:.7f}** ({a[1]:.4f})" for a in agg.values()) + " |")
    L += ["", "| model | średnie J | sd | min | max | śr. L_position | śr. F1_TOL5 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for sid, a in agg.items():
        L.append(f"| {sid} | {a[0]:.7f} | {a[1]:.4f} | {a[2]:.4f} | {a[3]:.4f} | {a[4]:.6f} | {a[5]:.6f} |")
    L += ["", "Pełne metryki (CE, precision / recall, błędne minuty, liczby zmian, macierze pomyłek, krzywe J i straty, "
          "pełne J treningowe najlepszych wag) są w `train.json` każdej pary i w tabeli maszynowej.", "",
          "## 4. Zastrzeżenia", "",
          "- Tylko walidacja developmentu; holdout (2026-08-01 …) nie był wczytywany. Był historycznie oglądany — nigdy "
          "niezależny.",
          "- Specyfikację 57 cech wybrano wcześniej na developmencie zawierającym te bloki walidacji: protokół nie jest "
          "niezależną walidacją selekcji cech. Foldy mają wspólny początek treningu (nie są niezależne).", "",
          "## 5. Zapisy", "",
          f"- Wyniki (poza Git): `{_rel(rd)}/` — `plan.json`, `config_snapshot.json`, `starts.json`, `status.json`, "
          "`times.json`, `comparison.json` (tylko dwie nowe konfiguracje), `fold*/inputs.json`, "
          "`fold*/<model>/train.json`, `best.pt` / `last.pt` (wagi poza Git). Brak `comparison_joint.json` (zamierzone).",
          f"- Tabela maszynowa (18 wierszy model × fold, źródło, pełna precyzja, krzywe): [{csvp.name}]({csvp.name}).",
          "- Log: `logs/student_expanding_stage3.utf8.log`; pomiary: `docs/PERFORMANCE.md` §29.", ""]
    out = rep / f"student_expanding_{stage}_{date}.md"
    out.write_text("\n".join(L), encoding="utf-8")
    return out


def _rel(p: Path) -> str:
    return str(p.relative_to(C.ROOT)).replace("\\", "/")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="stage1")
    ap.add_argument("--date", default="20261112")
    ap.add_argument("--tests", default="not recorded")
    a = ap.parse_args(argv)
    cfg = EX.load_config()
    if a.stage == "stage3":
        print(build_stage3(cfg, a.date, a.tests))
    else:
        print(build_stage2(cfg, a.date) if a.stage == "stage2" else build(cfg, a.stage, a.date))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
