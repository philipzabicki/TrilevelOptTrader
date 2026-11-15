"""Small auditable outputs of the external optimisation; reads saved artefacts only."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from . import common as C
from . import run as R


def small_tables(cfg, led):
    trials, folds = [], []
    for t in led["trials"]:
        complete = []
        for k in range(int(cfg["calendar"]["n_folds"])):
            fd = C.fold_dir(cfg, t["teacher_id"], k)
            r = C.jread(fd / "student" / "result.json")
            if not r or not r.get("complete"):
                continue
            complete.append(r)
            te = C.jread(fd / "teacher.json") or {}
            fe = C.jread(fd / "features" / "selected_features.json") or {}
            row = {"trial": t["name"], "teacher_id": t["teacher_id"], "fold": k,
                   "train_start": r["train_utc"][0], "train_end": r["train_utc"][1],
                   "valid_start": r["valid_utc"][0], "valid_end": r["valid_utc"][1],
                   "n_columns": r["features"]["n_columns"], "training_rows": r["rows"]["training_rows"],
                   "selection_s": fe.get("timing", {}).get("sequence_wall_s"),
                   "solve_s": te.get("timing", {}).get("solve_wall_s"),
                   "labels_s": te.get("timing", {}).get("labels_wall_s"),
                   "gru_s": r["timing"]["train_s"], "replay_s": r["timing"]["replay_s"],
                   "vram_gb": r["model"]["peak_vram_gb"],
                   "features_file": C.rel(fd / "features" / "selected_features.json"),
                   "weights": r["model"]["weights"], "weights_sha256": r["model"]["weights_sha256"],
                   "prediction_sha256": r["prediction"]["sha256"],
                   "result_file": C.rel(fd / "student" / "result.json")}
            for who in ("oracle", "student"):
                a = r[who]
                for key in ("log_equity_ratio", "equity_ratio", "pnl_usdc", "fees", "funding", "costs_usdc",
                            "turnover_usdc", "openings", "closes_real", "open_at_end", "checks_ok"):
                    row[f"{who}_{key}"] = a.get(key)
            folds.append(row)
        p = t["params"]
        fs = [f for f in folds if f["trial"] == t["name"]]
        tm = sum(sum(float(f.get(key) or 0) for key in ("solve_s", "labels_s", "selection_s", "gru_s", "replay_s"))
                 for f in fs)
        # Only complete trials have aggregate PnL / objectives. Partial folds stay in folds.csv.
        done = t["state"] == R.COMPLETE
        trials.append({"trial": t["name"], "teacher_id": t["teacher_id"], "origin": t["origin"],
                       **p, "X": t["X"], "Y": t["Y"], "status": t["state"], "folds_done": len(complete),
                       "student_pnl_usdc": sum(r["student"]["pnl_usdc"] for r in complete) if done else None,
                       "oracle_pnl_usdc": sum(r["oracle"]["pnl_usdc"] for r in complete) if done else None,
                       "student_positive_folds": sum(r["student"]["pnl_usdc"] > 0 for r in complete) if done else None,
                       "stage_seconds_sum": tm, "proposed_at": t["proposed_at"], "told_at": t["told_at"]})
    return trials, folds


def plots(out: Path, trials: list, sel: dict | None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    done = [t for t in trials if t["status"] == R.COMPLETE]
    if not done:
        return []
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    ax.scatter([t["X"] for t in done], [t["Y"] for t in done], label="Obserwacje developmentu")
    for t in done:
        ax.annotate(t["trial"], (t["X"], t["Y"]), xytext=(4, 5), textcoords="offset points")
    ax.scatter([0], [0], marker="s", color="grey", label="FLAT")
    if sel:
        front = sorted((t for t in done if t["trial"] in sel["front"]), key=lambda t: t["X"])
        ax.plot([t["X"] for t in front], [t["Y"] for t in front], color="tab:orange", label="Front Pareto")
        best = next(t for t in done if t["trial"] == sel["selected"])
        ax.scatter([best["X"]], [best["Y"]], marker="*", s=180, color="tab:red", label=f"Wybór: {best['trial']}")
    ax.set(xlabel="X: średni log equity Oracle'a", ylabel="Y: średni log equity Studenta",
           title="Rzeczywiste obserwacje; wybór na developmencie")
    ax.legend()
    fig.savefig(out / "pareto.png", dpi=160)
    plt.close(fig)
    fig, axs = plt.subplots(1, 4, figsize=(15, 4), layout="constrained")
    for ax, key in zip(axs, ("f", "h_min", "tau", "W")):
        points = [t for t in done if t[key] is not None]
        ax.scatter([t[key] for t in points], [t["Y"] for t in points])
        for t in points:
            ax.annotate(t["trial"], (t[key], t["Y"]), fontsize=8)
        if key in ("f", "tau"):
            ax.set_xscale("log")
        ax.set(xlabel=key, ylabel="Y")
        ax.axhline(0, color="grey", linewidth=0.7)
    unl = [t for t in done if t["f_mode"] == "unlimited"]
    axs[0].set_title("unlimited: " + ", ".join(f"{t['trial']} Y={t['Y']:.4g}" for t in unl), fontsize=9)
    fig.suptitle("Pojedyncze obserwacje; bez interpolacji mapy optimum")
    fig.savefig(out / "parameters_Y.png", dpi=160)
    plt.close(fig)
    return ["pareto.png", "parameters_Y.png"]


def fmt(x, digits=5):
    return "—" if x is None else f"{x:.{digits}g}"


def build(cfg):
    plan, led = R.require_plan(cfg)
    out = C.ROOT / "reports" / "oracle_external_opt"
    out.mkdir(parents=True, exist_ok=True)
    trials, folds = small_tables(cfg, led)
    for name, rows in (("trials", trials), ("folds", folds), ("calendar", plan["calendar"])):
        C.jwrite(rows, out / f"{name}.json")
        if rows:
            # Calendar contains list-valued columns; flatten these for CSV.
            csvrows = [{k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in r.items()} for r in rows]
            pl.DataFrame(csvrows, infer_schema_length=None).write_csv(out / f"{name}.csv")
    for name in ("plan", "checks", "first_fold", "eta", "winner_check", "sessions", "environment", "plan_amendments"):
        value = C.jread(C.run_dir(cfg) / f"{name}.json")
        if value is not None:
            C.jwrite(value, out / f"{name}.json")
    done = [t for t in trials if t["status"] == R.COMPLETE]
    full = len(done) == R.authorised(led)
    sel = R.selection(cfg, led) if done and full else None
    C.jwrite(sel, out / "selection.json")
    pending = next((t for t in led["trials"] if t["state"] == R.PENDING), None)
    C.jwrite(pending, out / "pending_proposal.json")
    winner = None
    if sel:
        best = next(t for t in trials if t["trial"] == sel["selected"])
        wf = [f for f in folds if f["trial"] == best["trial"]]
        winner = {"trial": best, "selection": sel, "fold_artifacts": wf,
                  "deployment_model": None, "note": "Nine fold models that produced this development score."}
        C.jwrite(winner, out / "winner.json")
    made = plots(out, trials, sel)
    target = C.ROOT / "reports" / "oracle_external_opt_20261115.md"
    lines = []
    if sel is None:
        lines.append(f"Przebieg nieukończony: {len(folds)}/72 foldów, {len(done)}/8 pełnych ocen. Algorytm nie wybrał jeszcze "
                     "konfiguracji; X/Y i propozycja TPE po ośmiu wynikach nie są dostępne.")
    else:
        b = winner["trial"]
        warning = "Wszyscy ukończeni Studenci mają ujemne Y. " if sel["all_Y_negative"] else ""
        label = "Wybrana" if full else "Tymczasowo wybrana w nieukończonym przebiegu"
        lines.append(f"{warning}{label} konfiguracja {b['trial']}: f={b['f_mode'] if b['f'] is None else repr(b['f'])}, "
                     f"h_min={b['h_min']}, τ={repr(b['tau'])}, W={b['W']}; X={b['X']:.6g}, Y={b['Y']:.6g}. "
                     f"Student: suma PnL {b['student_pnl_usdc']:.2f} USDC na dziewięciu osobnych rachunkach po "
                     f"10 000 USDC, dodatnie foldy {b['student_positive_folds']}/9. FLAT: X=Y=0, PnL=0.")
        ys = [r["student_log_equity_ratio"] for r in winner["fold_artifacts"]]
        lines.append(f"Rozrzut Y po foldach zwycięzcy: min {min(ys):.6g}, mediana {np.median(ys):.6g}, "
                     f"max {max(ys):.6g}; odchylenie standardowe {np.std(ys):.6g}. Koszt etapów pełnej próby "
                     f"{b['stage_seconds_sum'] / 60:.2f} min (suma czasów etapów, z częściowym współbieżnym wykonaniem). "
                     f"Reguła wyboru: {sel['rule']}; front {', '.join(sel['front'])}.")
    if pending and pending.get("origin") == "tpe":
        lines.append("Kolejna propozycja TPE jest zapisana jako PENDING, bez oceny: " + json.dumps(pending["params"]) + ".")
    lines += [f"Stan: **{'COMPLETE' if full else 'INCOMPLETE'}**, {len(done)}/8 pełnych ocen, {len(folds)}/72 foldów. "
              f"Ostatnia aktualizacja: {C.now()}.",
              "Wynik jest wyborem na developmencie: walidacje zasilają optymalizator. Dane od 2026-08-01 nie były "
              "wczytywane. Archiwum 216 nie dostarcza kandydatów, wyników, priorytetów ani siatek. Modele zwycięzcy "
              "to dziewięć modeli foldowych, bez modelu końcowego do wdrożenia.",
              "Domeny i budżety pochodzą z propozycji pierwszego przebiegu w instrukcji, zostały jawnie zapisane w "
              "configu przed wynikami; nie są dowiedzionym optimum. Seed 37; LHS 8; później TPE 2×max, rozruch 8; "
              "f warunkowe finite/unlimited, wartości float zachowane dokładnie. K przeliczane dla każdego horyzontu. "
              "h_min=1 reprezentuje alias 0/1.",
              "BASE25 base-2.1-mc, naprawa seed 37; zwykła v5, 5 foldów wewnątrz treningu zewnętrznego foldu, "
              "próbka do 8192/2048, 3 przesunięcia, dwa przejścia × 9 generatorów × 64 poprawne konfiguracje. "
              "GRU W16 L, szerokość 456, 2 warstwy, 3 stałe epoki, horyzont LR 15. Własne preprocessing i model "
              "każdego foldu. K i h_min nauczyciela nie ograniczają wykonawcy Studenta.",
              "Backend: Polars do selektywnego odczytu i tabel, NumPy i istniejące kernele Numba do Oracle'a, "
              "joint v2 i v5; PyTorch/CUDA do GRU. Nie deklarujemy nowego przyspieszenia względem starego pipeline'u. "
              "Istotne tolerancje i polityki księgowe zachowane z kontraktów. Czasy solve mogą obejmować trafienie "
              "w cache; teacher.json zachowuje również pierwotne czasy solvera. Zimnego JIT nie należy utożsamiać "
              "z czasem rozgrzanych etapów.",
              "Ustawienia wykonawcze sesji: `oracle_external_opt/sessions.json`; plan i komenda odtworzenia: "
              "`oracle_external_opt/plan.json`, `scripts/run_oracle_external_opt.ps1`. Hash danych rynku jest "
              "sprawdzany z istniejącą kalibracją; loader Polars filtruje przed materializacją. Ścieżki sprawdzane "
              "replayem, q przez bramkę joint v2; kontrola TPE i wznowienia na taniej funkcji jest testem "
              "technicznym, nie wynikiem rynkowym."]
    first = C.jread(C.run_dir(cfg) / "first_fold.json")
    if first:
        lines.append("Pierwszy rzeczywisty fold pierwszej próby (wchodzi do wyniku):\n\n| Etap | Sekundy |\n| --- | ---: |\n" +
                     "\n".join(f"| {k} | {v:.3f} |" for k, v in first.items() if k.endswith("_s") and isinstance(v, (int, float))) +
                     "\n\nSzczyt RSS (GiB): " + json.dumps(first["peak_rss_gib"]) +
                     f"; VRAM {first['peak_vram_gb']:.3f} GB. Generowanie i ocena v5 to sumy czasu workerów, "
                     "nie czasy ścienne. ETA i założenia zapisano w `oracle_external_opt/eta.json`.")
    lines.append("| Próba | f | h_min | τ | W | X | Y | PnL Studenta USDC | Foldy | Stan |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |\n" +
                 "\n".join(f"| {t['trial']} | {fmt(t['f']) if t['f'] is not None else 'unlimited'} | {t['h_min']} | "
                            f"{fmt(t['tau'])} | {t['W']} | {fmt(t['X'])} | {fmt(t['Y'])} | "
                            f"{fmt(t['student_pnl_usdc'])} | {t['folds_done']}/9 | {t['status']} |" for t in trials))
    lines.append("Tabele: [próby](oracle_external_opt/trials.csv), [foldy](oracle_external_opt/folds.json), "
                 "[kalendarz](oracle_external_opt/calendar.json), [wybór](oracle_external_opt/selection.json), "
                 "[artefakty zwycięzcy](oracle_external_opt/winner.json). Wykresy pokazują rzeczywiste obserwacje; "
                 "osiem punktów nie daje dokładnej mapy optimum.")
    lines.extend(f"![{name}](oracle_external_opt/{name})" for name in made)
    selected_n = int(winner["trial"]["trial"][1:]) if winner else 0
    lines.append("Polecenia (z katalogu repo, PowerShell):\n\n```powershell\n"
                 "scripts/run_oracle_external_opt.ps1                     # status\n"
                 "scripts/run_oracle_external_opt.ps1 -Run                # wznowienie w tym samym budżecie\n"
                 f"scripts/run_oracle_external_opt.ps1 -Fold {selected_n},0   # odtworzenie rachunków jednego foldu\n"
                 "scripts/run_oracle_external_opt.ps1 -CheckWinner -Report # ponowne sprawdzenie zwycięzcy\n"
                 "scripts/run_oracle_external_opt.ps1 -Continue 1         # dopiero po nowej jawnej decyzji: próba 9\n"
                 "```\n\nWznowienie treningu/sele­kcji od checkpointu: `-Run`. Brakujące foldy nie są zastępowane zerami. "
                 "Duże artefakty pozostają w `data/results/extopt/` poza Git; małe pliki raportu zawierają ich adresy "
                 "i hashe. Dodatkowy budżet nie został przyznany przez samo zapisanie powyższej komendy.")
    target.write_text("\n\n".join(lines) + "\n", encoding="utf-8")
    C.log(f"report: {C.rel(target)} ({len(done)} complete trials, {len(folds)} folds)")
    return {"report": C.rel(target), "trials": len(done), "folds": len(folds)}
