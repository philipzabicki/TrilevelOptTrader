"""Small report exported from saved nine-fold results; no training or extra campaign."""
from __future__ import annotations

import shutil

from . import common as C, ninefold as N, run as R, student as ST


def report(cfg):
    rd = C.run_dir(cfg)
    plan, ledger = C.jread(rd / "plan.json"), R.load_ledger(cfg)
    if not plan or not ledger:
        raise RuntimeError("missing frozen plan/ledger")
    dest = C.ROOT / "reports/trilevel_ninefold_v3"
    dest.mkdir(parents=True, exist_ok=True)
    complete = N.ranking(ledger["trials"])
    for name in ("plan.json", "source_pilot.json", "trials.json", "student_selection.json"):
        if (rd / name).exists():
            shutil.copyfile(rd / name, dest / name)
    lines = ["# Meta-study dziewięciu foldów v3", "",
             f"Ukończone/przyznane pełne oceny: {R.n_evaluated(ledger)}/{R.authorised(ledger)}.",
             "Etap startowy obejmuje 10 nowych ocen. Całe wyszukiwanie pozostaje otwarte.",
             "Strojenie na developmencie; te same walidacje służą do wspólnego ES po J i oceny ekonomicznej.",
             "Dziewięć osobnych rachunków od FLAT / 10 000 USDC, mtm_v2; bez refitu i holdoutu.", "",
             "| Pozycja | Trial | Pochodzenie | Y | Geometryczny średni zwrot | Epoka | Dodatnie foldy | Najgorszy fold |",
             "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    rows = []
    for rank, t in enumerate(complete, 1):
        tid, s = t["teacher_id"], t["summary"]
        results = [ST.load_result(cfg, tid, f["fold"]) for f in plan["fixed"]["student_cv"]]
        es = C.jread(C.trial_dir(cfg, tid) / "early_stopping.json")
        check = N.aggregate(results, plan["fixed"]["student_cv"], es["selected_epochs"], es["feature_set"])
        if check != s:
            raise RuntimeError("report aggregate differs from saved terminal equities")
        for r in results:
            C.jwrite(r, dest / t["name"] / f"fold{r['fold']}.json")
        for name in ("early_stopping.json", "aggregate.json", "training_timing.json"):
            source = C.trial_dir(cfg, tid) / name
            if source.exists():
                shutil.copyfile(source, dest / t["name"] / name)
        sel = C.jread(C.fold_dir(cfg, tid, 9) / "features/selected_features.json")
        C.jwrite(sel, dest / t["name"] / "selected_features.json")
        rows.append({"name": t["name"], "params": t["params"], "origin": t["origin"], **s})
        lines.append(f"| {rank} | {t['name']} | {t['origin']} | {t['Y']:.12g} | "
                     f"{s['geometric_return']:+.4%} | {s['selected_epochs']} | {s['positive_folds']}/9 | {s['worst_fold']} |")
    lines += ["", "## Kalendarz UTC", "", "| Fold | Trening | Walidacja |", "| --- | --- | --- |"]
    for f in plan["fixed"]["student_cv"]:
        lines.append(f"| {f['fold']} | {' → '.join(f['train_utc'])} | {' → '.join(f['valid_utc'])} |")
    lines += ["", "## Budżet generatorów", "", str(plan["fixed"]["generator_allocations"]),
              "Dwa sekwencyjne przejścia, po 1024 poprawne unikalne oceny; 2048 na trial Oracle’a.", "",
              "## Wyniki foldów", "", "Zwroty dotyczą osobnych rachunków; średnia geometryczna nie jest PnL jednego rachunku.", ""]
    for row in rows:
        lines += [f"- {row['name']}: parametry `{row['params']}`; zwroty foldów "
                  f"`{row['fold_returns']}`; suma PnL dziewięciu osobnych rachunków "
                  f"{row['sum_pnl_nine_separate_accounts_usdc']:.2f} USDC."]
    sessions = C.jread(rd / "sessions.json") or []
    seconds = sum(s.get("wall_s", 0) for s in sessions)
    C.jwrite(rows, dest / "ranking.json")
    C.jwrite(sessions, dest / "sessions.json")
    monitor = C.jread(rd / "resource_monitor.json")
    if monitor:
        C.jwrite(monitor, dest / "resource_monitor.json")
        lines += ["", f"Szczyt sumy RSS procesów: {monitor['peak_worker_rss_gib']:.3f} GiB; "
                  f"VRAM całego urządzenia: {monitor['peak_device_used_mib']:.0f} MiB "
                  "(łącznie z pulpitem/innymi aplikacjami; próbkowanie RSS 2 s, GPU 10 s)."]
    lines += ["", f"Czas zapisanych sesji koordynatora: {seconds:.3f} s ({seconds / 3600:.3f} h).",
              "Czasy wznowionych etapów i zakresy pomiarów w plikach poszczególnych prób.", "",
              "Wznowienie przyznanego budżetu: `scripts/run_trilevel_ninefold.ps1`.",
              "Dodatkowy budżet: `scripts/run_trilevel_ninefold.ps1 -Continue N` (N wymaga decyzji użytkownika).",
              "Następna propozycja po wyczerpaniu budżetu pozostaje PENDING."]
    path = C.ROOT / "reports/trilevel_ninefold_v3.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


if __name__ == "__main__":
    print(report(N.config()))
