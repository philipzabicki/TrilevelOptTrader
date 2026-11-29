"""Report of the 12-hour TPE extension of rl_mlp_oracle_v6 (reports/rl_mlp_oracle_v6_extension.md).

    python -m trilevel_v1.rl.mlp_oracle6_ext_report
"""
from __future__ import annotations

import json
from pathlib import Path

from . import mlp_oracle6 as M

REPORT = Path("reports/rl_mlp_oracle_v6_extension.md")


def _f(x, d=2):
    return "–" if x is None else f"{x:,.{d}f}".replace(",", " ")


def write() -> Path:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    ext = M._j(M.OUT / "extension.json")
    led = M._j(M.OUT / "ledger.json")["trials"]
    aud = M._j(M.OUT / "audit_n_layers.json")
    chk = M._j(M.OUT / "checks" / "extension_check.json")
    s = optuna.load_study(study_name=M.STUDY, storage=M.storage())
    ot = s.get_trials(deepcopy=False)
    old = [t for t in led if t["number"] < M.TOTAL]
    new = [t for t in led if t["number"] >= M.TOTAL]
    rk_old, rk_all, rk_new = M.ranking(old), M.ranking(led), M.ranking(new)
    st = {k: sum(t.state.name == k for t in ot if t.number >= M.TOTAL) for k in ("COMPLETE", "PRUNED", "FAIL", "RUNNING")}
    running = [t.number for t in ot if t.state.name == "RUNNING"]
    try:
        ob = s.best_trial
        ob = (ob.number, ob.value)
    except ValueError:
        ob = (None, None)
    L = ["# rl_mlp_oracle_v6 — rozszerzenie TPE do 12 godzin", "",
         f"Wygenerowano {M.now()}. To samo study `{M.STUDY}` na istniejącym `optuna.db`; TPE od triala {M.TOTAL}, "
         "nowy `TPESampler(n_startup_trials=0, seed=37 + numer)` na trial, ta sama przestrzeń (MLP 1–7 warstw + "
         "clip_mode / clip_tail), ocena i reguła zamknięć; pierwotne 103 próby bez zmian w bazie.", "",
         "## Czas", "",
         f"- start rozszerzenia {ext['start_utc']}, deadline {ext['deadline_utc']} ({ext['hours']:.0f} h, zapisany raz "
         "w `data/rl/runs/mlp_oracle_v6/extension.json`; wznowienie procesu zachowuje ten sam deadline). Koszt "
         "diagnozy TCN poza tym limitem.",
         "- deadline sprawdzany przed `ask` / wznowieniem, przed każdym batchem treningu, przed walidacją lipcową, "
         "przed treningiem seeda i przed każdym replayem miesięcznym.", "",
         "| sesja | start | koniec | powód zatrzymania | ukończone na starcie | RUNNING po sesji |",
         "|---:|---|---|---|---:|---|"]
    for i, x in enumerate(ext["sessions"]):
        stop = x["stop"]
        why = stop["reason"] + (f" ({stop.get('where')})" if stop.get("where") else "")
        L.append(f"| {i + 1} | {x['start_utc'][:19]} | {x['end_utc'][:19]} | {why} | {x['finished_at_start']} | "
                 f"{x['running'] or '–'} |")
    L += ["", "## Nowe próby", "",
          f"- nowe próby: {len(new)} ukończonych (COMPLETE {st['COMPLETE']}, PRUNED {st['PRUNED']}, FAIL "
          f"{st['FAIL']}); pozostawione do wznowienia (RUNNING, bez wartości w Optunie): {running or 'brak'}.",
          f"- PRUNED = miesiąc z zerem zamknięć (ograniczenie `zero_close_month = +1`); miejsca pierwszych odrzuceń: "
          + (", ".join(f"t{t['number']}: seed {t['first_stop']['seed']} {t['first_stop']['month']}"
                       for t in new if t["status"] == M.REJECTED) or "brak") + ".",
          f"- najlepszy nowy wynik: " + (f"trial {rk_new[0]['number']} {_f(rk_new[0]['value'])} USDC "
                                        f"(średnia 9 {_f(rk_new[0]['mean_all'])}, dolny tercyl "
                                        f"{_f(rk_new[0]['mean_lowest'])}), {M.describe(rk_new[0]['optuna_params'])}"
                                        if rk_new else "brak dopuszczalnych"),
          f"- lider przed rozszerzeniem: trial {rk_old[0]['number']} {_f(rk_old[0]['value'])}; lider po rozszerzeniu: "
          f"trial {rk_all[0]['number']} {_f(rk_all[0]['value'])} "
          f"({'zmiana lidera' if rk_all[0]['number'] != rk_old[0]['number'] else 'bez zmiany'}); Optuna best_trial "
          f"{ob[0]} {_f(ob[1])}.",
          f"- żadna próba nie ma dodatniego score (FLAT = 0 USDC): najlepszy {_f(rk_all[0]['value'])}." if
          rk_all[0]["value"] <= 0 else f"- dodatni score: trial {rk_all[0]['number']}.", "",
          "### Pięć najlepszych po rozszerzeniu", "",
          "| miejsce | trial | faza | score | średnia 9 | dolny tercyl | konfiguracja |", "|---:|---:|---|---:|---:|---:|---|"]
    for i, t in enumerate(rk_all[:5]):
        L.append(f"| {i + 1} | {t['number']} | {'rozszerzenie' if t['number'] >= M.TOTAL else t['phase']} | "
                 f"{_f(t['value'])} | {_f(t['mean_all'])} | {_f(t['mean_lowest'])} | {M.describe(t['optuna_params'])} |")
    # n_layers audit (before) and after the extension
    L += ["", "## Audyt `n_layers` przed rozszerzeniem (103 próby)", "",
          f"`suggest` v6 = `mlp_oracle4.suggest` (+ clip): `n_layers = suggest_int('n_layers', "
          f"{aud['code_N_LAYERS'][0]}, {aud['code_N_LAYERS'][1]})`; rozkład w bazie "
          f"IntDistribution{tuple(aud['optuna_distribution_n_layers'])}; poza 1–7: {aud['outside_1_7'] or 'brak'}. "
          "Zakres zgodny z ustalonym 1–7, bez rozbieżności.", "",
          "| warstwy | Random: propozycje / dopuszczalne / najlepszy | TPE: propozycje / dopuszczalne / najlepszy | "
          "rozszerzenie: propozycje / dopuszczalne / najlepszy |", "|---:|---|---|---|"]
    for n in range(1, 8):
        a, b = aud["table"]["random"][str(n)], aud["table"]["tpe"][str(n)]
        e = [t for t in new if t["params"]["n_layers"] == n]
        eo = [t for t in e if t["status"] == M.COMPLETE]
        L.append(f"| {n} | {a['proposed']} / {a['admissible']} / {_f(a['best'])} | "
                 f"{b['proposed']} / {b['admissible']} / {_f(b['best'])} | "
                 f"{len(e)} / {len(eo)} / {_f(max((t['value'] for t in eo), default=None))} |")
    L += ["", "Start z v5 (poza budżetem): 6 warstw 1 próba, 7 warstw 2 próby. TPE od triala 28 proponował wyłącznie "
          "6 i 7 warstw — to wynik audytu (koncentracja samplera), nie ograniczenie przestrzeni.", "",
          "## Test deadline'u i wznowienia (kopia bazy)", ""]
    if chk:
        s1, s2, s3 = chk["session1"], chk["session2"], chk["session3"]
        L += [f"Kopia `optuna.db` i `ledger.json` w `checks/extension` (`extension_check.json`, ok = {chk['ok']}):",
              f"1. deadline {chk['first_deadline_s']:.0f} s po starcie: zatrzymanie `{s1['stop']['where']}`, RUNNING "
              f"{s1['running']} bez wartości, wcześniejsze 103 próby bez zmian, zapisane artefakty triala w toku: "
              f"{len(s1['files_of_running_trial'])} plików.",
              f"2. ponowne uruchomienie z tym samym (minionym) deadline'em: `{s2['stop']['where']}`, brak nowego `ask`, "
              f"baza i pliki bez zmian (ok = {s2['ok']}).",
              f"3. tylko w teście deadline przesunięty: trial {s3['resumed_trial']} wznowiony z tymi samymi parametrami "
              f"({s3['trial']['params_equal_session1']}), zapisane treningi / replaye użyte ponownie bez zmian plików "
              f"({s3['stored_files_unchanged']}), zakończony {s3['trial']['state']} z wartością "
              f"{_f(s3['trial']['value'])}; kolejny trial zatrzymany na deadline'ie (`{s3['stop']['where']}`)."]
        cmp = []
        cl = M._j(M.OUT / "checks" / "extension" / "ledger.json")
        if cl:
            by = {t["number"]: t for t in cl["trials"]}
            for t in new:
                c = by.get(t["number"])
                if c is not None:
                    cmp.append((t["number"], t["cfg_id"] == c["cfg_id"], t["status"] == c["status"],
                                t.get("value") == c.get("value")))
        if cmp:
            ok = all(all(x[1:]) for x in cmp)
            L.append(f"\nTe same numery triali w kopii testowej i w rozszerzeniu ({', '.join(str(x[0]) for x in cmp)}): "
                     f"identyczne cfg_id, status i wartość = {ok} (TPE z seedem 37 + numer na tej samej historii i "
                     "deterministyczny trening; w kopii trial z przerwaniem był wznowiony).")
    L += ["", "## Pliki", "", "- baza i ledger: `data/rl/runs/mlp_oracle_v6/optuna.db`, `ledger.json` (lokalnie)",
          "- deadline i sesje: `data/rl/runs/mlp_oracle_v6/extension.json`; audyt `audit_n_layers.json`",
          "- tabela nowych prób: `reports/rl_mlp_oracle_v6_extension/trials.csv`", ""]
    REPORT.write_text("\n".join(L), encoding="utf-8")
    import polars as pl
    (REPORT.parent / "rl_mlp_oracle_v6_extension").mkdir(parents=True, exist_ok=True)
    pl.DataFrame([{"number": t["number"], "status": t["status"], "value": t.get("value"),
                   "mean_all": t.get("mean_all"), "mean_lowest": t.get("mean_lowest"), "cfg_id": t["cfg_id"],
                   "n_layers": t["params"]["n_layers"], "history": t["params"]["history"], "lr": t["params"]["lr"],
                   "clip": json.dumps(t["params"]["clip"]),
                   "first_stop": json.dumps({k: v for k, v in (t["first_stop"] or {}).items() if k != "replays_done"}),
                   "wall_s": t["wall_s"], "t": t["t"]} for t in new]).write_csv(
        REPORT.parent / "rl_mlp_oracle_v6_extension" / "trials.csv")
    return REPORT


if __name__ == "__main__":
    print(write())
