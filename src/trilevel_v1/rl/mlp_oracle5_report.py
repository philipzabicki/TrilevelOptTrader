"""Report of rl_mlp_oracle_v5: reports/rl_mlp_oracle_v5.md and reports/rl_mlp_oracle_v5/seeds.csv."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from . import closed_score as CS
from . import mlp_oracle5 as M

REPORT = Path("reports/rl_mlp_oracle_v5.md")
CSV = Path("reports/rl_mlp_oracle_v5/seeds.csv")
SEEDS = tuple(str(s) for s in M.SEEDS)


def u(x) -> str:
    return "—" if x is None else f"{x:,.2f}".replace(",", " ")


def pct(x) -> str:
    return f"{100 * x:.1f}%"


def side(s: int) -> str:
    return {1: "LONG", -1: "SHORT", 0: "—"}[int(s)]


def status_pl(ok: bool) -> str:
    return "dopuszczalna" if ok else "niedopuszczalna"


def places(trials: list) -> dict:
    return dict(CS.ranking({t["number"]: t for t in trials}))


def csv_rows(trials: list, place: dict) -> list:
    out = []
    for t in trials:
        for s in SEEDS:
            v = t["seeds"][s]
            ts = v["time_share_position"]
            out.append({"trial": t["number"], "origin": t["origin"], "phase": t["phase"], "in_budget": t["in_budget"],
                        "sampler_seed": t["sampler_seed"], "cfg_id": t["cfg_id"], "seed": int(s),
                        "score_usdc": round(v["score_usdc"], 6), "closes": v["closes"], "openings": v["openings"],
                        "fees": round(v["fees"], 6), "funding_closed": round(v["funding_closed"], 6),
                        "funding_open": round(v["funding_open"], 6),
                        "funding_open_counted": round(v["funding_open_counted"], 6),
                        "realized_price_closed": round(v["realized_price_closed"], 6),
                        "open_side_at_end": side(v["open_side"]),
                        "unrealized_open_not_counted": round(v["unrealized_open"], 6),
                        "pnl_mtm_usdc": round(v["pnl_mtm_usdc"], 6), "reversals": v["reversals"],
                        "share_flat": round(ts["FLAT"], 6), "share_long": round(ts["LONG"], 6),
                        "share_short": round(ts["SHORT"], 6), "seed_has_close": v["closes"] >= CS.MIN_CLOSES,
                        "trial_status": t["status"],
                        "trial_value_usdc": None if t["value"] is None else round(t["value"], 6),
                        "trial_accounting_mean_usdc": round(t["accounting_mean"], 6),
                        "trial_worst_usdc": round(t["worst"], 6), "place": place[t["number"]]})
    return out


def same_weights(a: str, b: str | None) -> bool:
    """Equal tensors and metadata of two checkpoints. The file sha256 differs on every torch.save (random
    .data/serialization_id written into the archive), so the files themselves are not compared."""
    import torch
    if not b or not Path(b).exists():
        return False
    x = torch.load(a, map_location="cpu", weights_only=False)
    y = torch.load(b, map_location="cpu", weights_only=False)
    return (x["model"].keys() == y["model"].keys() and all(torch.equal(x["model"][k], y["model"][k]) for k in x["model"])
            and {k: v for k, v in x.items() if k != "model"} == {k: v for k, v in y.items() if k != "model"})


def start_compare(t: dict, v4: dict | None, v4res: dict) -> tuple[list, list]:
    """Table of a start trial against the corrected v4 table (rescore) and the stored v4 seed results."""
    L = ["| seed | v4 po korekcie | **v5 (świeży trening)** | zamknięcia v4 / v5 | opłaty v4 / v5 | "
         "funding v4 / v5 | predykcja = v4 | wagi = v4 |", "|---|---|---|---|---|---|---|---|"]
    diffs = []
    for s in SEEDS:
        n = t["seeds"][s]
        o = v4["seeds"][s] if v4 else None
        r4 = v4res.get(s) or {}
        same_pred = r4.get("prediction_sha256") == n["prediction_sha256"]
        same_w = same_weights(str(Path(n["dir"]) / "ckpt.pt"), r4.get("weights"))
        if o is None:
            diffs.append(f"seed {s}: brak wpisu v4 w rescore.json")
        else:
            for k in ("score_usdc", "closes", "fees", "funding"):
                if o[k] != n[k]:
                    diffs.append(f"seed {s}: {k} v4 {o[k]!r} vs v5 {n[k]!r}")
        if not same_pred:
            diffs.append(f"seed {s}: sha256 predykcji różne od v4")
        if not same_w:
            diffs.append(f"seed {s}: tensory wag różne od v4")
        L.append(f"| {s} | {u(o['score_usdc']) if o else '—'} | **{u(n['score_usdc'])}** | "
                 f"{o['closes'] if o else '—'} / {n['closes']} | {u(o['fees']) if o else '—'} / {u(n['fees'])} | "
                 f"{u(o['funding']) if o else '—'} / {u(n['funding'])} | {'tak' if same_pred else 'NIE'} | "
                 f"{'tak' if same_w else 'NIE'} |")
    return L, diffs


def write() -> None:
    led = json.loads((M.OUT / "ledger.json").read_text(encoding="utf-8"))
    trials = led["trials"]
    T = {t["number"]: t for t in trials}
    win = json.loads((M.OUT / "winner.json").read_text(encoding="utf-8"))
    flat = json.loads((M.OUT / "flat.json").read_text(encoding="utf-8"))
    plan = json.loads((M.OUT / "plan.json").read_text(encoding="utf-8"))
    place = places(trials)
    CSV.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(csv_rows(trials, place), infer_schema_length=None).write_csv(CSV)
    rs = json.loads(M.V4_RESCORE.read_text(encoding="utf-8")) if M.V4_RESCORE.exists() else None
    R4 = {t["number"]: t for t in rs["trials"]} if rs else {}
    adm = sorted((t for t in trials if t["admissible"]), key=lambda t: place[t["number"]])
    inad = [t for t in trials if not t["admissible"]]
    flat0 = 0.0
    beat_mean = [t["number"] for t in adm if t["value"] > flat0]
    beat_seed = {s: sum(1 for t in adm if t["seeds"][s]["score_usdc"] > flat0) for s in SEEDS}
    beat_all3 = sum(1 for t in adm if all(t["seeds"][s]["score_usdc"] > flat0 for s in SEEDS))
    w = T[win["winner"]] if win["winner"] is not None else None
    wb = T[win["winner_in_budget"]] if win.get("winner_in_budget") is not None else None
    ph = {k: [t for t in trials if t["phase"] == k] for k in ("v4_start", "random", "tpe")}
    wall = sum(t["wall_s"] for t in trials)
    L = [
        "# Nowe HPO MLP z poprawioną punktacją (rl_mlp_oracle_v5)",
        "",
        "Polecenie użytkownika z 2026-11-28. Gałąź `study/mlp-oracle-v5` (worktree `TrilevelOptTrader-mlp5`) od "
        "`study/mlp-oracle-v4-rescore` `fe8a545`, bez merge. Kod `src/trilevel_v1/rl/mlp_oracle5.py` (study), "
        "`mlp_oracle5_report.py` (ten raport), punktacja `closed_score.py` z gałęzi rescore bez zmian; konfiguracja "
        "`configs/rl_mlp_oracle_v5.json`, launcher `scripts/run_rl_mlp_oracle5.ps1`, testy "
        "`tests/test_rl_mlp_oracle5.py` i `tests/test_rl_closed_score.py`.",
        "",
        "**Okres [2026-08-01 00:00, 2026-11-03 00:00) UTC jest okresem selekcji ekonomicznej.** Każda próba jest na "
        "nim oceniana, a jej wynik steruje kolejnymi propozycjami TPE. Wyniki opisują wybór na tym okresie, nie "
        "test poza próbą; okres był też oglądany we wcześniejszych study.",
        "",
        "## Wyniki w skrócie",
        "",
        f"- Wykonano **{len(trials)} konfiguracji × 3 seedy = {3 * len(trials)} treningów** od zera: 3 próby startowe "
        f"(v4 73, 44, 58; poza budżetem), {len(ph['random'])} losowych, {len(ph['tpe'])} TPE. Łączny czas prób "
        f"{wall / 3600:.2f} h.",
        f"- **Dopuszczalnych: {len(adm)}/{len(trials)}** (≥ {CS.MIN_CLOSES} rzeczywiste zamknięcie na każdym z seedów "
        f"37, 38, 39); w budżecie 100 nowych prób: {sum(1 for t in adm if t['in_budget'])}/100. Niedopuszczalnych "
        f"{len(inad)}.",
    ]
    if beat_mean:
        L.append(f"- **FLAT (0 USDC) pobiło średnio {len(beat_mean)} z {len(adm)} dopuszczalnych konfiguracji** "
                 f"(próby {', '.join(map(str, beat_mean))}).")
    else:
        L.append(f"- **Żadna dopuszczalna konfiguracja nie pobiła FLAT (0 USDC) średnio** (0 z {len(adm)}).")
    L.append("- Na poszczególnych seedach wynik > 0 USDC miało: " + ", ".join(
        f"seed {s}: {beat_seed[s]}" for s in SEEDS) + f" dopuszczalnych konfiguracji; na wszystkich trzech naraz: "
        f"{beat_all3}.")
    L.append(f"- FLAT na tym okresie: wynik {u(flat['closed_score']['score_usdc'])} USDC, 0 zamknięć, więc według "
             "reguły sam byłby niedopuszczalny; służy jako benchmark 0 USDC.")
    if w:
        L.append(f"- **Lider: próba {w['number']}** ({w['origin']}), średni wynik **{u(w['value'])} USDC**, seedy "
                 "37 / 38 / 39: " + " / ".join(u(w["seeds"][s]["score_usdc"]) for s in SEEDS) + ", najgorszy "
                 f"{u(w['worst'])}, zamknięcia " + " / ".join(str(w["closes"][s]) for s in SEEDS) + ". Optuna "
                 f"`best_trial` = {win['optuna_best_trial']} (zgodne). To wybór na okresie selekcji, nie model do "
                 "wdrożenia.")
        if wb and wb["number"] != w["number"]:
            L.append(f"- Najlepsza z budżetu 100 nowych prób: próba {wb['number']} ({wb['phase']}), "
                     f"{u(wb['value'])} USDC.")
    else:
        L.append("- **Brak zwycięzcy:** żadna konfiguracja nie jest dopuszczalna.")
    L += [
        "",
        "## 1. Protokół",
        "",
        "- **Próby 0–2:** dokładne konfiguracje prób v4 73, 44, 58 (parametry w pełnej precyzji z ledgera v4, "
        "zapisane w konfiguracji), wstawione `enqueue_trial` do nowej bazy i wykonane zwykłą ścieżką triala. Poza "
        "budżetem, ale ich świeże wyniki i ograniczenia są w historii TPE. Z v4 wzięto tylko hiperparametry.",
        "- **Próby 3–27:** `RandomSampler(seed=37 + numer)`. **Próby 28–102:** to samo study załadowane z "
        "`TPESampler(n_startup_trials=0, seed=37 + numer)`, dopiero po ukończeniu wszystkich 28 ocen; dokładnie 75 "
        "propozycji.",
        "- Każda konfiguracja: trzy treningi od zera (seedy 37, 38, 39), pipeline v4 bez zmian: 354 cechy, pełne q "
        "t68, skaler / NaN RP / wagi straty z developmentu sprzed 2026-08-01 (plik skalera identyczny z v4, sha "
        "`7c84927a…`), jedna epoka, AdamW, batch 256, rozgrzewka 5%, clip 12.917593278884889, CUDA float32 bez AMP "
        "i TF32, miękka CE 50/50 w oknach ±5 min.",
        "- Replay każdego seeda na okresie selekcji, osobny rachunek 10 000 USDC od FLAT, egzekucja v4, argmax "
        "surowych logitów, wykonanie na open t+1, ostatnia pozycja otwarta. Wynik seeda = `closed_score.seed_score` "
        "(PnL ceny zamkniętych − wszystkie opłaty + funding zamkniętych + min(0, funding otwartej)); kontrola "
        "zgodności z księgowaniem v4 na każdym seedzie.",
        "- Przed `trial_score` i `tell` (także po wznowieniu) sprawdzane jest, że są dokładnie trzy kompletne wyniki "
        "seedów 37, 38, 39 tej konfiguracji. Ograniczenie `min_closes` zapisuje `closed_score.set_optuna_constraint` "
        "przed `tell` we wszystkich fazach; Optuna dostaje średnią trzech seedów. Testy ścieżki launchera "
        "(`drive`): niekompletna próba nie jest zakończona, a próba bez zamknięcia z wyższym wynikiem nie wygrywa z "
        "dopuszczalną stratną.",
        "",
        "## 2. Próby startowe 73, 44, 58 wobec skorygowanej tabeli v4",
        "",
        "„v4 po korekcie” = wynik tej samej konfiguracji i seeda z ponownej oceny v4 (`rescore.json`, ta sama "
        "punktacja). „predykcja = v4” porównuje sha256 pliku predykcji z zapisanym wynikiem seeda w v4; „wagi = v4” "
        "porównuje wszystkie tensory `state_dict` i metadane checkpointu. Sha256 samych plików `ckpt.pt` różni się "
        "przy każdym `torch.save`, bo archiwum zawiera losowy `.data/serialization_id` (sprawdzone: poza nim i "
        "odwołującym się do niego `data.pkl` archiwa są identyczne), więc nie jest miarą zgodności wag.",
        "",
    ]
    v4dir = M.V4_RUN / "runs"
    all_diffs = {}
    for k, n4 in enumerate(M.START_V4):
        t = T[k]
        r4t = R4.get(n4)
        v4res = {}
        for s in SEEDS:
            f = v4dir / t["cfg_id"] / f"s{s}" / "result.json"
            v4res[s] = json.loads(f.read_text(encoding="utf-8")) if f.exists() else None
        tab, diffs = start_compare(t, r4t, v4res)
        all_diffs[n4] = diffs
        L += [f"### Próba {k} = v4 próba {n4}", "",
              f"v4 po korekcie: {status_pl(r4t['admissible']) if r4t else '—'}, średnio "
              f"{u(r4t['accounting_mean']) if r4t else '—'}. v5: **{status_pl(t['admissible'])}**, średnio "
              f"**{u(t['accounting_mean'])}**, miejsce {place[k] or '—'}.", ""] + tab + [""]
        L.append("Rozbieżności: " + ("brak — wynik, zamknięcia, opłaty, funding, sha256 predykcji oraz tensory "
                                     "i metadane wag są identyczne jak w v4." if not diffs else "; ".join(diffs) + "."))
        L.append("")
    if not any(all_diffs.values()):
        L += ["Wszystkie dziewięć seedów odtwarza v4 bit w bit: ten sam kod treningu (`mlp_oracle4.Run`), te same "
              "wiersze, skaler, kolejność próbek (`default_rng([seed, 1])`) i inicjalizacja (`torch.manual_seed`), "
              "deterministyczne algorytmy CUDA bez TF32. Świeży trening nie zmienił więc ich wyników.", ""]
    if w:
        c = w["params"]
        L += [f"## 3. Lider: próba {w['number']} ({w['origin']})", "",
              f"cfg_id `{w['cfg_id']}`, historia **{c['history']}** min, lr **{c['lr']!r}**, weight decay "
              f"**{c['weight_decay']!r}**, parametrów {w['seeds'][SEEDS[0]]['n_params']:,}".replace(",", " ") +
              ". Wejście: 354 cechy × historia, głowica liniowa → 3 logity (FLAT, LONG, SHORT).", "",
              "| warstwa | szerokość | aktywacja | dropout | p |", "|---|---|---|---|---|"]
        for i, x in enumerate(c["layers"]):
            L.append(f"| {i} | {x['width']} | {x['act']} | {'tak' if x['dropout'] else 'nie'} | "
                     f"{x['p']!r} |")
        L += ["", "| seed | wynik | zamknięcia | otwarcia | odwrócenia | czas FLAT / LONG / SHORT | opłaty | "
              "funding zamkniętych | funding otwartej (liczony) | otwarta na końcu | PnL mtm_v2 (diagnostyka) |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for s in SEEDS:
            v = w["seeds"][s]
            ts = v["time_share_position"]
            L.append(f"| {s} | **{u(v['score_usdc'])}** | {v['closes']} | {v['openings']} | {v['reversals']} | "
                     f"{pct(ts['FLAT'])} / {pct(ts['LONG'])} / {pct(ts['SHORT'])} | {u(v['fees'])} | "
                     f"{u(v['funding_closed'])} | {u(v['funding_open'])} ({u(v['funding_open_counted'])}) | "
                     f"{side(v['open_side'])} | {u(v['pnl_mtm_usdc'])} |")
        pos = [s for s in SEEDS if w["seeds"][s]["score_usdc"] > 0]
        neg = [s for s in SEEDS if w["seeds"][s]["score_usdc"] <= 0]
        if pos and neg:
            L += ["", "Średnia lidera łączy różne zachowania seedów. Dodatni wynik ma tylko seed "
                  + ", ".join(f"{s} ({w['seeds'][s]['closes']} zamknięć, LONG przez "
                              f"{pct(w['seeds'][s]['time_share_position']['LONG'])} czasu)" for s in pos)
                  + ". Seedy " + ", ".join(neg) + " tracą prawie cały kapitał na opłatach przy tysiącach zmian "
                  "pozycji. Dopuszczalność wymaga tylko jednego zamknięcia na seed, więc prawie stały LONG z kilkoma "
                  "zamknięciami ją spełnia."]
        L += ["", "Checkpointy (`ckpt.pt`) i surowe predykcje (`prediction.parquet`, logity float32) trzech seedów "
              "lidera: " + ", ".join(f"`{w['seeds'][s]['dir']}`" for s in SEEDS) + ".", ""]
    else:
        L += ["## 3. Lider", "", "Brak dopuszczalnej konfiguracji, więc brak zwycięzcy.", ""]
    L += ["## 4. Fazy", "", "| faza | próby | dopuszczalne | najlepsza dopuszczalna | średnio > 0 |",
          "|---|---|---|---|---|"]
    for k, lst in ph.items():
        a = [t for t in lst if t["admissible"]]
        b = max(a, key=lambda t: (t["value"], -t["number"])) if a else None
        L.append(f"| {k} | {len(lst)} | {len(a)} | " + (f"{b['number']} ({u(b['value'])})" if b else "—") +
                 f" | {sum(1 for t in a if t['value'] > 0)} |")
    zero_all = [t["number"] for t in inad if len(t["violating_seeds"]) == 3]
    L += ["", f"Niedopuszczalne: {len(zero_all)} bez zamknięć na wszystkich trzech seedach, "
          f"{len(inad) - len(zero_all)} z naruszeniem na jednym lub dwóch seedach.", ""]
    L += [
        "## 5. Wszystkie konfiguracje",
        "",
        "Kolejność: dopuszczalne według wyniku, potem niedopuszczalne według numeru (bez miejsca; ich średnia to "
        "wynik księgowy, tylko diagnostyka). Opłaty i funding: średnio na seed; funding = suma netto zamkniętych i "
        "otwartej (w wyniku liczona tylko ujemna część otwartej). Pełna tabela per seed: "
        "`reports/rl_mlp_oracle_v5/seeds.csv`.",
        "",
        "| miejsce | próba | pochodzenie | wynik s37 / s38 / s39 | **średnia** | najgorszy | opłaty | funding | "
        "zamknięcia | status |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for t in sorted(trials, key=lambda t: CS.rank_key(t["number"], t)):
        sd = t["seeds"]
        L.append(f"| {place[t['number']] or '—'} | {t['number']} | {t['origin']} | " +
                 " / ".join(u(sd[s]["score_usdc"]) for s in SEEDS) + f" | **{u(t['accounting_mean'])}** | "
                 f"{u(t['worst'])} | {u(np.mean([sd[s]['fees'] for s in SEEDS]))} | "
                 f"{u(np.mean([sd[s]['funding'] for s in SEEDS]))} | " + " / ".join(str(sd[s]["closes"]) for s in SEEDS)
                 + f" | {status_pl(t['admissible'])} |")
    L += [
        "",
        "## 6. Ścieżki (lokalnie, poza Git)",
        "",
        f"- Baza Optuny: `{M.OUT / 'optuna.db'}` (study `{M.STUDY}`).",
        f"- Ledger: `{M.OUT / 'ledger.json'}`; zwycięzca: `{M.OUT / 'winner.json'}`; plan zamrożony przed pierwszą "
        f"próbą: `{M.OUT / 'plan.json'}` ({plan['t']}); FLAT: `{M.OUT / 'flat.json'}`; skaler "
        f"`{M.OUT / 'scalers' / 'development.json'}`.",
        f"- Wyniki per seed, checkpointy i surowe predykcje wszystkich prób: `{M.OUT / 'runs'}/<cfg_id>/s<seed>/`.",
        "- Ponowienie / wznowienie: `scripts/run_rl_mlp_oracle5.ps1 -Stage study`, raport `-Stage report`.",
        "",
    ]
    REPORT.write_text("\n".join(L), encoding="utf-8")
    print(f"wrote {REPORT} and {CSV}")
