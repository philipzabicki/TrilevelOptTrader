"""Report of rl_mlp_oracle_v4: reports/rl_mlp_oracle_v4.md + CSV tables (reads the run directory only).

    python -m trilevel_v1.rl.mlp_oracle4_report
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from . import mlp_oracle4 as M

REP = Path("reports/rl_mlp_oracle_v4.md")
TAB = Path("reports/rl_mlp_oracle_v4")
OUT = M.OUT
SEEDS = [str(s) for s in M.SEEDS]
SIDES = ("FLAT", "LONG", "SHORT")


def usd(x):
    return "—" if x is None else f"{x:,.2f}".replace(",", " ")


def sh(x):
    return f"{x:.3f}"


def arch(p):
    return " · ".join(f"{x['width']} {x['act']}" + (f" do {x['p']:.3f}" if x["dropout"] else " —")
                      for x in p["layers"])


def result(root: Path, cid: str, seed: str) -> dict:
    return M._j(root / cid / f"s{seed}" / "result.json")


def per_seed(root: Path, cid: str) -> dict:
    return {s: result(root, cid, s) for s in SEEDS}


def slash(vals, f=lambda v: str(v)):
    return " / ".join(f(v) for v in vals)


def main() -> int:
    TAB.mkdir(parents=True, exist_ok=True)
    plan, cnt, led = M._j(OUT / "plan.json"), M._j(OUT / "data_counts.json"), M._j(OUT / "ledger.json")
    ref, flat, win = M._j(OUT / "reference_t82.json"), M._j(OUT / "flat.json"), M._j(OUT / "winner.json")
    L = []
    w = L.append

    # ---------------------------------------------------------------- trials (CSV + markdown)
    rows = []
    for t in led["trials"]:
        p = t["params"]
        rs = per_seed(OUT / "runs", t["cfg_id"])
        r = {"trial": t["number"], "origin": t["phase"], "sampler_seed": t["sampler_seed"], "cfg_id": t["cfg_id"],
             "n_layers": p["n_layers"], "layers": json.dumps(p["layers"]), "history": p["history"], "lr": p["lr"],
             "weight_decay": p["weight_decay"], "n_params": rs["37"]["n_params"], "mean_pnl_usdc": t["value"],
             "worst_pnl_usdc": t["worst"]}
        for i, x in enumerate(p["layers"]):
            r.update({f"width_{i}": x["width"], f"act_{i}": x["act"], f"dropout_{i}": x["dropout"],
                      f"dropout_p_{i}": x["p"]})
        for s in SEEDS:
            rp = rs[s]["replay"]
            r.update({f"s{s}_pnl_usdc": rp["pnl_usdc"], f"s{s}_fees": rp["fees"], f"s{s}_funding": rp["funding"],
                      f"s{s}_trades": rp["trades"], f"s{s}_openings": rp["openings"], f"s{s}_reversals": rp["reversals"],
                      **{f"s{s}_time_{k.lower()}": rp["time_share_position"][k] for k in SIDES},
                      f"s{s}_train_loss": rs[s]["train_loss_mean"], f"s{s}_clipped_share": rs[s]["clipped_share"],
                      f"s{s}_train_s": rs[s]["train_s"]})
        rows.append(r)
    cols = sorted({k for r in rows for k in r}, key=lambda k: (list(rows[0]).index(k) if k in rows[0] else 10 ** 6, k))
    pl.DataFrame([{k: r.get(k) for k in cols} for r in rows], infer_schema_length=None).write_csv(TAB / "trials.csv")
    rank = {r["trial"]: i + 1 for i, r in enumerate(sorted(rows, key=lambda r: (-r["mean_pnl_usdc"], r["trial"])))}
    best = led["trials"][win["winner"]]
    fl = flat["pnl_usdc"]
    n_beat_flat = sum(r["mean_pnl_usdc"] > fl for r in rows)
    n_beat_flat_all = sum(all(r[f"s{s}_pnl_usdc"] > fl for s in SEEDS) for r in rows)
    n_beat_ref = sum(r["mean_pnl_usdc"] > ref["value"] for r in rows)

    # ---------------------------------------------------------------- header
    w("# HPO MLP z niezależnymi parametrami warstw na targetach t68 (rl_mlp_oracle_v4)")
    w("")
    w("Polecenie użytkownika z 2026-11-28. Gałąź `study/mlp-oracle-v4`, worktree `TrilevelOptTrader-mlp4`, start z "
      "`study/mlp-oracle-v3` (`9fc3b70`), bez push i merge. Config `configs/rl_mlp_oracle_v4.json` oddziela ustalenia "
      "użytkownika od szczegółów technicznych zapisanych przed pierwszą próbą. Kod `src/trilevel_v1/rl/mlp_oracle4.py`, "
      "raport `mlp_oracle4_report.py`, launcher `scripts/run_rl_mlp_oracle4.ps1`, testy `tests/test_rl_mlp_oracle4.py`.")
    w("")
    w("**Okres selekcji ekonomicznej: [2026-08-01 00:00, 2026-11-03 00:00) UTC.** Każdą próbę oceniono replayem na tym "
      "okresie, a jej wynik wpływał na kolejne propozycje TPE. Wynik zwycięzcy jest więc wynikiem selekcji na tym okresie, "
      "nie testem poza próbą. Okres był też oglądany we wcześniejszych study. Cechy t68 wybrano w v4 z użyciem etykiet, a "
      "etykiety t68 pochodzą ze ścieżki Oracle'a na całym developmencie (jak w v1–v3).")
    w("")

    # ---------------------------------------------------------------- summary
    b = best
    w("## Wyniki w skrócie")
    w("")
    w(f"- **100 prób** (0–24 losowe, 25–99 TPE), każda na seedach 37, 38, 39 (300 treningów). Cel: średni PnL netto "
      f"trzech replayów od 10 000 USDC.")
    w(f"- **Zwycięzca: próba {b['number']}** ({b['phase']}): średni PnL {usd(b['value'])} USDC, najgorszy seed "
      f"{usd(b['worst'])} USDC (seedy 37 / 38 / 39: {slash([b['seeds'][s]['pnl_usdc'] for s in SEEDS], usd)}). "
      f"Średnie opłaty {usd(b['fees_mean'])} USDC, średnio {b['trades_mean']:.0f} transakcji.")
    w(f"- **Próba 82 z v3** (poza budżetem, ten sam protokół): średni PnL {usd(ref['value'])} USDC, najgorszy "
      f"{usd(ref['worst'])} USDC. Seed 37 odtworzył zapisany wynik v3 bitowo (`ok = {ref['check']['ok']}`).")
    w(f"- **FLAT**: PnL {usd(fl)} USDC, opłaty {usd(flat['fees'])}, {flat['trades']} transakcji. Średnim PnL FLAT "
      f"pokonało **{n_beat_flat}/100** prób, na wszystkich trzech seedach **{n_beat_flat_all}/100**. Średnim PnL próbę 82 "
      f"pokonało {n_beat_ref}/100 prób.")
    top = [t for t in led["trials"] if t["value"] == b["value"]]
    const_long = [t["number"] for t in top if all(
        result(OUT / "runs", t["cfg_id"], s)["replay"]["side_share_prediction"]["LONG"] == 1.0 for s in SEEDS)]
    w(f"- **Remis na szczycie:** {len(top)} prób ma dokładnie ten sam średni PnL {usd(b['value'])} USDC "
      f"(próby {', '.join(str(t['number']) for t in top)}). Zwycięzcą jest najwcześniejsza z nich według reguły "
      f"remisu. W {len(const_long)}/{len(top)} z nich wszystkie trzy modele przewidują LONG na każdym wierszu decyzji: "
      f"jedno otwarcie LONG na open drugiej minuty i trzymanie do końca okresu (wycena mtm_v2, bez wymuszonego "
      f"zamknięcia). To jest stała pozycja LONG, nie strategia zależna od cech; jej PnL wynika z ruchu ceny BTC w okresie "
      f"selekcji ekonomicznej, a TPE zbiegło do tego obszaru od próby 46.")
    w("")

    # ---------------------------------------------------------------- 1. setup
    rc = plan["recipe"]
    w("## 1. Dane, receptura i kontrola")
    w("")
    w(f"- **Wiersze treningu:** {cnt['training_rows']} wierszy developmentu (zakres {cnt['training_rows_range'][0]}–"
      f"{cnt['training_rows_range'][1]}, etykieta t + 1 przed 2026-08-01), jak model końcowy v3. Wokół zmian "
      f"{cnt['near']} / poza {cnt['far']}, wagi wierszy {cnt['row_weight']['near']:.4f} / {cnt['row_weight']['far']:.6f} "
      f"(N / 2n). Odtworzonych minut w treningu {cnt['synthetic_minutes_in_training_rows']}, traktowanych jak pozostałe. "
      f"Komórek NaN {cnt['nonfinite_feature_cells_training']}, uzupełnianych medianą skalera.")
    w(f"- **Skaler** dopasowany wyłącznie na tych wierszach, wspólny dla wszystkich prób i seedów: "
      f"`{cnt['scaler']}` (sha256 `{cnt['scaler_sha256'][:16]}…`, równy plikowi skalera modelu końcowego v3).")
    w(f"- **Receptura v3:** batch 256, rozgrzewka liniowa przez ceil(5% kroków epoki) do lr próby, potem lr stałe, "
      f"przycinanie normy gradientu przy {rc['clip']!r} (pełna precyzja z `plan.json` v3, źródło `selection.json` v2), "
      f"1 epoka, AdamW (0.9, 0.999, 1e-8). CUDA float32, TF32 i AMP wyłączone, algorytmy deterministyczne. Mikrobatche "
      f"nie były potrzebne.")
    w(f"- **Replay:** siatka rynku {cnt['replay_minutes']} minut, {cnt['replay_decision_rows']} wierszy decyzji; argmax "
      f"surowych logitów, wykonanie na open t + 1, własny rachunek od FLAT i 10 000 USDC, księgowanie mtm_v2 (jak "
      f"holdout v3). Predykcję zapisano z sha256 przed wykonaniem i sprawdzono po nim.")
    w("- **Sampler:** dla próby k `TPESampler(n_startup_trials=25, seed=37 + k)`, kierunek maximize, pozostałe "
      "ustawienia domyślne Optuny 5.0.0. Kolejność propozycji: n_layers; dla każdej warstwy szerokość, aktywacja, "
      "dropout wył./wł., p (tylko gdy wł., 0–0,30); historia, lr, weight decay.")
    vram = max(result(OUT / "runs", t["cfg_id"], s)["peak_vram_alloc_gb"] for t in led["trials"] for s in SEEDS)
    tr_s = sum(result(OUT / "runs", t["cfg_id"], s)["wall_s"] for t in led["trials"] for s in SEEDS)
    w(f"- Maks. zajętość VRAM {vram:.2f} GB; łączny czas 300 seedów {tr_s / 3600:.2f} h.")
    w("")
    w("Kontrola przed study (poza budżetem, poza bazą Optuny i ledgerem): seed 37 próby 82 w kodzie v4 trenuje ten sam "
      "model co model końcowy v3.")
    w("")
    w("| sprawdzenie | wynik |")
    w("|---|---|")
    for k, v in ref["check"].items():
        w(f"| {k} | {v} |")
    w("")

    # ---------------------------------------------------------------- 2. trials
    w("## 2. Sto prób (okres selekcji ekonomicznej)")
    w("")
    w("Architektura: warstwy ukryte w kolejności, `szerokość aktywacja do p` (dropout włączony) lub `—` (bez modułu "
      "Dropout). PnL netto w USDC po kosztach na rachunku 10 000 USDC. Opłaty, transakcje i odwrócenia LONG↔SHORT "
      "podano dla seedów 37 / 38 / 39. Pełna tabela: `reports/rl_mlp_oracle_v4/trials.csv`.")
    w("")
    w("| próba | źródło | architektura | H | lr | wd | PnL s37 | PnL s38 | PnL s39 | **średnia** | najgorszy | opłaty | "
      "transakcje | odwrócenia | miejsce |")
    w("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for t in led["trials"]:
        p, sd = t["params"], t["seeds"]
        w(f"| {t['number']} | {'losowa' if t['phase'] == 'random' else 'TPE'} | {arch(p)} | {p['history']} | "
          f"{p['lr']:.3g} | {p['weight_decay']:.3g} | "
          + " | ".join(usd(sd[s]["pnl_usdc"]) for s in SEEDS)
          + f" | **{usd(t['value'])}** | {usd(t['worst'])} | {slash([sd[s]['fees'] for s in SEEDS], usd)} | "
          f"{slash([sd[s]['trades'] for s in SEEDS])} | {slash([sd[s]['reversals'] for s in SEEDS])} | "
          f"{rank[t['number']]} |")
    w("")

    # ---------------------------------------------------------------- 3. winner vs t82 vs FLAT
    w(f"## 3. Zwycięzca (próba {b['number']}), próba 82 z v3 i FLAT na tych samych seedach")
    w("")
    w("Udział czasu to udział minut okresu w pozycji po wykonaniu (pozycja po open minuty). Δ to PnL zwycięzcy minus "
      "PnL próby 82 na tym samym seedzie.")
    w("")
    w("| model | seed | PnL USDC | opłaty | funding | transakcje | otwarcia | odwrócenia | czas FLAT / LONG / SHORT | Δ vs t82 |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    wr = per_seed(OUT / "runs", b["cfg_id"])
    rr = per_seed(OUT / "reference_t82", ref["cfg_id"])
    for name, rs, isw in ((f"próba {b['number']}", wr, True), ("próba 82 (v3)", rr, False)):
        for s in SEEDS:
            rp = rs[s]["replay"]
            ts = rp["time_share_position"]
            dlt = rp["pnl_usdc"] - rr[s]["replay"]["pnl_usdc"]
            w(f"| {name} | {s} | {usd(rp['pnl_usdc'])} | {usd(rp['fees'])} | {usd(rp['funding'])} | {rp['trades']} | "
              f"{rp['openings']} | {rp['reversals']} | {slash([ts[k] for k in SIDES], sh)} | "
              f"{('%+.2f' % dlt) if isw else '—'} |")
        m = [rs[s]["replay"]["pnl_usdc"] for s in SEEDS]
        w(f"| {name} | **średnia** | **{usd(float(np.mean(m)))}** | "
          f"{usd(float(np.mean([rs[s]['replay']['fees'] for s in SEEDS])))} | | "
          f"{np.mean([rs[s]['replay']['trades'] for s in SEEDS]):.0f} | | "
          f"{np.mean([rs[s]['replay']['reversals'] for s in SEEDS]):.0f} | "
          f"{slash([float(np.mean([rs[s]['replay']['time_share_position'][k] for s in SEEDS])) for k in SIDES], sh)} | |")
    ft = flat["time_share_position"]
    w(f"| FLAT | — | {usd(fl)} | {usd(flat['fees'])} | {usd(flat['funding'])} | {flat['trades']} | {flat['openings']} | "
      f"{flat['reversals']} | {slash([ft[k] for k in SIDES], sh)} | |")
    w("")
    nwin = sum(wr[s]["replay"]["pnl_usdc"] > rr[s]["replay"]["pnl_usdc"] for s in SEEDS)
    w(f"Zwycięzca ma wyższy PnL niż próba 82 na {nwin}/3 seedach; średnia różnica "
      f"{float(np.mean([wr[s]['replay']['pnl_usdc'] - rr[s]['replay']['pnl_usdc'] for s in SEEDS])):+.2f} USDC. "
      f"Względem FLAT: {sum(wr[s]['replay']['pnl_usdc'] > fl for s in SEEDS)}/3 seedów zwycięzcy powyżej FLAT.")
    w("")

    # ---------------------------------------------------------------- 4. winner architecture + paths
    p = b["params"]
    w(f"## 4. Dokładna architektura zwycięzcy (próba {b['number']}, cfg `{b['cfg_id']}`)")
    w("")
    w(f"Wejście: {p['history']} kolejnych wektorów 354 cech (wiersze t − {p['history'] - 1} … t, bieżąca świeca ostatnia), "
      f"sklejone chronologicznie, standaryzowane skalerem developmentu: {354 * p['history']} wejść. "
      f"Parametrów {wr['37']['n_params']}. AdamW lr {p['lr']!r}, weight decay {p['weight_decay']!r}.")
    w("")
    w("| warstwa | Linear | aktywacja | dropout | p |")
    w("|---|---|---|---|---|")
    d = 354 * p["history"]
    for i, x in enumerate(p["layers"]):
        w(f"| {i + 1} | {d} → {x['width']} | {x['act']} | {'wł.' if x['dropout'] else 'wył. (brak modułu)'} | "
          f"{x['p']!r} |")
        d = x["width"]
    w(f"| głowica | {d} → 3 | — (logity FLAT, LONG, SHORT) | — | — |")
    w("")
    w("Parametry Optuny (ledger): `" + json.dumps(best["optuna_params"]) + "`")
    w("")
    w("## 5. Ścieżki")
    w("")
    w(f"- Run: `{OUT}`. Plan zamrożony przed kontrolą i pierwszą próbą: `{OUT / 'plan.json'}`.")
    w(f"- **Baza Optuny:** `{OUT / 'optuna.db'}` (study `{M.STUDY}`). Ledger 100 prób: `{OUT / 'ledger.json'}`. "
      f"Zwycięzca: `{OUT / 'winner.json'}`. FLAT: `{OUT / 'flat.json'}`. Próba 82: `{OUT / 'reference_t82.json'}` "
      f"(modele w `{OUT / 'reference_t82'}`).")
    w(f"- **Skaler** (wspólny): `{cnt['scaler']}`.")
    w("- Każdy seed: `runs\\<cfg_id>\\s<seed>\\` z `result.json`, `ckpt.pt` (wagi), `prediction.parquet` (surowe logity "
      "float32, prawdopodobieństwa i strona na wszystkich wierszach decyzji okresu), `trades.parquet`, "
      "`equity_hourly.parquet`, `grad_norms.parquet`.")
    w(f"- **Zwycięzca, trzy seedy:**")
    for s in SEEDS:
        r = wr[s]
        w(f"  - seed {s}: checkpoint `{r['weights']}` (sha256 `{r['weights_sha256'][:16]}…`), predykcje "
          f"`{r['prediction']}` (sha256 `{r['prediction_sha256'][:16]}…`), skaler `{r['scaler']}`")
    w(f"- Tabela: `reports\\rl_mlp_oracle_v4\\trials.csv`.")
    w("")
    REP.write_text("\n".join(L), encoding="utf-8")
    print(f"wrote {REP}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
