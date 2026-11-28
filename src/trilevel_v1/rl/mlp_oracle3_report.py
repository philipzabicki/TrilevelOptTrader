"""Report of rl_mlp_oracle_v3: reports/rl_mlp_oracle_v3.md + CSV tables (reads the run directory only).

    python -m trilevel_v1.rl.mlp_oracle3_report
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from . import mlp_oracle3 as M

REP = Path("reports/rl_mlp_oracle_v3.md")
TAB = Path("reports/rl_mlp_oracle_v3")
OUT = M.OUT
MON = M.MONTHS
MPL = {"2026-05": "maj", "2026-06": "czerwiec", "2026-07": "lipiec"}


def f4(x):
    return "—" if x is None else f"{x:.4f}"


def sg(x):
    return "—" if x is None else f"{x:+.4f}"


def usd(x):
    return "—" if x is None else f"{x:,.2f}".replace(",", " ")


def acts(p):
    return "/".join(p[f"act_{i}"] for i in range(p["n_layers"]))


def block(cid, seed, b):
    return M._j(OUT / "runs" / cid / f"s{seed}" / b / "result.json")


def main() -> int:
    TAB.mkdir(parents=True, exist_ok=True)
    plan, chk, cnt = M._j(OUT / "plan.json"), M._j(OUT / "check.json"), M._j(OUT / "data_counts.json")
    pri, led = M._j(OUT / "priors.json"), M._j(OUT / "ledger.json")
    fin, fman, hold = M._j(OUT / "finalists.json"), M._j(OUT / "final" / "manifest.json"), \
        M._j(OUT / "final" / "holdout.json")
    v2 = M.v2_reference()
    P = {b: pri["blocks"][b]["score"] for b in MON}
    L = []
    w = L.append

    # ---------------------------------------------------------------- trials table (CSV + markdown)
    rows = []
    for t in led["trials"]:
        p = t["params"]
        r = {"trial": t["number"], "origin": t["phase"], "sampler_seed": t["sampler_seed"], "cfg_id": t["cfg_id"],
             "n_layers": p["n_layers"], "width": p["width"], "activations": acts(p), "dropout": p["dropout"],
             "history": p["history"], "lr": p["lr"], "weight_decay": p["weight_decay"],
             "n_params": t["blocks"][MON[0]]["n_params"], "mean_5050": t["value"],
             "mean_advantage_vs_constant": float(np.mean([P[b] - t["blocks"][b]["score"] for b in MON]))}
        for b in MON:
            res = block(t["cfg_id"], 37, b)
            r.update({f"{b}_5050": res["score"], f"{b}_ce_near": res["valid"]["ce_near"],
                      f"{b}_ce_far": res["valid"]["ce_far"], f"{b}_advantage_vs_constant": P[b] - res["score"],
                      f"{b}_pnl_usdc": res["replay"]["pnl_usdc"], f"{b}_fees": res["replay"]["fees"],
                      f"{b}_trades": res["replay"]["trades"], f"{b}_J": res["replay"]["J"],
                      f"{b}_train_s": res["train_s"], f"{b}_clipped_share": res["clipped_share"]})
        rows.append(r)
    df = pl.DataFrame(rows)
    df.write_csv(TAB / "trials.csv")
    rank = {r["trial"]: i + 1 for i, r in enumerate(sorted(rows, key=lambda r: (r["mean_5050"], r["trial"])))}
    best = min(rows, key=lambda r: (r["mean_5050"], r["trial"]))
    n_beat = sum(r["mean_advantage_vs_constant"] > 0 for r in rows)
    n_beat_all = sum(all(r[f"{b}_advantage_vs_constant"] > 0 for b in MON) for r in rows)
    v2mean = float(np.mean([v2[b]["score"] for b in MON]))
    n_beat_v2 = sum(r["mean_5050"] < v2mean for r in rows)

    # ---------------------------------------------------------------- finalists table
    frows = []
    for f in fin["finalists"]:
        for s in ("37", "38", "39"):
            for b in MON:
                res = block(f["cfg_id"], int(s), b)
                frows.append({"trial": f["number"], "seed": int(s), "month": b, "5050": res["score"],
                              "ce_near": res["valid"]["ce_near"], "ce_far": res["valid"]["ce_far"],
                              "advantage_vs_constant": P[b] - res["score"],
                              "advantage_vs_v2_mlp": v2[b]["score"] - res["score"],
                              "pnl_usdc": res["replay"]["pnl_usdc"], "fees": res["replay"]["fees"],
                              "trades": res["replay"]["trades"], "J": res["replay"]["J"],
                              "J_executed": res["replay"]["J_executed"], "weights": res["weights"],
                              "prediction": res["prediction"], "valid_logits": res["valid_logits"]})
    pl.DataFrame(frows).write_csv(TAB / "finalists.csv")
    W = [f for f in fin["finalists"] if f["number"] == fin["winner"]][0]

    # ---------------------------------------------------------------- text
    w("# Nowe HPO MLP na targetach t68 (rl_mlp_oracle_v3)")
    w("")
    w("Polecenie użytkownika z 2026-11-28. Gałąź `study/mlp-oracle-v3`, worktree `TrilevelOptTrader-mlp3`, start z "
      "`study/mlp-oracle-v2` (`4362c88`), bez push i merge. Config `configs/rl_mlp_oracle_v3.json` oddziela "
      "ustalenia użytkownika od szczegółów technicznych zapisanych przed pierwszą próbą. Kod "
      "`src/trilevel_v1/rl/mlp_oracle3.py`, raport `mlp_oracle3_report.py`, launcher `scripts/run_rl_mlp_oracle3.ps1`, "
      "testy `tests/test_rl_mlp_oracle3.py`.")
    w("")
    w("**Zastrzeżenie (jak w v1 i v2).** Cechy t221 i t68 wybrano w v4 na wierszach do 2026-06-02, z użyciem etykiet. "
      "Etykiety t68 pochodzą ze ścieżki Oracle'a na całym developmencie i mogą zależeć od cen do 2026-08-01. Maj–lipiec "
      "nie są więc niezależną walidacją. Holdout był oglądany we wcześniejszych study; jego wynik jest testem "
      "zamrożonego modelu, nie ślepym ani niezależnym testem.")
    w("")
    w("## Wyniki w skrócie")
    w("")
    w(f"- **100 prób** (0–24 losowe, 25–99 TPE), seed treningowy 37. Najlepsza próba to **{best['trial']}** "
      f"({best['origin']}): średni wynik 50/50 {best['mean_5050']:.4f}. Stały rozkład ma średnio "
      f"{np.mean(list(P.values())):.4f}, a osobny MLP t68 z v2 {v2mean:.4f}.")
    w(f"- Średnio stały rozkład pokonało **{n_beat}/100** prób, a we wszystkich trzech miesiącach "
      f"**{n_beat_all}/100**. Średnio osobny MLP t68 z v2 pokonało {n_beat_v2}/100 prób.")
    wp = W["params"]
    w(f"- **Zwycięzca po seedach 37/38/39: próba {W['number']}** ({W['phase']}): {wp['n_layers']} × {wp['width']}, "
      f"{acts(wp)}, historia {wp['history']} min, dropout {wp['dropout']:.4f}, lr {wp['lr']:.3g}, "
      f"weight decay {wp['weight_decay']:.3g}. Średnia z 9 komórek wynosi {W['mean9']:.4f}. Średnia przewaga nad "
      f"stałym rozkładem po 9 komórkach to {np.mean([r['advantage_vs_constant'] for r in frows if r['trial'] == W['number']]):+.4f}, "
      f"a nad MLP v2 {np.mean([r['advantage_vs_v2_mlp'] for r in frows if r['trial'] == W['number']]):+.4f}.")
    if hold:
        w(f"- **Holdout [2026-08-01, 2026-11-03)**, zamrożony model: PnL po kosztach {usd(hold['pnl_usdc'])} USDC "
          f"na rachunku 10 000 USDC. Opłaty {usd(hold['fees'])} USDC, funding {usd(hold['funding'])} USDC, "
          f"{hold['trades']} transakcji. J nie liczono, bo nie ma ścieżki Oracle'a po 2026-08-01.")
    w("")
    w("## 1. Dane, kontrola i receptura")
    w("")
    w(f"- **Kontrola przed study** (poza budżetem, poza bazą Optuny i ledgerem): kod v3 ponownie wytrenował osobny MLP "
      f"t68 z v2 (architektura triala 39, receptura v2, seed 37) na maju, czerwcu i lipcu. Wyniki 50/50, obie "
      f"składowe, wagi, pliki skalerów, wynik stałego rozkładu i replay były identyczne bitowo w 3/3 miesiącach "
      f"(`ok = {chk['ok']}`).")
    w(f"- **Wiersze.** Kwalifikuje się {cnt['eligible_rows']} wierszy developmentu, czyli każdy wiersz z wsparciem "
      f"etykiety i etykietą t + 1 w developmencie. Pochodzenie świecy nie wyklucza żadnego wiersza. Komórek NaN w "
      f"wierszach kwalifikujących się jest {cnt['nonfinite_feature_cells_eligible']}; uzupełnia je mediana ze skalera "
      f"bloku, jak w v2. Target to pełne q t68 (sha256 treści `{plan['target_t68_content_sha256'][:16]}…`, równe v2), "
      f"cechy features2 (sha256 `{plan['features_sha256'][:16]}…`).")
    rc = plan["recipe"]
    w(f"- **Receptura v2:** batch 256, liniowa rozgrzewka przez ceil(5% kroków epoki) do lr próby, potem lr stałe, "
      f"przycinanie normy gradientu przy {rc['clip']:.10g} (z `selection.json` v2), 1 epoka, AdamW (0.9, 0.999, 1e-8). "
      f"CUDA float32, TF32 i AMP wyłączone, algorytmy deterministyczne. Okna składane z tabeli cech per batch. "
      f"Mikrobatche nie były potrzebne; maks. zajętość VRAM w study: "
      f"{max(block(r['cfg_id'], 37, b)['peak_vram_alloc_gb'] for r in rows for b in MON):.2f} GB.")
    w("- **Sampler:** jak w v1, dla próby k `TPESampler(n_startup_trials=25, seed=37 + k)` z pozostałymi "
      "ustawieniami domyślnymi Optuny 5.0.0. Próby 0–24 pochodzą z jego losowego startu, 25–99 z TPE.")
    w("")
    w("| blok | trening | walidacja | trening wokół / poza | walidacja wokół / poza | stały rozkład FLAT / LONG / SHORT |")
    w("|---|---|---|---|---|---|")
    for b in MON:
        c = cnt["blocks"][b]
        w(f"| {b} | {c['train_rows']} | {c['valid_rows']} | {c['train_near']} / {c['train_far']} | "
          f"{c['valid_near']} / {c['valid_far']} | " + " / ".join(f"{x:.4f}" for x in c["prior"]) + " |")
    w("")
    w("Odniesienia per miesiąc. Wynik 50/50 i składowe liczono na tych samych minutach. PnL to replay argmax na "
      "rachunku 10 000 USDC po kosztach.")
    w("")
    w("| miesiąc | odniesienie | 50/50 | CE wokół | CE poza | PnL USDC | opłaty | transakcje | J |")
    w("|---|---|---|---|---|---|---|---|---|")
    for b in MON:
        pr = pri["blocks"][b]
        w(f"| {b} | stały rozkład | {f4(pr['score'])} | {f4(pr['ce_near'])} | {f4(pr['ce_far'])} | "
          f"{usd(pr['replay']['pnl_usdc'])} | {usd(pr['replay']['fees'])} | {pr['replay']['trades']} | "
          f"{f4(pr['replay']['J'])} |")
        v = v2[b]
        w(f"| {b} | osobny MLP t68 v2 | {f4(v['score'])} | {f4(v['ce_near'])} | {f4(v['ce_far'])} | "
          f"{usd(v['replay']['pnl_usdc'])} | {usd(v['replay']['fees'])} | {v['replay']['trades']} | "
          f"{f4(v['replay']['J'])} |")
    w("")
    w("## 2. Sto prób HPO (seed 37)")
    w("")
    w("Wynik to CE 50/50 na surowych predykcjach (mniej = lepiej). Δ to wynik stałego rozkładu minus wynik próby; "
      "wartość dodatnia oznacza, że MLP jest lepszy. Pełna tabela ze składowymi, PnL, opłatami, transakcjami i J "
      "każdego miesiąca: `reports/rl_mlp_oracle_v3/trials.csv`.")
    w("")
    w("| próba | źródło | warstwy × szer. | aktywacje | dropout | hist. | lr | wd | maj | cz. | lip. | średnia | "
      "Δ maj / cz. / lip. | miejsce |")
    w("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        w(f"| {r['trial']} | {'losowa' if r['origin'] == 'random' else 'TPE'} | {r['n_layers']} × {r['width']} | "
          f"{r['activations']} | {r['dropout']:.3f} | {r['history']} | {r['lr']:.3g} | {r['weight_decay']:.3g} | "
          f"{r['2026-05_5050']:.4f} | {r['2026-06_5050']:.4f} | {r['2026-07_5050']:.4f} | **{r['mean_5050']:.4f}** | "
          + " / ".join(sg(r[f"{b}_advantage_vs_constant"]) for b in MON) + f" | {rank[r['trial']]} |")
    w("")
    w("## 3. Finaliści (seedy 37, 38, 39)")
    w("")
    w("Pięć najlepszych prób według wartości z seedu 37 oceniono dodatkowo na seedach 38 i 39 w tych samych blokach. "
      "Wyniki seedu 37 pochodzą z study. Zwycięzcę wybrano według średniej z 3 seedów × 3 miesięcy (przy remisie "
      "wcześniejsza próba). Kalibracji nie liczono; nie wpływa na wybór.")
    w("")
    w("| próba | źródło | konfiguracja | seed 37 | seed 38 | seed 39 | średnia 9 | Δ stały (śr.) | Δ MLP v2 (śr.) |")
    w("|---|---|---|---|---|---|---|---|---|")
    for f in sorted(fin["finalists"], key=lambda f: (f["mean9"], f["number"])):
        p = f["params"]
        fr = [r for r in frows if r["trial"] == f["number"]]
        mark = " **←**" if f["number"] == fin["winner"] else ""
        w(f"| {f['number']}{mark} | {f['phase']} | {p['n_layers']} × {p['width']}, {acts(p)}, H {p['history']}, "
          f"do {p['dropout']:.3f}, lr {p['lr']:.3g}, wd {p['weight_decay']:.3g} | "
          + " | ".join(f"{f['seeds'][s]['value']:.4f}" for s in ("37", "38", "39"))
          + f" | **{f['mean9']:.4f}** | {np.mean([r['advantage_vs_constant'] for r in fr]):+.4f} | "
            f"{np.mean([r['advantage_vs_v2_mlp'] for r in fr]):+.4f} |")
    w("")
    w("Komórki finalistów. Δ stały to wynik stałego rozkładu minus wynik modelu, Δ v2 to wynik osobnego MLP t68 z v2 "
      "minus wynik modelu; dodatnia wartość oznacza lepszy model. J liczono względem wycinka ścieżki t68 z całego "
      "developmentu dla surowej serii argmax; PnL dotyczy replayu tego modelu na jego miesiącu.")
    w("")
    w("| próba | seed | miesiąc | 50/50 | CE wokół | CE poza | Δ stały | Δ MLP v2 | PnL USDC | opłaty | transakcje | J |")
    w("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in frows:
        w(f"| {r['trial']} | {r['seed']} | {r['month']} | {r['5050']:.4f} | {r['ce_near']:.4f} | {r['ce_far']:.4f} | "
          f"{sg(r['advantage_vs_constant'])} | {sg(r['advantage_vs_v2_mlp'])} | {usd(r['pnl_usdc'])} | "
          f"{usd(r['fees'])} | {r['trades']} | {f4(r['J'])} |")
    w("")
    w("## 4. Model końcowy i holdout")
    w("")
    if fman:
        w(f"Zwycięską konfigurację (próba {W['number']}) wytrenowano od zera na wszystkich {fman['training_rows']} "
          f"kwalifikujących się wierszach developmentu (etykiety do wiersza {fman['last_label_row']}, ostatnia minuta "
          f"przed 2026-08-01). Użyto seedu 37 i 1 epoki: {fman['steps']} kroków, w tym {fman['warmup_steps']} kroków "
          f"rozgrzewki. Przycięto {100 * fman['clipped_share']:.2f}% kroków, a średnia ważona strata treningowa wyniosła "
          f"{fman['train_loss_mean']:.4f}. Skaler dopasowano do tych samych wierszy. Zamrożono wagi, skaler, kolejność "
          f"354 cech i konfigurację (sha256 wag `{fman['weights_sha256'][:16]}…`).")
        w("")
    if hold:
        w("Replay na holdoucie: argmax predykcji, wykonanie na open t + 1, własny rachunek od FLAT i 10 000 USDC, "
          "księgowanie mtm_v2. Predykcję zapisano z sha256 przed wykonaniem i sprawdzono po nim.")
        w("")
        w("| okres | PnL USDC | PnL % | opłaty | funding | transakcje | otwarcia | odwrócenia | udział FLAT / LONG / SHORT | J |")
        w("|---|---|---|---|---|---|---|---|---|---|")
        ss = hold["side_share"]
        w(f"| 2026-08-01 – 2026-11-03 | {usd(hold['pnl_usdc'])} | {hold['pnl_pct']:.2f} | {usd(hold['fees'])} | "
          f"{usd(hold['funding'])} | {hold['trades']} | {hold['openings']} | {hold['reversals']} | "
          f"{ss['FLAT']:.3f} / {ss['LONG']:.3f} / {ss['SHORT']:.3f} | — (brak ścieżki) |")
        w("")
    w("Development: PnL po kosztach to replaye modeli bloków na ich miesiącach (trening tylko sprzed miesiąca). Model "
      "końcowy widział cały development, więc jego replay na developmencie nie byłby oceną poza próbą. Nie jest "
      "raportowany.")
    w("")
    w("| zwycięzca, seed | miesiąc | PnL USDC | opłaty | transakcje | J |")
    w("|---|---|---|---|---|---|")
    for r in frows:
        if r["trial"] == W["number"]:
            w(f"| {r['seed']} | {r['month']} | {usd(r['pnl_usdc'])} | {usd(r['fees'])} | {r['trades']} | {f4(r['J'])} |")
    w("")
    w("## 5. Ścieżki")
    w("")
    w(f"- Run: `{OUT}`. Plan zamrożony przed kontrolą i pierwszą próbą: `{OUT / 'plan.json'}`. Kontrola v2: "
      f"`{OUT / 'check.json'}` (modele kontrolne w `{OUT / 'check'}`).")
    w(f"- Baza Optuny: `{OUT / 'optuna.db'}` (study `{M.STUDY}`). Ledger 100 prób: `{OUT / 'ledger.json'}`. "
      f"Stały rozkład: `{OUT / 'priors.json'}`. Skalery bloków: `{OUT / 'scalers'}`.")
    w(f"- Każdy model bloku: `{OUT / 'runs'}\\<cfg_id>\\s<seed>\\<miesiąc>\\`. Katalog zawiera `result.json`, "
      "`ckpt.pt` (wagi), `valid_logits.parquet` (surowe logity i prawdopodobieństwa na wierszach walidacji), "
      "`prediction.parquet` (wiersze replayu), `grad_norms.parquet`.")
    w(f"- Finaliści: `{OUT / 'finalists.json'}`. Modele czerwcowe finalistów mają dodatkowo "
      "`july_logits_from_june.parquet`, czyli logity na lipcowych wierszach walidacji ze skalerem bloku czerwcowego. "
      "Wraz z `valid_logits.parquet` z czerwca pozwalają powtórzyć test mieszanki ze stałym rozkładem bez treningu.")
    for f in fin["finalists"]:
        w(f"  - próba {f['number']}: `{OUT / 'runs' / f['cfg_id']}`")
    if fman:
        w(f"- Model zamrożony: `{OUT / 'final'}` (`weights.pt`, `scaler.json`, `config.json`, `manifest.json`). "
          f"Holdout: `holdout.json`, `holdout_prediction.parquet`, `holdout_trades.parquet`, `holdout_equity_hourly.parquet`.")
    w(f"- Tabele: `{TAB / 'trials.csv'}`, `{TAB / 'finalists.csv'}`.")
    REP.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(REP)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
