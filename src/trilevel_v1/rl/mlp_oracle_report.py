"""Report of the MLP Oracle-imitation study (reports/rl_mlp_oracle_v1.md + tables in reports/rl_mlp_oracle_v1/).

    python -m trilevel_v1.rl.mlp_oracle_report
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from . import mlp_oracle as MO

REP = Path("reports/rl_mlp_oracle_v1")
MONTHS = ("2026-05", "2026-06", "2026-07")
T = MO.TEACHERS


def block(cid: str, seed: int, mn: str) -> dict:
    return MO._j(MO.OUT / "runs" / cid / f"s{seed}" / mn / "result.json")


def f(x, d=4):
    if x is None:
        return "—"
    if isinstance(x, str):
        return x
    return f"{x:.{d}f}"


def usd(x):
    return "—" if x is None else f"{x:+,.2f}".replace(",", " ")


def acts(p):
    return "/".join(p[f"act_{i}"] for i in range(p["n_layers"]))


def prior_reference(data) -> dict:
    """Constant prediction = mean q of the block's training rows (reference row, not a trial)."""
    out = {}
    for mn, m in data.months.items():
        rec = {}
        for nm in T:
            q = data.q[nm]
            pr = q[m["train"]].astype(np.float64).mean(0)
            va = m["valid"]
            ce = -(q[va].astype(np.float64) * np.log(np.maximum(pr, 1e-300))).sum(1)
            rec[nm] = MO.head_metrics(ce, data.near[nm][va])
            rec[nm]["prior"] = pr.tolist()
        rec["score"] = float(np.mean([rec[nm]["score"] for nm in T]))
        out[mn] = rec
    out["value"] = float(np.mean([out[mn]["score"] for mn in MONTHS]))
    out["near"] = float(np.mean([out[mn][nm]["ce_near"] for mn in MONTHS for nm in T]))
    out["far"] = float(np.mean([out[mn][nm]["ce_far"] for mn in MONTHS for nm in T]))
    return out


def summarise(cid: str, seed: int) -> dict:
    bl = {mn: block(cid, seed, mn) for mn in MONTHS}
    r = {"near": float(np.mean([bl[mn]["valid"][nm]["ce_near"] for mn in MONTHS for nm in T])),
         "far": float(np.mean([bl[mn]["valid"][nm]["ce_far"] for mn in MONTHS for nm in T])),
         "ce_all": float(np.mean([bl[mn]["valid"][nm]["ce_all"] for mn in MONTHS for nm in T])),
         "J": float(np.mean([bl[mn]["replay"][nm]["J"] for mn in MONTHS for nm in T])),
         "epochs": [bl[mn]["best_epoch"] for mn in MONTHS],
         "train_s": float(sum(bl[mn]["train_s"] for mn in MONTHS)),
         "vram": float(max(bl[mn]["peak_vram_reserved_gb"] for mn in MONTHS))}
    for nm in T:
        r[f"pnl_{nm}"] = float(sum(bl[mn]["replay"][nm]["pnl_usdc"] for mn in MONTHS))
    r["blocks"] = bl
    return r


def main() -> int:
    REP.mkdir(parents=True, exist_ok=True)
    led = MO._j(MO.OUT / "ledger.json")
    fin = MO._j(MO.OUT / "finalists.json")
    fman = MO._j(MO.OUT / "final" / "manifest.json")
    ho = MO._j(MO.OUT / "final" / "holdout.json")
    counts = MO._j(MO.OUT / "data_counts.json")
    tman = {nm: MO._j(MO.target_dir(nm) / "manifest.json") for nm in T}
    data = MO.Data()
    prior = prior_reference(data)
    trials = led["trials"]
    S = {t["number"]: summarise(t["cfg_id"], MO.SEED0) for t in trials}
    rank = {t["number"]: i + 1 for i, t in enumerate(sorted(trials, key=lambda t: (t["value"], t["number"])))}
    # ---------- tables
    rows = []
    for t in trials:
        p, s = t["params"], S[t["number"]]
        rows.append({"trial": t["number"], "phase": t["phase"], "rank": rank[t["number"]], "value": t["value"],
                     "n_layers": p["n_layers"], "width": p["width"], "activations": acts(p), "dropout": p["dropout"],
                     "history": p["history"], "lr": p["lr"], "weight_decay": p["weight_decay"],
                     **{f"score_{mn}": t["blocks"][mn]["score"] for mn in MONTHS},
                     "ce_near": s["near"], "ce_far": s["far"], "ce_all": s["ce_all"], "J": s["J"],
                     "pnl_t221_3m": s["pnl_t221"], "pnl_t68_3m": s["pnl_t68"],
                     "best_epochs": "/".join(map(str, s["epochs"])), "train_s": s["train_s"],
                     "vram_reserved_gb": s["vram"], "cfg_id": t["cfg_id"]})
    pl.DataFrame(rows).write_csv(REP / "trials.csv")
    det = []
    for t in trials:
        for mn in MONTHS:
            b = S[t["number"]]["blocks"][mn]
            for nm in T:
                v, rp = b["valid"][nm], b["replay"][nm]
                det.append({"trial": t["number"], "seed": MO.SEED0, "month": mn, "teacher": nm,
                            "score": v["score"], "ce_near": v["ce_near"], "ce_far": v["ce_far"], "ce_all": v["ce_all"],
                            "n_near": v["n_near"], "n_far": v["n_far"], "J": rp["J"], "pnl_usdc": rp["pnl_usdc"],
                            "fees": rp["fees"], "trades": rp["trades"], "best_epoch": b["best_epoch"]})
    fdet = []
    if fin:
        for r in fin["finalists"]:
            for sd in (37, 38, 39):
                for mn in MONTHS:
                    b = block(r["cfg_id"], sd, mn)
                    for nm in T:
                        v, rp = b["valid"][nm], b["replay"][nm]
                        fdet.append({"trial": r["number"], "seed": sd, "month": mn, "teacher": nm,
                                     "score": v["score"], "ce_near": v["ce_near"], "ce_far": v["ce_far"],
                                     "ce_all": v["ce_all"], "J": rp["J"], "pnl_usdc": rp["pnl_usdc"],
                                     "fees": rp["fees"], "trades": rp["trades"], "best_epoch": b["best_epoch"]})
    pl.DataFrame(det).write_csv(REP / "trial_blocks_seed37.csv")
    if fdet:
        pl.DataFrame(fdet).write_csv(REP / "finalist_blocks.csv")
    json.dump({"prior_reference": prior, "counts": counts}, open(REP / "reference.json", "w"), indent=1)
    # ---------- markdown
    L = []
    w = L.append
    w("# Study MLP na pełnych targetach Oracle'a (rl_mlp_oracle_v1)\n")
    w("Polecenie użytkownika z 2026-11-27. Gałąź `study/mlp-oracle-v1`, worktree `TrilevelOptTrader-mlp`. "
      "Config `configs/rl_mlp_oracle_v1.json`, w którym decyzje użytkownika są oddzielone od wyborów technicznych "
      "zapisanych przed pierwszym trialem. Kod: `src/trilevel_v1/rl/mlp_oracle.py`, raport: `mlp_oracle_report.py`, "
      "launcher: `scripts/run_rl_mlp_oracle.ps1`, testy: `tests/test_rl_mlp_oracle.py`. Dane: "
      f"`{MO.OUT}`.\n")
    w("**Zastrzeżenie.** Porównanie dotyczy zamrożonych cech (generatory t221 i t68 wybrane w v4 na wierszach do "
      "2026-06-02) i etykiet Oracle'a z pełnego developmentu. Etykiety mogą zależeć od późniejszych danych z "
      "developmentu: ścieżka zna ceny do 2026-08-01, a selekcja cech korzystała z tych etykiet. Miesiące "
      "maj–lipiec nie są więc niezależną walidacją. Epokę wybierano na tym samym miesiącu, na którym liczono "
      "wynik (budżet Studenta). Holdout był oglądany w wcześniejszych pracach i nie jest ślepym testem.\n")
    # answers (computed)
    rnd = [r for r in rows if r["phase"] == "random"]
    tpe = [r for r in rows if r["phase"] == "tpe"]
    med = lambda xs: float(np.median(xs))
    if fin:
        win = [r for r in fin["finalists"] if r["number"] == fin["winner"]][0]
        wr = [r for r in rows if r["trial"] == win["number"]][0]
        fb = pl.DataFrame(fdet)
        per_seed = fb.group_by("trial", "seed").agg(pl.col("ce_near").mean(), pl.col("ce_far").mean(),
                                                    pl.col("score").mean()).sort("trial", "seed")
        wn = per_seed.filter(pl.col("trial") == win["number"])
        seed_rank = {sd: [int(x) for x in per_seed.filter(pl.col("seed") == sd).sort("score")["trial"]]
                     for sd in (37, 38, 39)}
        n_epoch1 = sum(1 for r in fin["finalists"] for e in r["best_epochs_9"] if e == 1)
        w("## Odpowiedzi\n")
        w(f"1. **Czy któraś konfiguracja przewidywała q lepiej niż rozkład stały? Nie.** Najlepszy wynik TPE to "
          f"{wr['value']:.4f} (trial {win['number']}), a wiersz a priori ma {prior['value']:.4f}. Wszystkie 48 triali "
          f"wypadają gorzej od odniesienia a priori, w tym wokół zmian: najlepsze CE wokół zmian wynosi "
          f"{min(r['ce_near'] for r in rows):.3f} wobec {prior['near']:.3f} a priori. Najlepsze CE poza oknami to "
          f"{min(r['ce_far'] for r in rows):.3f} wobec {prior['far']:.3f}. Modele są zbyt pewne siebie już po "
          f"pierwszej epoce. Najlepsza epoka wynosiła 1 w {n_epoch1} z {9 * len(fin['finalists'])} bloków "
          "finalistów. Dalsze epoki zwiększały CE walidacji, choć CE treningu spadało.")
        w(f"2. **Czy TPE poprawiało wynik, także wokół zmian? Tak, względem losowych konfiguracji.**")
        w(f"   - Wynik: najlepszy z 12 losowych {min(r['value'] for r in rnd):.4f}, najlepszy z 36 TPE "
          f"{min(r['value'] for r in tpe):.4f}; mediany {med([r['value'] for r in rnd]):.3f} → "
          f"{med([r['value'] for r in tpe]):.3f}.")
        w(f"   - CE wokół zmian: najlepsze {min(r['ce_near'] for r in rnd):.3f} → "
          f"{min(r['ce_near'] for r in tpe):.3f}, mediany {med([r['ce_near'] for r in rnd]):.3f} → "
          f"{med([r['ce_near'] for r in tpe]):.3f}.")
        w(f"   - Zwycięzca: CE wokół {wr['ce_near']:.3f}, CE poza {wr['ce_far']:.3f}. TPE skierowało przeszukiwanie "
          "ku małym sieciom (szerokość 20–150, historia ok. 30–75 min). Poprawa wokół zmian jest mniejsza niż poza "
          "nimi, a oba poziomy zostają gorsze od rozkładu stałego.")
        w(f"3. **Czy poprawa utrzymała się na dodatkowych seedach? Częściowo.** Zwycięzca miał wynik "
          f"{win['values']['37']:.4f} / {win['values']['38']:.4f} / {win['values']['39']:.4f} (seedy 37 / 38 / 39). "
          f"Jego CE wokół zmian wynosiło {' / '.join(f'{x:.3f}' for x in wn['ce_near'])}. Kolejność finalistów "
          f"zmienia się między seedami: s37 {seed_rank[37]}, s38 {seed_rank[38]}, s39 {seed_rank[39]}. Trial "
          f"{win['number']} wygrał średnią z trzech seedów, ale nie był pierwszy na każdym seedzie. Różnice między "
          "finalistami (≈ 0,1–0,2) są tego samego rzędu co rozrzut między seedami tej samej konfiguracji.")
        if ho:
            hh = ho["heads"]
            w(f"4. **PnL po kosztach.** Na developmencie każda głowica każdego triala traci w każdym miesiącu. "
              f"Zwycięzca na seedzie 37 stracił {usd(wr['pnl_t221_3m'])} / {usd(wr['pnl_t68_3m'])} USDC na trzech "
              "rachunkach po 10 000, przy ponad 1 000 transakcji miesięcznie. Model końcowy przeszedł "
              f"{fin['final_epochs']} epokę. Na holdoucie głowica t221 dała {usd(hh['t221']['pnl_usdc'])} USDC "
              f"(opłaty {hh['t221']['fees']:.0f}, {hh['t221']['trades']} transakcji), a t68 "
              f"{usd(hh['t68']['pnl_usdc'])} USDC (opłaty {hh['t68']['fees']:.0f}, {hh['t68']['trades']} "
              "transakcji). FLAT daje 0. Argmax niepewnego rozkładu przełącza pozycję co kilkadziesiąt minut, a "
              "opłaty zjadają kapitał.\n")
    # targets
    w("## 1. Kompletne targety\n")
    w("| | t221 | t68 |\n|---|---|---|")
    w(f"| teacher_id | `{tman['t221']['teacher_id']}` | `{tman['t68']['teacher_id']}` |")
    for k in ("f", "h_min", "tau", "W"):
        w(f"| {k} | {tman['t221']['params'][k]!r} | {tman['t68']['params'][k]!r} |")
    w(f"| K = ⌊f·D⌋ | {tman['t221']['K']} | {tman['t68']['K']} |")
    w(f"| transakcje / zmiany strony | {tman['t221']['n_trades']} / {tman['t221']['n_side_changes']} | "
      f"{tman['t68']['n_trades']} / {tman['t68']['n_side_changes']} |")
    w(f"| minuty miękkie (max q < 1 − 1e-6) | {tman['t221']['soft_rows']} | {tman['t68']['soft_rows']} |")
    w(f"| maks. błąd masy q | {tman['t221']['checks']['q_mass_max_abs_err']:.2e} | "
      f"{tman['t68']['checks']['q_mass_max_abs_err']:.2e} |\n")
    w("- **Zakres.** Okres Oracle'a to cały development: wiersze [0, 715 032), czyli 2025-03-22 10:48 → 2026-08-01. "
      "Mamy 715 031 wierszy decyzji, a etykietowanie obejmuje wiersze 43 200 → 715 030. Wiersz t zawiera cechy "
      "domkniętej świecy t. `source_class`, `q_*` i `label_minute_ns` opisują pozycję po otwarciu t + 1.")
    w("- **Weryfikacja.** Zapis v4 (`fold0/labels`, xo-labels-1.0, COMPLETE) okazał się kompletny dla obu "
      "nauczycieli, więc **nowe rozwiązanie Oracle'a nie było potrzebne**. Solver z worktree rozwiązał od zera pełny "
      "development z parametrami triala, we własnym cache. Odtworzył zapisaną ścieżkę transakcja w transakcję, z "
      "identycznym celem. Pozostałe kontrole:")
    w("  - τ bitowo równe ledgerowi, ±W zgodne, K i h_min zgodne;")
    w("  - `source_class` = strona ścieżki w t + 1, a czasy decyzji i etykiet zgadzają się z siatką;")
    w("  - wsparcie obejmuje wszystkie minuty etykietowania;")
    w("  - q skończone i nieujemne, masa w tolerancji repo 1e-6.")
    w("- **Pliki.** Pełne kontrole i sumy są w `manifest.json`:")
    for nm in T:
        w(f"  - {nm}: `{tman[nm]['files']['targets']}` (sha256 `{tman[nm]['files']['targets_sha256'][:16]}…`), "
          f"ścieżka solvera `{tman[nm]['files']['path_trades']}`, manifest `{MO.target_dir(nm) / 'manifest.json'}`.")
    w("")
    # data
    w("## 2. Dane, bloki i grupy minut\n")
    w(f"- **Cechy.** 354 kolumny rl-features-2.0 (BASE25 base-2.2-mc, potem t221, potem t68), sha256 "
      f"`{data.feature_meta['sha256'][:16]}…`. Plik `{data.feature_meta['path']}` pozostał bez zmian.")
    w("- **Wiersze kwalifikujące się.** Ta sama reguła dla każdej długości historii: t ≥ 43 200, a okno 120 minut "
      "nie zawiera minuty naprawionej. To reguła luk z rl_arch_study_v1 przy najdłuższej dopuszczalnej historii. "
      f"Kwalifikuje się {counts['eligible_rows']:,} wierszy, a z powodu minut naprawionych odpadło "
      f"{counts['eligible_rule_dropped_synthetic']:,}. Replay decyduje w każdej minucie miesiąca.".replace(",", " "))
    w("- **Okna zmian.** Minuta należy do grupy „wokół zmian”, gdy jej minuta etykiety leży w odległości ±5 od "
      "otwarcia, zamknięcia albo odwrócenia twardej ścieżki danego nauczyciela.\n")
    w("| miesiąc | trening (wiersze) | walidacja | t221 wokół / poza | t68 wokół / poza | zmiany t221 (o/z/odw) | "
      "zmiany t68 |")
    w("|---|---|---|---|---|---|---|")
    for mn in MONTHS:
        c = counts["months"][mn]
        a, b = c["teachers"]["t221"], c["teachers"]["t68"]
        k1, k2 = a["changes_in_month"], b["changes_in_month"]
        w(f"| {mn} | {c['train_rows']} | {c['valid_rows']} | {a['near_rows']} / {a['far_rows']} | "
          f"{b['near_rows']} / {b['far_rows']} | {k1['open']}/{k1['close']}/{k1['reversal']} | "
          f"{k2['open']}/{k2['close']}/{k2['reversal']} |")
    w("\nW żadnym miesiącu nie zabrakło żadnej z grup.\n")
    w(f"**Odniesienie a priori.** Stały rozkład równy średniemu q z treningu bloku daje wynik {prior['value']:.4f}. "
      f"CE wokół zmian wynosi {prior['near']:.4f}, a poza nimi {prior['far']:.4f}. To wiersz referencyjny, nie trial.\n")
    # trials
    w("## 3. 48 triali (seed 37)\n")
    w("Wynik to średnia 50/50 CE po obu głowicach i trzech miesiącach, przy epoce wybranej w każdym miesiącu. CE "
      "„wokół” i „poza” są średnimi tych samych sześciu komórek. PnL to suma trzech miesięcznych rachunków po "
      "10 000 USDC, po kosztach.\n")
    w("| # | faza | ranga | wynik | maj | cze | lip | CE wokół | CE poza | CE wszystkie | J | warstwy × szer. | "
      "aktywacje | dropout | H | lr | wd | epoki | PnL t221 | PnL t68 | trening s |")
    w("|" + "---|" * 21)
    for r in rows:
        w(f"| {r['trial']} | {r['phase']} | {r['rank']} | {r['value']:.4f} | {r['score_2026-05']:.4f} | "
          f"{r['score_2026-06']:.4f} | {r['score_2026-07']:.4f} | {r['ce_near']:.4f} | {r['ce_far']:.4f} | "
          f"{r['ce_all']:.4f} | {r['J']:.4f} | {r['n_layers']}×{r['width']} | {r['activations']} | "
          f"{r['dropout']:.3f} | {r['history']} | {r['lr']:.2e} | {r['weight_decay']:.1e} | {r['best_epochs']} | "
          f"{usd(r['pnl_t221_3m'])} | {usd(r['pnl_t68_3m'])} | {r['train_s']:.0f} |")
    w("\nWyniki per miesiąc i nauczyciel (składowe, liczności, J, PnL, opłaty, liczba transakcji): "
      f"`{REP / 'trial_blocks_seed37.csv'}`; cała tabela: `{REP / 'trials.csv'}`.\n")
    # finalists
    if fin:
        w("## 4. Finaliści: seedy 37 / 38 / 39\n")
        w("| trial | wynik s37 | s38 | s39 | średnia 3 | najlepsze epoki (9) |\n|---|---|---|---|---|---|")
        for r in sorted(fin["finalists"], key=lambda r: (r["mean3"], r["number"])):
            v = r["values"]
            w(f"| {r['number']} | {v['37']:.4f} | {v['38']:.4f} | {v['39']:.4f} | **{r['mean3']:.4f}** | "
              f"{' '.join(map(str, r['best_epochs_9']))} |")
        w("\nKomórki per seed, miesiąc i nauczyciel:\n")
        w("| trial | seed | miesiąc | nauczyciel | wynik | CE wokół | CE poza | CE wszystkie | J | PnL | opłaty | "
          "transakcje | epoka |")
        w("|" + "---|" * 13)
        for d in fdet:
            w(f"| {d['trial']} | {d['seed']} | {d['month']} | {d['teacher']} | {d['score']:.4f} | "
              f"{d['ce_near']:.4f} | {d['ce_far']:.4f} | {d['ce_all']:.4f} | {d['J']:.4f} | {usd(d['pnl_usdc'])} | "
              f"{d['fees']:.2f} | {d['trades']} | {d['best_epoch']} |")
        w("")
        win = [r for r in fin["finalists"] if r["number"] == fin["winner"]][0]
        p = win["params"]
        w("## 5. Zwycięzca i model końcowy\n")
        w(f"- **Zwycięzca:** trial {win['number']} (`{win['cfg_id']}`) ze średnią z trzech seedów {win['mean3']:.4f}.")
        w(f"- **Konfiguracja:** {p['n_layers']} warstw × {p['width']}, aktywacje {acts(p)}, dropout "
          f"{p['dropout']!r}, historia {p['history']} min, lr {p['lr']!r}, weight decay {p['weight_decay']!r}.")
        w(f"- **Liczba epok końcowego treningu:** {fin['final_epochs']}, mediana z "
          f"{sorted(win['best_epochs_9'])}. Horyzont schedulera wynosi stale 15 epok.")
        if fman:
            w(f"- **Trening końcowy:** {fman['training_rows']:,} wierszy całego developmentu (ostatnia etykieta w "
              f"wierszu {fman['last_label_row']}), seed 37. Zamrożone wagi: `{fman['weights']}` (sha256 "
              f"`{fman['weights_sha256'][:16]}…`). Skaler: `{fman['scaler']}`, konfiguracja: "
              f"`{fman['config']}`.".replace(",", " "))
        w("")
    if ho:
        w("## 6. Holdout [2026-08-01, 2026-11-03), replay po kosztach\n")
        w("Zamrożony model działał od FLAT i 10 000 USDC, osobno dla każdej głowicy. Wykonanie na open t + 1, księgowanie "
          "mtm_v2. Za holdoutem nie istnieje ścieżka Oracle'a, więc J nie jest liczone. FLAT = 0 USD.\n")
        w("| głowica | PnL USDC | % | opłaty | funding | transakcje | otwarcia | odwrócenia | obrót USDC | maks. DD | "
          "udział FLAT / LONG / SHORT |")
        w("|" + "---|" * 11)
        for nm in T:
            h = ho["heads"][nm]
            ss = h["side_share"]
            w(f"| {nm} | {usd(h['pnl_usdc'])} | {h['pnl_pct']:+.2f} | {h['fees']:.2f} | {h['funding']:+.2f} | "
              f"{h['trades']} | {h['openings']} | {h['reversals']} | {h['turnover_usdc']:,.0f} | "
              f"{h['max_drawdown_close']:.4f} | {ss['FLAT']:.3f} / {ss['LONG']:.3f} / {ss['SHORT']:.3f} |"
              .replace(",", " "))
        w(f"\nPredykcje: `{ho['prediction']}` (sha256 `{ho['prediction_sha256'][:16]}…`), transakcje i equity w "
          f"`{MO.OUT / 'final'}`.\n")
    w(f"Baza Optuny: `{MO.OUT / 'optuna.db'}` (study `rl_mlp_oracle_v1`). Ledger: `{MO.OUT / 'ledger.json'}`.\n")
    (Path("reports") / "rl_mlp_oracle_v1.md").write_text("\n".join(L), encoding="utf-8")
    json.dump({"rows": rows, "finalists": fin, "holdout": ho, "prior": prior}, open(REP / "summary.json", "w"),
              indent=1, default=str)
    print("reports/rl_mlp_oracle_v1.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
