"""Report of the reduced-budget window campaign (v2): reports/rl_window_hpo_v1.md (+ tables / charts in
reports/rl_window_hpo_v1/). Sections 1-5 (data, features, replay, dense mark, throughput) come from hpo_report."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import polars as pl

from . import hpo_report as HR
from . import hpo_run as R
from . import hpo_v2 as V

FAMS = ["mlp", "gru", "tcn", "transformer"]
WS = [1, 8, 16, 32, 64, 128]
MPD = 61440 / 1e6


def _f(x, n=5):
    return "–" if x is None else f"{x:+.{n}f}"


def coverage(name: str, block: str, seed: int, upto: int) -> dict:
    d = V.rd(name, block, seed)
    fs = sorted(d.glob("metrics_*.parquet"))
    if not fs:
        return {}
    m = pl.concat([pl.read_parquet(f, columns=["iteration", "fragment"]) for f in fs]).unique("iteration")
    m = m.filter(pl.col("iteration") <= upto)
    frs = sorted(set(m["fragment"].to_list()))
    plan = R._j(V1_PLAN())
    days = sum((HD_utc(plan["train_fragments"][f]["end"]) - HD_utc(plan["train_fragments"][f]["start"])).days
               for f in frs)
    allf = plan["block_fragments"][block]
    tot = sum((HD_utc(plan["train_fragments"][f]["end"]) - HD_utc(plan["train_fragments"][f]["start"])).days
              for f in allf)
    first = min(plan["train_fragments"][f]["start"] for f in frs)[:10]
    last = max(plan["train_fragments"][f]["end"] for f in frs)[:10]
    return {"fragments": len(frs), "of": len(allf), "days": days, "of_days": tot, "first": first, "last": last}


def V1_PLAN():
    return V.V1 / "plan.json"


def HD_utc(s):
    from . import hpo_data as HD
    return HD.utc(s)


def main() -> None:
    V.activate()
    c = V.cfg()
    REP = HR.REPORT
    REP.mkdir(parents=True, exist_ok=True)
    plan1 = R._j(V.V1 / "plan.json")
    plan2 = R._j(V.V2 / "plan.json")
    bud = c["research_parameters"]["budget_iterations"]
    L = []
    a = L.append
    a("# RL BTC-PERP: okno historii × architektura × PPO na ciągłym replayu Hyperliquid\n")
    a("Polecenia użytkownika z 2026-11-24 (badanie okna i architektury; potem zmiana budżetu trwającej kampanii). "
      "Gałąź `rl/hyperliquid-env`, worktree `TrilevelOptTrader-rl`. Duże pliki (fragmenty, tabela cech, "
      "checkpointy, krzywe) w `data/rl/` worktree na D:. Kod: `src/trilevel_v1/rl/{features2,densemark,hpo_*}.py`, "
      "configi `configs/rl_window_hpo_v1.json` (środowisko, cechy, modele, PPO, metryka) i "
      "`configs/rl_window_hpo_v2.json` (zmniejszony budżet).\n")
    verdict_at = len(L)
    a("")
    HR.narrative(a, plan1)
    # ---- v1 stop
    a("## 6. Zmiana budżetu: zatrzymanie kampanii v1\n")
    a("Kampania v1 (32 × 12 M + dogrywka 8 × 24 M) zatrzymana na polecenie użytkownika: sterownik zabity przed "
      "kolejnym etapem (dogrywka nigdy nie wystartowała), przebieg s02/kwiecień zatrzymany zaraz po zapisie "
      "checkpointu 12 M, przebieg s03/luty (MLP W128) bez checkpointu przerwany (dwa procesy przepełniły kartę i "
      "do pierwszego zapisu zostało kilka godzin; v2 i tak nie mógł go użyć). Wyniki, logi i checkpointy v1 "
      "zachowane w `data/rl/runs/window_hpo_v1/screening/`. Żaden checkpoint v1 nie odpowiada budżetowi 3 M ani "
      "harmonogramowi danych v2, więc v2 zaczyna od zera.\n")
    a("Wyniki v1 przy 12 M decyzji (porównywalne tylko między sobą):\n")
    a("| konfiguracja | luty | kwiecień |")
    a("|---|---:|---:|")
    for d in sorted((V.V1 / "screening").glob("s*")):
        sc = {}
        for b in ("feb", "apr"):
            p = d / f"{b}_s37" / "run.json"
            e = R._j(p)["evals"].get("196") if p.exists() else None
            sc[b] = None if e is None else (e["score"], e["pnl_usd"])
        if any(sc.values()):
            a(f"| {d.name} | " + " | ".join("–" if sc[b] is None else f"{sc[b][0]:+.5f} ({sc[b][1]:+.2f} USDC)"
                                            for b in ("feb", "apr")) + " |")
    a("")
    # ---- screening
    tab = V.screen_table()
    R._jw({"rows": tab}, REP / "v2_screening.json")
    a(f"## 7. Przesiew v2 (16 konfiguracji, seed 37, {bud['screening'] * MPD:.2f} M decyzji na blok, luty + kwiecień)\n")
    a("Konfiguracje z zamrożonego planu v1 (4 na rodzinę, krótkie i długie okna, ustawienia PPO rozłożone po "
      "zakresach losowaniem z seedem 37, MLP W=1 = obecne MLP). Bez prób TPE. Harmonogram: jedna iteracja na "
      "fragment, przejście przez wszystkie fragmenty bloku w kolejności o niskiej rozbieżności, więc do pierwszego "
      "checkpointu model widzi cały okres treningowy bloku. Wynik = średnie dzienne tempo wzrostu kapitału netto "
      "ciągłego rachunku, FLAT = 0.\n")
    a("| konfiguracja | rodzina | W | szer. | warstwy / jądro / bloki | lr | γ | entropia | luty | kwiecień | wynik |")
    a("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in tab:
        p = r["params"]
        extra = p.get("mlp_layers", p.get("gru_layers", p.get("tcn_kernel", p.get("transformer_blocks"))))
        a(f"| {r['name']} | {p['family']} | {p['window']} | {p['width']} | {extra} | {p['lr']:.2e} | {p['gamma']} | "
          f"{p['entropy_coeff']} | {_f(r['feb'])} | {_f(r['apr'])} | {_f(r['score'])} |")
    a("\nArchitektura × okno (wynik przesiewu):\n")
    a("| rodzina \\ W | " + " | ".join(map(str, WS)) + " |")
    a("|---|" + "---:|" * len(WS))
    for fam in FAMS:
        cells = []
        for w in WS:
            m = [r for r in tab if r["params"]["family"] == fam and r["params"]["window"] == w and r["score"] is not None]
            cells.append(f"{m[0]['score']:+.5f}" if m else "–")
        a(f"| {fam} | " + " | ".join(cells) + " |")
    a("\nFaktyczne pokrycie danych do pierwszego checkpointu (z metryk iteracji):\n")
    a("| konfiguracja | blok | fragmenty | dni treningu | zakres |")
    a("|---|---|---:|---:|---|")
    cov_rows = []
    for r in tab:
        for b in ("feb", "apr"):
            cv = coverage(r["name"], b, 37, bud["screening"])
            if cv:
                cov_rows.append({"config": r["name"], "block": b, **cv})
                a(f"| {r['name']} | {b} | {cv['fragments']} / {cv['of']} | {cv['days']} / {cv['of_days']} | "
                  f"{cv['first']} → {cv['last']} |")
    R._jw({"rows": cov_rows}, REP / "v2_coverage.json")
    a("")
    # ---- promotion
    if (V.V2 / "promotion_selection.json").exists():
        pt = V.promote_table()
        R._jw({"rows": pt}, REP / "v2_promotion.json")
        a(f"## 8. Awans (6 konfiguracji wznowionych do {bud['promotion'] * MPD:.2f} M, luty + kwiecień)\n")
        a("| konfiguracja | dlaczego | przesiew 3 M | luty 6 M | kwiecień 6 M | wynik 6 M |")
        a("|---|---|---:|---:|---:|---:|")
        for r in pt:
            a(f"| {r['name']} ({r['params']['family']} W{r['params']['window']}) | {r['why']} | {_f(r['screen_score'])} | "
              f"{_f(r['feb'])} | {_f(r['apr'])} | {_f(r['score'])} |")
        a("\nWznowienia z pełnym stanem (Adam, RNG, pozycja harmonogramu) z checkpointu 3 M tego samego przebiegu.\n")
    # ---- finalists
    if (V.V2 / "finalists.json").exists():
        ft = V.finalist_table()
        R._jw(ft, REP / "v2_finalists.json")
        a("## 9. Finał (2 konfiguracje × luty / kwiecień / lipiec × seedy 37–39, punkty 6 i 12 M)\n")
        for x in V.finalist_selection():
            a(f"- {x['name']}: {json.dumps(x['params'])} (awans {x['score']:+.5f})")
        a("\n| konfiguracja | budżet | luty 37 | luty 38 | luty 39 | kwiecień 37 | kwiecień 38 | kwiecień 39 | "
          "lipiec 37 | lipiec 38 | lipiec 39 | średnia (9) |")
        a("|---|---:|" + "---:|" * 10)
        for cd in ft["candidates"]:
            cells = []
            for b in ("feb", "apr", "jul"):
                for s in (37, 38, 39):
                    r = next(q for q in ft["rows"] if q["trial"] == cd["trial"] and q["iterations"] == cd["iterations"]
                             and q["block"] == b and q["seed"] == s)
                    cells.append(_f(r["score"]))
            a(f"| {cd['trial']} | {cd['iterations'] * MPD:.1f} M | " + " | ".join(cells) + f" | {_f(cd['mean_score'])} |")
        a("\nŚrednie po blokach i po seedach (czy o wyniku przesądził jeden miesiąc lub seed):\n")
        a("| konfiguracja | budżet | luty | kwiecień | lipiec | seed 37 | seed 38 | seed 39 | niekorzystne wykonanie (9) |")
        a("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for cd in ft["candidates"]:
            rr = [q for q in ft["rows"] if q["trial"] == cd["trial"] and q["iterations"] == cd["iterations"]]
            mb = {b: np.mean([q["score"] for q in rr if q["block"] == b and q["score"] is not None] or [np.nan])
                  for b in ("feb", "apr", "jul")}
            ms = {s: np.mean([q["score"] for q in rr if q["seed"] == s and q["score"] is not None] or [np.nan])
                  for s in (37, 38, 39)}
            adv = [q["adverse_score"] for q in rr]
            am = float(np.mean(adv)) if all(x is not None for x in adv) else None
            a(f"| {cd['trial']} | {cd['iterations'] * MPD:.1f} M | " + " | ".join(f"{mb[b]:+.5f}" for b in mb) + " | "
              + " | ".join(f"{ms[s]:+.5f}" for s in ms) + f" | {_f(am)} |")
        if ft["winner"]:
            w = ft["winner"]
            a(f"\n**Wybór:** {w['trial']} przy {w['iterations'] * MPD:.1f} M decyzji (średnia {w['mean_score']:+.5f} "
              "na dobę po 3 blokach × 3 seedach).\n")
    dp = V.V2 / "dense_days.json"
    if dp.exists():
        d = R._j(dp)["rows"]
        R._jw({"rows": d}, REP / "v2_dense_days.json")
        a("### Finaliści na dniach z gęstym mark (1. dzień każdego bloku, rachunek dzienny od 100 USDC, średnia z 3 "
          "seedów i 3 dni)\n")
        a("| konfiguracja | budżet | mark archiwum | Tardis co minutę | Tardis gęsty |")
        a("|---|---:|---:|---:|---:|")
        keys = sorted({(r["trial"], r["iterations"]) for r in d})
        for t, it in keys:
            vals = [np.mean([r["log_growth"] for r in d if r["trial"] == t and r["iterations"] == it
                             and r["variant"] == v] or [np.nan]) for v in ("archive", "minute", "dense")]
            a(f"| {t} | {it * MPD:.1f} M | " + " | ".join(f"{x:+.5f}" for x in vals) + " |")
        a("")
    # ---- holdout
    hp = V.V2 / "holdout" / "results.json"
    verdict = ("Kampania v2 WSTRZYMANA 2026-11-24 na polecenie użytkownika (przejście do modelu wykonania taker, "
               "reports/rl_exec_depth_btc_perp.md) po przesiewie s00–s09 i lutym s10; awans, finał, trening końcowy i "
               "holdout nie zostały uruchomione. Ostatnie zapisy: v2/runs/s10/apr_s37/ckpt_0049.pt, "
               "v2/runs/s11/feb_s37/ckpt_0049.pt (wznawialne, nieocenione).")
    if hp.exists():
        res = R._j(hp)
        ch = R._j(V.V2 / "final" / "frozen_choice.json")
        days = sum(s["days"] for s in res["segments"])
        a("## 10. Trening końcowy i holdout\n")
        a(f"Zamrożony wybór: {ch['trial']} {json.dumps(ch['params'])}, {ch['decisions'] / 1e6:.2f} M decyzji. Trening "
          "od zera dla seedów 37 / 38 / 39 na wszystkich fragmentach przed 2026-08-01 (skaler na całym okresie "
          f"treningowym). Replay holdoutu obejmuje **{days:.0f} dni** z 94 (2026-08-01 → 2026-11-03), w "
          f"{len(res['segments'])} wspólnych odcinkach: "
          + ", ".join(f"{s['start'][:10]}→{s['end'][:10]}" for s in res["segments"]) + ".\n")
        for variant, v in res["variants"].items():
            a(f"### `{variant}`" + {"central": " (kalibracja centralna, minutowy mark archiwum; wariant rankingowy)",
                                    "dense_mixed": " (centralna, gęsty mark Tardis w dniach "
                                    + ", ".join(res.get("dense_days_used", [])) + ")",
                                    "adverse": " (niekorzystna kalibracja wykonania)"}.get(variant, "") + "\n")
            a("| polityka | wynik / doba | PnL USDC | maks. obsunięcie | obrót USD | opłaty USD | likwidacje | "
              "wyjścia SL | wyjścia TP | niewykonania (dane) | DEPTH_NO_DATA | wyczerpanie |")
            a("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
            for n, x in v.items():
                sg = x["segments"]
                a(f"| {n} | {x['score']:+.5f} | {x['pnl_usd']:+.2f} | {100 * max(s['max_drawdown'] for s in sg):.1f}% | "
                  f"{sum(s['turnover_usd'] for s in sg):,.0f} | {sum(s['fees_usd'] for s in sg):.2f} | "
                  f"{sum(s['liquidations'] for s in sg)} | {sum(s['sl_exits'] for s in sg)} | "
                  f"{sum(s['tp_exits'] for s in sg)} | {sum(s['data_limited_steps'] for s in sg)} | "
                  f"{sum(s['depth_no_data_orders'] for s in sg)} | {'tak' if any(s['exhausted'] for s in sg) else 'nie'} |")
            rl = [v[n]["score"] for n in v if n != "FLAT"]
            a(f"\nŚrednia trzech seedów: {np.mean(rl):+.5f} / doba; FLAT 0.\n")
            png = REP / f"holdout_equity_{variant}.png"
            HR.chart_holdout(res, variant, png)
            a(f"![holdout {variant}](rl_window_hpo_v1/{png.name})\n")
        cen = res["variants"]["central"]
        rl = [cen[n]["score"] for n in cen if n != "FLAT"]
        beat = sum(x > 0 for x in rl)
        verdict = (f"Holdout ({days:.0f} dni, kalibracja centralna): średnio {np.mean(rl):+.5f} na dobę, "
                   f"{beat} z 3 seedów powyżej FLAT (0). ")
        verdict += ("Polityka RL nie pobiła FLAT." if np.mean(rl) <= 0 else "Średnia trzech polityk jest powyżej FLAT.")
    ft = V.finalist_table() if (V.V2 / "finalists.json").exists() else None
    if ft and all(cd["complete"] for cd in ft["candidates"]):
        best = {}
        for cd in ft["candidates"]:
            best[cd["trial"]] = max(best.get(cd["trial"], -9), cd["mean_score"])
        if all(v <= 0 for v in best.values()):
            verdict += (" W finale obaj finaliści przegrywają z FLAT (najlepsze średnie: "
                        + ", ".join(f"{k} {v:+.5f}" for k, v in best.items()) + ").")
    L.insert(verdict_at, f"**Werdykt.** {verdict}\n")
    # ---- reproduction
    a("## 11. Odtworzenie, testy, ścieżki\n")
    a("```powershell\n$env:PYTHONPATH='src'\n.venv-rl\\Scripts\\python.exe -m trilevel_v1.rl.dedup_audit fragments; "
      "python -m trilevel_v1.rl.dedup_audit rebuild\n"
      ".venv-rl\\Scripts\\python.exe -m trilevel_v1.rl.history download-l2 --holdout; python -m trilevel_v1.rl.history parse-l2\n"
      ".venv-rl\\Scripts\\python.exe -m trilevel_v1.rl.features2 rank; python -m trilevel_v1.rl.features2 build\n"
      ".venv-rl\\Scripts\\python.exe -m trilevel_v1.rl.densemark verify; python -m trilevel_v1.rl.densemark compare\n"
      ".venv-rl\\Scripts\\python.exe -m trilevel_v1.rl.hpo fragments; python -m trilevel_v1.rl.hpo freeze --bench reports\\rl_window_hpo_v1\\bench.json\n"
      "scripts\\run_rl_window_hpo_v2.ps1          # freeze v2, przesiew, awans, finał, adverse, gęsty mark, trening końcowy, holdout, raport\n```\n")
    a("- Manifest danych: `reports/rl_window_hpo_v1/features_manifest.json`, `plan.json` (v1: fragmenty z sha256, "
      "odcinki, wyłączone dni), `plan_v2.json`; audyt transakcji `reports/rl_trades_dedup/`.\n"
      "- Checkpointy: `data/rl/runs/window_hpo_v1/v2/runs/<konfiguracja>/<blok>_s<seed>/ckpt_XXXX.pt` (pełny stan), "
      "polityki końcowe `data/rl/runs/window_hpo_v1/v2/final/<konfiguracja>/final_s<seed>/`, krzywe holdoutu "
      "`.../v2/holdout/curves_*.npz`; v1: `data/rl/runs/window_hpo_v1/screening/`.\n"
      "- Testy: `tests/test_rl_window_hpo.py`, `tests/test_rl_trades_dedup.py` (nowe), `tests/test_rl_env.py`, "
      "`tests/test_rl_taker_tpsl.py`, `tests/test_rl_reward_scale.py`, `tests/test_repair_mc_v2.py`, Rust "
      "`cargo test` (wyniki w sekcji testów poniżej).\n")
    tp = REP / "tests.txt"
    if tp.exists():
        a("```\n" + tp.read_text(encoding="utf-8").strip() + "\n```\n")
    HR.OUT_MD.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(HR.OUT_MD)
