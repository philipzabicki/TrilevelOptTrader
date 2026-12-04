"""Report of the t136 -> PPO A/B pilot (reports/rl_t136_ppo_pilot_v1.md, table csv / json)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from . import t136_ppo as P

MD = Path("reports/rl_t136_ppo_pilot_v1.md")
BLOCKS = [("jul", "główny (po końcu treningu PPO i t136)"), ("feb", "diagnostyka (w treningu PPO i t136)"),
          ("apr", "diagnostyka (w treningu PPO i t136)")]


def ev_key(block: str, it: int) -> str:
    return str(it) if block == P.TRAIN_BLOCK else f"{block}:{it}"


def summ(e: dict) -> dict:
    sg = e["segments"]
    return {"pnl_usd": e["pnl_usd"], "score": e["score"], "fees_usd": sum(s["fees_usd"] for s in sg),
            "turnover_usd": sum(s["turnover_usd"] for s in sg), "closes": sum(s["closes"] for s in sg),
            "reversals": sum(s["reversals"] for s in sg), "opens_from_flat": sum(s["opens_from_flat"] for s in sg),
            "position_changes": sum(s["position_changes"] for s in sg), "funding_usd": sum(s["funding_usd"] for s in sg),
            "sl_exits": sum(s["sl_exits"] for s in sg), "tp_exits": sum(s["tp_exits"] for s in sg),
            "exhausted": any(s["exhausted"] for s in sg), "max_drawdown": max(s["max_drawdown"] for s in sg),
            "minutes_in_position": sum(s["minutes_in_position"] for s in sg), "eval_s": e.get("eval_s")}


def rows() -> list[dict]:
    out = []
    for s in P.SEEDS:
        recs = {v: P._jo(P.rd(v, s) / "run.json") for v in P.VARIANTS}
        for b, _ in BLOCKS:
            for it in (98, 49):
                k = ev_key(b, it)
                e = {v: (recs[v] or {}).get("evals", {}).get(k) for v in P.VARIANTS}
                if any(x is None for x in e.values()):
                    continue
                a, bb = summ(e["A"]), summ(e["B"])
                out.append({"seed": s, "block": b, "iteration": it, "role": "main" if b == "jul" else "diagnostic",
                            **{f"A_{x}": y for x, y in a.items()}, **{f"B_{x}": y for x, y in bb.items()},
                            "B_minus_A_usd": bb["pnl_usd"] - a["pnl_usd"], "B_minus_A_score": bb["score"] - a["score"],
                            "A_vs_flat_usd": a["pnl_usd"], "B_vs_flat_usd": bb["pnl_usd"]})
    return out


def summary(rs: list[dict], block: str, it: int) -> dict | None:
    x = [r for r in rs if r["block"] == block and r["iteration"] == it]
    if not x:
        return None
    d = np.array([r["B_minus_A_usd"] for r in x])
    return {"block": block, "iteration": it, "pairs": len(x), "mean_B_minus_A_usd": float(d.mean()),
            "median_B_minus_A_usd": float(np.median(d)),
            "mean_B_minus_A_score": float(np.mean([r["B_minus_A_score"] for r in x])),
            "B_beats_A": int((d > 0).sum()), "B_beats_flat": int(sum(r["B_pnl_usd"] > 0 for r in x)),
            "A_beats_flat": int(sum(r["A_pnl_usd"] > 0 for r in x)),
            "B_beats_A_and_flat": int(sum(r["B_minus_A_usd"] > 0 and r["B_pnl_usd"] > 0 for r in x)),
            "mean_A_usd": float(np.mean([r["A_pnl_usd"] for r in x])),
            "mean_B_usd": float(np.mean([r["B_pnl_usd"] for r in x])),
            "mean_A_fees": float(np.mean([r["A_fees_usd"] for r in x])),
            "mean_B_fees": float(np.mean([r["B_fees_usd"] for r in x]))}


def f(x, n=2):
    return "—" if x is None else (f"{x:+,.{n}f}" if isinstance(x, float) else str(x))


def u(x, n=0):
    return f"{x:,.{n}f}"


def report() -> dict:
    rs = rows()
    plan = P._j(P.OUT / "plan.json")
    chk = P._j(P.OUT / "checks.json")
    vec = P._j(P.OUT / "vectors.json")
    sums = [s for s in (summary(rs, b, it) for b, _ in BLOCKS for it in (98, 49)) if s]
    train = {}
    for v in P.VARIANTS:
        for s in P.SEEDS:
            r = P._jo(P.rd(v, s) / "run.json")
            if r and r.get("train"):
                t = r["train"][-1]
                train[f"{v}/{s}"] = {"wall_s": sum(x["wall_s"] for x in r["train"]), "decisions": t["decisions"],
                                     "cuda_max_alloc_gb": t["cuda_max_alloc_gb"], "scaler_sha": t["scaler_sha"],
                                     "table_extra_sha256": (r.get("table") or {}).get("extra_sha256")}
    P.REPORT.mkdir(parents=True, exist_ok=True)
    if rs:
        pl.DataFrame(rs).write_csv(P.REPORT / "pairs.csv")
    tab = {"rows": rs, "summary": sums, "train": train}
    P._jw(tab, P.REPORT / "table.json")
    P._jw(tab, P.OUT / "table.json")
    MD.write_text(markdown(rs, sums, train, plan, chk, vec), encoding="utf-8")
    print(json.dumps(sums, indent=1))
    return tab


def markdown(rs, sums, train, plan, chk, vec) -> str:
    L = []
    A = L.append
    main = next((s for s in sums if s["block"] == "jul" and s["iteration"] == 98), None)
    A("# Pilot A/B: 87 cech t136 w PPO market taker (rl_t136_ppo_pilot_v1)")
    A("")
    A("Gałąź `rl/hyperliquid-env`, config `configs/rl_t136_ppo_pilot_v1.json`, kod `src/trilevel_v1/rl/t136_ppo.py`, "
      "`t136_ppo_report.py`, `scripts/rl_t136_reference_forward.py`, `scripts/run_rl_t136_ppo.ps1`. Wyniki: "
      "`data/rl/runs/t136_ppo_pilot_v1` (plan, testy, wektory t136, przebiegi), tabele `reports/rl_t136_ppo_pilot_v1/`. "
      "Wyłącznie development; holdout (od 2026-08-01) zamknięty: 87 kolumn ma NaN na wierszach holdoutu i żaden "
      "replay ich nie czyta.")
    A("")
    A("## Wynik")
    A("")
    if main:
        A(f"- **Lipiec, checkpoint 98 (wynik główny, 3 pary):** średnia B−A {f(main['mean_B_minus_A_usd'])} USD "
          f"(mediana {f(main['median_B_minus_A_usd'])}); B lepszy od A w {main['B_beats_A']}/3 parach, B lepszy od FLAT "
          f"w {main['B_beats_flat']}/3, A lepszy od FLAT w {main['A_beats_flat']}/3. Średni PnL A {f(main['mean_A_usd'])}, "
          f"B {f(main['mean_B_usd'])} USD z 100 USDC; średnie prowizje A {u(main['mean_A_fees'], 2)}, "
          f"B {u(main['mean_B_fees'], 2)} USD.")
    for s in sums:
        if s is main:
            continue
        A(f"- {s['block']} @ {s['iteration']}{' (diagnostyka)' if s['block'] != 'jul' else ''}: B−A średnio "
          f"{f(s['mean_B_minus_A_usd'])} USD, B > A {s['B_beats_A']}/{s['pairs']}, B > FLAT {s['B_beats_flat']}/{s['pairs']}, "
          f"A > FLAT {s['A_beats_flat']}/{s['pairs']}.")
    A("")
    A("## Ustawienie")
    A("")
    p = plan["params"]["B"]
    A("- **PPO** = s00 z `rl_window_hpo_v2`, tak jak w etapie PPO arch study (`9f0c6b4`): MLP W1, 2 × 128 tanh, "
      "LayerNorm na całym wejściu, osobny aktor i krytyk; lr 3e-4, γ 0,999, entropia 0,01; PPO batch 1024 × horyzont 60 "
      "= 61 440 decyzji na iterację, 4 epoki, minibatch 4096, λ 0,95, clip 0,2, smooth-L1 krytyka, max grad 1,0; "
      "harmonogram low-discrepancy (1 iteracja na wizytę fragmentu), bf16 autocast. Nagroda ΔE w USDC "
      "(`equity_delta_v1`, skala 1), start 100 USDC, decyzja co minutę, akcje `taker_tpsl` (zlecenie z rozmiarem, "
      "dźwignia, SL, TP), wykonanie hyb + replay_depth (central), prowizje i funding bez zmian. Pełny config: "
      "`plan.json` (`ppo_config`, `env_config`, `params`).")
    A(f"- **Budżet i checkpoint:** {plan['target_iterations']} iteracji = 6 021 120 decyzji, checkpointy "
      f"{', '.join(map(str, plan['checkpoints']))}. Wynik główny przy stałym checkpoincie 98 (protokół finału arch "
      "study), 49 pokazany; bez wyboru checkpointu na wynikach.")
    fr = plan["train_fragment_ranges"]
    A(f"- **Trening (oba warianty, wszystkie seedy):** {len(plan['train_fragments'])} fragmentów 7-dniowych od "
      f"{fr[0][0][:10]} do {fr[-1][1][:10]} (koniec wyłączny; ostatni fragment {fr[-1][0][:10]}–{fr[-1][1][:10]}), czyli "
      "blok `jul` bazowego pilota. Skaler PPO na [2025-05-06, 2026-07-01). Sześć treningów pozwala na jeden zakres "
      "na wariant i seed; wybrano ten kończący się razem z wierszami treningowymi t136.")
    seg = plan["segments"]
    A("- **Replay** (ciągły rachunek od 100 USDC na segment, deterministyczny wybór akcji, wycena mtm_v2, FLAT = 0):")
    for b, role in BLOCKS:
        A(f"  - `{b}` — {role}: " + "; ".join(f"{s['start'][:10]} → {s['end'][:10]}" for s in seg[b])
          + (" (2026-07-08 wyłączony: luka mark)" if b == "jul" else ""))
    A("  Luty i kwiecień leżą w zakresie treningu PPO i w wierszach treningowych t136 (etykiety t68 z tych miesięcy), "
      "więc są **diagnostyką**. Każdy replay modelu używa tabeli jego treningu (skaler `jul` + jego 87 kolumn).")
    A("- **Warianty:** A = 354 cechy PPO + 87 zer, B = 354 cechy PPO + 87 wartości t136 sparowanego seedu. Seed PPO s ↔ "
      "seed t136 s. Te same wagi początkowe aktora i krytyka w parze (sprawdzone), te same fragmenty i starty epizodów.")
    A("")
    A("## t136")
    A("")
    A(f"- Trial 136 `rl_tcn_oracle_v3` (`{P.T136_CID}`): d 87, bloki k2d1 / k9d1 / k3d9 / k8d4, SiLU, dropout 0,174 "
      "(nieaktywny w eval), bez LN i skip, okno 2 min, głowica 87 → 58 (SiLU) → 3. Checkpointy bloku 2026-07 (wiersze "
      "z etykietą przed 2026-07-01), wybrane na walidacji lipcowej:")
    for s in P.SEEDS:
        r = vec["seeds"][str(s)]
        A(f"  - s{s}: {r['best']['name']} epoki 1 ({r['best']['step']} aktualizacji), CE {r['best']['ce']:.5f}, "
          f"sha `{r['checkpoint_sha256'][:16]}`")
    A("- Wejście: 354 cechy features2 w kolejności treningu, imputacja medianą i standaryzacja zapisanym skalerem "
      "2026-07 (dopasowany ponownie: sha `917c7021bf5d06e9`, 627 191 wierszy, zgodny). Wektor wiersza r = wyjście "
      "ostatniego bloku TCN dla najnowszej pozycji okna [r−1, r], float32, eval(), bez gradientów, ustawienia numeryczne "
      "treningu t136 (bez TF32, algorytmy deterministyczne), batch ewaluacji 4096; liczony raz na seed dla wierszy "
      "1 … dev−1 i zapisany (`t136_vectors/s*.npz`, sha w `vectors.json`).")
    A("- **Oś czasu:** obserwacja w chwili decyzji t używa ostatniego wiersza features2 dostępnego w t − 200 ms "
      "(opóźnienie obserwacji środowiska); wiersz minuty m jest dostępny od m + 1 min. Np. decyzja 2026-07-15 12:00 "
      "→ wiersz minuty 11:58 (dostępny 11:59), okno t136 = minuty 11:57 i 11:58; to ten sam wiersz, który dostaje "
      "354-kolumnowa część obserwacji PPO.")
    st = vec["seeds"]["37"]["stats"]
    A(f"- Skala wektorów (s37): średnia {st['mean']:.3f}, odchylenie {st['std']:.3f}, |x| p99 {st['abs_p99']:.2f}, "
      f"min / max {st['min']:.1f} / {st['max']:.1f}; odchylenia wymiarów {st['per_dim_std_min']:.2f}–{st['per_dim_std_max']:.2f}. "
      "Wektory dołączone bez dodatkowej standaryzacji (wejście MLP i tak przechodzi przez LayerNorm).")
    A("")
    A("## Testy integracji (przed pełnym treningiem)")
    A("")
    vr = chk["vectors_reproduction"]
    A(f"- **Odtworzenie t136:** głowica na zapisanych wektorach daje dokładnie zapisane logity walidacji lipcowej "
      f"(44 640 wierszy) i predykcji lipcowej (44 639) dla 3/3 seedów, różnica 0 "
      f"({'tak' if all(x['valid_logits_equal'] and x['july_logits_equal'] for x in vr.values()) else 'NIE'}); ponowne "
      "przeliczenie wycinka bitowo równe.")
    A("- **Wektor otrzymywany przez PPO vs niezmodyfikowany forward t136** (te same dwie minuty, 2026-07-15 12:00 i "
      "12:01; referencja = oryginalny kod `tcn_oracle2.build_model` z worktree mlp6, hook na ostatnim bloku; po stronie "
      "PPO = wejście pierwszej warstwy sieci aktora, kolumny 355–441):")
    for s, r in chk["received_vs_reference"].items():
        x, y, z = r["received_vs_reference"], r["table_vs_single_step_two_minutes"], r["table_vs_single_step_64_random_rows"]
        A(f"  - s{s}: wiersze {r['feature_rows']}; max |Δ| vs referencja {x['max_abs_diff']:.2e} (w tolerancji: "
          f"{x['within_tolerance']}, bitowo: {x['bitwise_equal']}); wejście = zapisana tabela bitowo: "
          f"{r['received_equals_stored_table']}; batch vs pojedynczy krok: 2 minuty {y['max_abs_diff']:.2e}, 64 losowe "
          f"wiersze {z['max_abs_diff']:.2e} (w tolerancji: {y['within_tolerance'] and z['within_tolerance']})")
    A("  Tolerancja ustalona przed testem: |Δ| ≤ 1e-5 · max(1, |ref|). Różnice ~1e-6 wynikają z innego kształtu batcha "
      "(inne kernele GEMM); obliczenia o tym samym kształcie są bitowo równe.")
    c = chk["causality"]
    A(f"- **Przyczynowość** (wiersz r = {c['row']}, surowy wiersz r+1 ustawiony na +1000 i osobno na NaN): wektor t136 "
      f"wiersza r bitowo bez zmian ({c['plus1000']['t136_row_r_bitwise_equal']} / {c['nan']['t136_row_r_bitwise_equal']}), "
      f"wiersz r+1 zmieniony ({c['plus1000']['t136_row_r1_changed']} / {c['nan']['t136_row_r1_changed']}); obserwacja PPO "
      f"w t bitowo bez zmian ({c['plus1000']['ppo_obs_row_r_bitwise_equal']} / {c['nan']['ppo_obs_row_r_bitwise_equal']}), "
      f"w t+1 zmieniona ({c['plus1000']['ppo_obs_row_r1_changed']} / {c['nan']['ppo_obs_row_r1_changed']}).")
    sm = chk["smoke"]
    A(f"- **Smoke A / B** (1 iteracja PPO, 61 440 decyzji, blok jul, s37): wejście sieci {sm['A']['rollout_input_dim']} "
      f"= 441 cech + 24 pola konta; A: 87 kolumn = 0 w {sm['A']['rows_checked']} obserwacjach "
      f"({sm['A']['extra_all_zero']}); B: 87 kolumn = tabela t136 ({sm['B']['extra_columns_match_table']}), skończone. "
      f"Identyczne wagi początkowe A i B: aktor {sm['same_initial_weights_A_B']['actor']}, krytyk "
      f"{sm['same_initial_weights_A_B']['critic']}. Aktualizacja zmienia aktora; tabela niezmieniona, poza parametrami "
      f"optymalizatora, bez gradientu. Wagi t136 po aktualizacji PPO identyczne (sha stanu przed = po: "
      f"{sm['t136_weights_unchanged']['equal']}, plik checkpointu bez zmian: "
      f"{sm['t136_weights_unchanged']['checkpoint_file_unchanged']}).")
    ps = chk["pipeline_s00"]
    A(f"- **Potok:** ten sam runner bez dodatkowych kolumn trenuje s00 jul s37 do 12 iteracji z aktorem i krytykiem "
      f"bitowo równymi zapisanemu `ckpt_0012.pt` arch study ({ps['actor_bitwise_equal']} / {ps['critic_bitwise_equal']}), "
      f"skaler {ps['scaler_sha']} = zapisany.")
    A("")
    A("## Tabele")
    A("")
    A("FLAT = 0 USD (protokół v2), więc „vs FLAT” = PnL netto. Zamknięcie = krok, po którym pozycja jest zerowa, a "
      "przed nim nie była (z SL / TP / likwidacją); odwrócenie long ↔ short w jednym kroku liczone osobno.")
    for b, role in BLOCKS:
        for it in (98, 49):
            x = [r for r in rs if r["block"] == b and r["iteration"] == it]
            if not x:
                continue
            A("")
            A(f"#### {b}, checkpoint {it} — {role}")
            A("")
            A("| seed | PnL A | PnL B | B−A | A vs FLAT | B vs FLAT | prowizje A / B | obrót A / B | zamknięcia A / B "
              "| rewersy A / B | wynik dzienny A / B | wyczerpany A / B |")
            A("|---|---|---|---|---|---|---|---|---|---|---|---|")
            for r in x:
                A(f"| {r['seed']} | {f(r['A_pnl_usd'])} | {f(r['B_pnl_usd'])} | {f(r['B_minus_A_usd'])} | "
                  f"{f(r['A_vs_flat_usd'])} | {f(r['B_vs_flat_usd'])} | {u(r['A_fees_usd'], 2)} / {u(r['B_fees_usd'], 2)} | "
                  f"{u(r['A_turnover_usd'])} / {u(r['B_turnover_usd'])} | {r['A_closes']} / {r['B_closes']} | "
                  f"{r['A_reversals']} / {r['B_reversals']} | {r['A_score']:+.5f} / {r['B_score']:+.5f} | "
                  f"{'tak' if r['A_exhausted'] else 'nie'} / {'tak' if r['B_exhausted'] else 'nie'} |")
    A("")
    A("#### Podsumowanie")
    A("")
    A("| blok | ckpt | pary | średnia B−A USD | mediana B−A | B > A | B > FLAT | A > FLAT | B > A i FLAT | śr. PnL A | śr. PnL B |")
    A("|---|---|---|---|---|---|---|---|---|---|---|")
    for s in sums:
        A(f"| {s['block']} | {s['iteration']} | {s['pairs']} | {f(s['mean_B_minus_A_usd'])} | {f(s['median_B_minus_A_usd'])} "
          f"| {s['B_beats_A']} | {s['B_beats_flat']} | {s['A_beats_flat']} | {s['B_beats_A_and_flat']} | "
          f"{f(s['mean_A_usd'])} | {f(s['mean_B_usd'])} |")
    if train:
        A("")
        A("#### Trening")
        A("")
        A("| przebieg | decyzje | czas s | VRAM GB | skaler | sha 87 kolumn |")
        A("|---|---|---|---|---|---|")
        for k, t in train.items():
            A(f"| {k} | {t['decisions']:,} | {t['wall_s']:.0f} | {t['cuda_max_alloc_gb']:.2f} | {t['scaler_sha']} | "
              f"`{(t['table_extra_sha256'] or '')[:16]}` |")
    A("")
    A("## Ograniczenia")
    A("")
    A("- Trzy pary w bloku głównym: wynik pilota, nie test istotności.")
    A("- t136 widział wiersze lutego–czerwca w treningu (z etykietami t68 znającymi przyszłość), a PPO trenuje na tych "
      "samych miesiącach: w treningu PPO wektory t136 są in-sample, w lipcu out-of-sample. Przesunięcie rozkładu "
      "między treningiem a lipcem jest częścią tego, co pilot mierzy.")
    A("- Wariant A nie jest identyczny z zapisanym s00 (LayerNorm i pierwsza warstwa mają 87 dodatkowych wejść, inna "
      "inicjalizacja), dlatego porównanie idzie A vs B, a s00 służy tylko do sprawdzenia potoku.")
    A("- Replay luty / kwiecień: diagnostyka na danych treningowych.")
    return "\n".join(L) + "\n"
