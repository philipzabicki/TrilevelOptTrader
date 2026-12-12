"""Report of the t136 -> PPO A/B pilot on the continuous action space (reports/rl_t136_ppo_cont_v1.md + tables)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from . import t136_ppo_cont as P

MD = Path("reports/rl_t136_ppo_cont_v1.md")
BLOCKS = [("jul", "główny (po końcu treningu PPO i t136)"), ("feb", "diagnostyka (w treningu PPO i t136)"),
          ("apr", "diagnostyka (w treningu PPO i t136)")]
REJ = {"2": "rozmiar 0 po zaokrągleniu", "3": "poniżej min. nominału 10 USD", "4": "za mały depozyt",
       "9": "brak pozycji", "10": "IOC bez filla", "11": "zmiana dźwigni: za mało wolnego depozytu",
       "12": "cena SL/TP ≤ 0 / zła strona po zaokrągleniu"}
V1 = P.V1_OUT


def ev_key(block: str, it: int) -> str:
    return str(it) if block == P.TRAIN_BLOCK else f"{block}:{it}"


def merge(d: list[dict]) -> dict:
    out: dict = {}
    for x in d:
        for k, v in x.items():
            out[k] = out.get(k, 0) + v
    return out


def summ(e: dict) -> dict:
    sg = e["segments"]
    acts = [s.get("actions") or {} for s in sg]
    cat = lambda k: [a.get(k, []) for a in acts]                                   # noqa: E731
    return {"pnl_usd": e["pnl_usd"], "score": e["score"], "fees_usd": sum(s["fees_usd"] for s in sg),
            "turnover_usd": sum(s["turnover_usd"] for s in sg), "closes": sum(s["closes"] for s in sg),
            "reversals": sum(s["reversals"] for s in sg), "opens_from_flat": sum(s["opens_from_flat"] for s in sg),
            "funding_usd": sum(s["funding_usd"] for s in sg), "sl_exits": sum(s["sl_exits"] for s in sg),
            "tp_exits": sum(s["tp_exits"] for s in sg), "exhausted": any(s["exhausted"] for s in sg),
            "max_drawdown": max(s["max_drawdown"] for s in sg),
            "minutes_in_position": sum(s["minutes_in_position"] for s in sg),
            "order_kind": merge(cat("order_kind")), "sl_kind": merge(cat("sl_kind")), "tp_kind": merge(cat("tp_kind")),
            "order_rejects": merge(cat("order_rejects")), "order_no_fill": sum(a.get("order_no_fill", 0) for a in acts),
            "lev_rejects": merge(cat("lev_rejects")), "sl_rejects": merge(cat("sl_rejects")),
            "tp_rejects": merge(cat("tp_rejects")),
            "lev_chosen": np.sum([a.get("lev_chosen", [0] * 40) for a in acts], 0).tolist(),
            "size": sum(cat("size_frac_trades"), []), "sl_bps": sum(cat("sl_bps_set"), []),
            "tp_bps": sum(cat("tp_bps_set"), []), "sl_sets": sum(a.get("sl_sets", 0) for a in acts),
            "tp_sets": sum(a.get("tp_sets", 0) for a in acts), "eval_s": e.get("eval_s")}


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
            "median_B_minus_A_usd": float(np.median(d)), "B_beats_A": int((d > 0).sum()),
            "B_beats_flat": int(sum(r["B_pnl_usd"] > 0 for r in x)), "A_beats_flat": int(sum(r["A_pnl_usd"] > 0 for r in x)),
            "B_beats_A_and_flat": int(sum(r["B_minus_A_usd"] > 0 and r["B_pnl_usd"] > 0 for r in x)),
            "mean_A_usd": float(np.mean([r["A_pnl_usd"] for r in x])), "mean_B_usd": float(np.mean([r["B_pnl_usd"] for r in x])),
            "mean_A_fees": float(np.mean([r["A_fees_usd"] for r in x])), "mean_B_fees": float(np.mean([r["B_fees_usd"] for r in x]))}


def v1_rows() -> dict:
    """First pilot (discrete grid), same blocks / checkpoints: PnL per variant and seed (reference only)."""
    out = {}
    for v in P.VARIANTS:
        for s in P.SEEDS:
            r = P._jo(V1 / "runs" / v / f"jul_s{s}" / "run.json") or {}
            for b, _ in BLOCKS:
                for it in (98, 49):
                    e = r.get("evals", {}).get(ev_key(b, it))
                    if e:
                        out[(v, s, b, it)] = (e["pnl_usd"], sum(x["fees_usd"] for x in e["segments"]))
    return out


def f(x, n=2):
    return "—" if x is None else (f"{x:+,.{n}f}" if isinstance(x, float) else str(x))


def u(x, n=0):
    return f"{x:,.{n}f}"


def q(v, ps=(10, 50, 90), n=2) -> str:
    if not v:
        return "—"
    a = np.asarray(v)
    return " / ".join(f"{np.percentile(a, p):.{n}f}" for p in ps)


def rej(d: dict) -> str:
    m: dict = {}
    for k, n in d.items():                      # codes were stored as "9" or "9.0"
        kk = str(int(float(k)))
        m[kk] = m.get(kk, 0) + n
    return ", ".join(f"{REJ.get(k, k)} {n:,}" for k, n in sorted(m.items(), key=lambda kv: -kv[1])) or "—"


def levs(c: list) -> str:
    c = np.asarray(c)
    if c.sum() == 0:
        return "—"
    top = np.argsort(-c)[:3]
    mean = float((np.arange(1, 41) * c).sum() / c.sum())
    return ", ".join(f"{k + 1}× {c[k] / c.sum():.1%}" for k in top if c[k]) + f"; śr. {mean:.1f}×; różnych {int((c > 0).sum())}"


def report() -> dict:
    rs = rows()
    plan = P._j(P.OUT / "plan.json")
    chk = P._j(P.OUT / "checks.json")
    sums = [s for s in (summary(rs, b, it) for b, _ in BLOCKS for it in (98, 49)) if s]
    train = {}
    for v in P.VARIANTS:
        for s in P.SEEDS:
            r = P._jo(P.rd(v, s) / "run.json")
            if r and r.get("train"):
                t = r["train"][-1]
                train[f"{v}/{s}"] = {"wall_s": sum(x["wall_s"] for x in r["train"]), "decisions": t["decisions"],
                                     "cuda_max_alloc_gb": t["cuda_max_alloc_gb"], "scaler_sha": t["scaler_sha"],
                                     "steps_per_s": t["steps_per_s_median"],
                                     "table_extra_sha256": (r.get("table") or {}).get("extra_sha256")}
    P.REPORT.mkdir(parents=True, exist_ok=True)
    def small(r):                       # per-decision value lists -> count + p10 / p50 / p90 (kept small in git)
        o = {}
        for k, v in r.items():
            if k.split("_", 1)[-1] in ("size", "sl_bps", "tp_bps"):
                a = np.asarray(v, float)
                o[k] = {"n": int(a.size), **({f"p{q}": float(np.percentile(a, q)) for q in (10, 50, 90)} if a.size else {})}
            else:
                o[k] = v
        return o
    rs_small = [small(r) for r in rs]
    flat = [{k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in r.items()} for r in rs_small]
    if flat:
        pl.DataFrame(flat).write_csv(P.REPORT / "pairs.csv")
    tab = {"rows": rs_small, "summary": sums, "train": train}
    P._jw(tab, P.REPORT / "table.json")
    P._jw(tab, P.OUT / "table.json")
    rv = sorted((P.rldata.RL_ROOT / "runs" / "replay_view").glob("*/verify.json"))
    replays = {p.parent.name: P._j(p) for p in rv}
    bc = {p.parent.name: P._j(p) for p in (P.rldata.RL_ROOT / "runs" / "replay_view" / "_browser_check").glob("*/result.json")}
    MD.write_text(markdown(rs, sums, train, plan, chk, v1_rows(), replays, bc), encoding="utf-8")
    print(json.dumps(sums, indent=1))
    return tab


def markdown(rs, sums, train, plan, chk, v1, replays, bc) -> str:
    L = []
    A = L.append
    main = next((s for s in sums if s["block"] == "jul" and s["iteration"] == 98), None)
    dom = plan["env_config"]
    A("# Pilot A/B t136 → PPO na ciągłej przestrzeni akcji (rl_t136_ppo_cont_v1)")
    A("")
    A("Worktree `TrilevelOptTrader-rlc`, gałąź `rl/continuous-actions` (od `9f0c6b4` z kopią lokalnych zmian worktree "
      "`TrilevelOptTrader-rl`). Config `configs/rl_t136_ppo_cont_v1.json`, kod `src/trilevel_v1/rl/cont_action.py`, "
      "`t136_ppo_cont.py`, `cont_check.py`, `t136_ppo_cont_report.py`, `replay_view.py` (+ `replay_view_assets/`), silnik "
      "`rust/hlsim` (tryb `action_mode = continuous`), skrypt `scripts/run_rl_t136_ppo_cont.ps1`. Wyniki osobno od "
      "pierwszego pilota: `data/rl/runs/t136_ppo_cont_v1` (plan, kontrole, przebiegi, checkpointy), tabele "
      "`reports/rl_t136_ppo_cont_v1/`. Katalog pierwszego pilota (`t136_ppo_pilot_v1`) był tylko czytany (wektory t136, "
      "plan). Wyłącznie development; holdout od 2026-08-01 zamknięty.")
    A("")
    A("**Oznaczenia.** Dwie wersje tego samego agenta PPO: **A = bez t136** (obserwacja jak dotąd, 87 zer w miejscu "
      "sygnałów t136) i **B = z t136** (ta sama obserwacja + 87 sygnałów zamrożonego modelu t136). Każda trenowana "
      "3 razy z ziarnem losowym 37, 38, 39 (razem 6 treningów); w parze A/B o tym samym ziarnie identyczne wagi "
      "startowe, więc różnica B−A pokazuje wpływ sygnałów t136. „Checkpoint 98” = stan po pełnym treningu "
      "(98 iteracji), „49” = po połowie. FLAT = nie handlować (0 USD).")
    A("")
    A("## Wynik")
    A("")
    if main:
        A(f"- **Lipiec, checkpoint 98 (wynik główny, 3 pary):** średnia B−A {f(main['mean_B_minus_A_usd'])} USD "
          f"(mediana {f(main['median_B_minus_A_usd'])}); B > A w {main['B_beats_A']}/3 parach, B > FLAT w "
          f"{main['B_beats_flat']}/3, A > FLAT w {main['A_beats_flat']}/3. Średni PnL A {f(main['mean_A_usd'])}, "
          f"B {f(main['mean_B_usd'])} USD ze 100 USDC; średnie prowizje A {u(main['mean_A_fees'], 2)}, "
          f"B {u(main['mean_B_fees'], 2)} USD.")
    for s in sums:
        if s is main:
            continue
        A(f"- {s['block']} @ {s['iteration']}{' (diagnostyka)' if s['block'] != 'jul' else ''}: B−A średnio "
          f"{f(s['mean_B_minus_A_usd'])} USD, B > A {s['B_beats_A']}/{s['pairs']}, B > FLAT {s['B_beats_flat']}/{s['pairs']}, "
          f"A > FLAT {s['A_beats_flat']}/{s['pairs']}; śr. PnL A {f(s['mean_A_usd'])}, B {f(s['mean_B_usd'])} USD.")
    A("")
    A("## Przestrzeń akcji (wdrożona)")
    A("")
    A(f"- Zlecenie: brak, CLOSE, BUY, SELL. Dźwignia: każda całkowita 1×–{dom['lev_max']}×. Rozmiar BUY/SELL: ciągły "
      f"ułamek {dom['size_frac_min']:.0%}–100% dostępnego rozmiaru zlecenia wg `order_lots` silnika; Rust zaokrągla loty "
      "w dół i po opóźnieniu egzekucji sprawdza nominał, depozyt i reguły zlecenia (odrzut z powodem, bez podbijania).")
    A(f"- SL / TP: KEEP, CANCEL albo SET z odległością od mark w skali logarytmicznej aktora: SL {dom['sl_bps_min']:g}–"
      f"{dom['sl_bps_max']:g} bps, TP {dom['tp_bps_min']:g}–{dom['tp_bps_max']:g} bps (suma zakresów LONG / SHORT). Cena "
      "progu po zaokrągleniu do ticka (od mark) musi być dodatnia i po właściwej stronie mark dla pozycji, która została "
      "po fillu (inaczej odrzut `TPSL_PRICE`); stąd LONG SL < 100 % i SHORT TP < 100 %. Limit < 50 % siatki nie działa w "
      "trybie ciągłym. Kolejność: dźwignia, zlecenie, SL, TP (wspólna funkcja `execute_act` dla obu trybów).")
    A("- Aktor (wybory techniczne, `technical_choices` configu): kategorie maskowane (zlecenie 4, dźwignia 40, SL 3, TP 3), "
      "wartości ciągłe Beta(1 + softplus, 1 + softplus) na (0, 1); w rolloucie zapisywana akcja sprzed zaokrąglenia "
      "(float32 [7]) i jej log_prob; składnik rozmiaru tylko dla BUY/SELL, odległości SL (TP) tylko dla SET. Entropia = "
      "entropie kategorii + P(aktywne) × entropia Beta. Replay deterministyczny = moda każdego elementu. Maski: CLOSE "
      "tylko z pozycją, BUY/SELL zawsze przy znanym mark (bez dolnej granicy rozmiaru), dźwignia wg istniejącej reguły "
      "depozytu, CANCEL tylko z aktywnym progiem.")
    A("- Stare checkpointy: tryb dyskretny bez zmian (indeksy siatki → ten sam `execute_act`).")
    A("")
    A("## Weryfikacja przed treningiem")
    A("")
    g, bg, lp, dr, sm = chk["grid"], chk["between_grid"], chk["logprob"], chk["discrete"], chk["smoke"]
    A(f"- **Stara siatka, obie ścieżki** (fragment `{g['segment']}`, {g['envs']} rachunków × {g['steps']} decyzji, losowe "
      f"akcje siatki): {g['fields_compared']:,} porównań pól kroków, różne pola: {g['differing_step_fields'] or 'brak'}; "
      f"obserwacje równe: {g['observations_equal']}; zdarzenia i stany arkusza 4 śledzonych rachunków równe: "
      f"{all(g['traced_events_and_books_equal'].values())}; fille {g['totals']['fills']:,}, ustawienia SL / TP "
      f"{g['totals']['sl_sets']:,} / {g['totals']['tp_sets']:,}, wyzwolenia {g['totals']['sl_triggers']} / "
      f"{g['totals']['tp_triggers']}, prowizje {g['totals']['fees_usd']:,.2f} USD, suma PnL "
      f"{g['pnl_sum_usd'][0]:,.4f} = {g['pnl_sum_usd'][1]:,.4f} USD. Rust: `cont_on_grid_points_executes_exactly_like_discrete` "
      "(3 losowe rynki, porównanie rekordów kroków, obserwacji i śladów).")
    A(f"- **Wartości pomiędzy punktami siatki** ({bg['envs']} × {bg['steps']} losowych akcji ciągłych): dźwignia "
      f"zastosowana jak wybrana w {bg['leverage_changes_checked']:,} zmianach ({bg['leverage_applied_as_chosen']}); "
      f"{bg['trades_with_size_off_the_grid']:,} zleceń z rozmiarem spoza siatki; ceny {bg['tpsl_set_price_checks']['sets']:,} "
      f"ustawień SL / TP = zaokrąglenie mark z chwili dotarcia we właściwym kierunku, niezgodności "
      f"{bg['tpsl_set_price_checks']['mismatches']}. Odrzuty: zlecenie {rej(bg['reject_counts']['order'])}; dźwignia "
      f"{rej(bg['reject_counts']['lev'])}; SL {rej(bg['reject_counts']['sl'])}; TP {rej(bg['reject_counts']['tp'])}.")
    fc = bg["fixed_cases"]
    A("- Przypadki stałe (realny rynek lipca): " + "; ".join(f"`{k}` {'OK' if v['passed'] else 'BŁĄD'}" for k, v in fc.items())
      + f". Np. BUY 0,37 przy 17×: dźwignia {fc['buy_0.37_at_17x_sl42.5_tp333.3']['lev_after']}×, SL "
      f"{fc['buy_0.37_at_17x_sl42.5_tp333.3']['sl_px_set']:,.0f} / TP {fc['buy_0.37_at_17x_sl42.5_tp333.3']['tp_px_set']:,.0f} przy "
      f"mark {fc['buy_0.37_at_17x_sl42.5_tp333.3']['mark_at_arrival']:,.0f}; 1 % przy 1× ze 100 USDC → odrzut "
      "„poniżej min. nominału”, 1 % z 2 USDC → „rozmiar 0”. Testy jednostkowe Rust: 52/52.")
    A(f"- **log_prob** (zamrożone wagi, rollout {lp['decisions']:,} decyzji, {lp['precision']}): przeliczony log_prob tej "
      f"samej akcji z tymi samymi maskami = zapisany bitowo przy tym samym kształcie batcha "
      f"({lp['rollout_vs_recomputed_same_shape_bitwise']}, max |Δ| {lp['same_shape_max_abs']}), w kształcie mikrobatcha "
      f"aktualizacji max |Δ| {lp['update_micro_batch_shape_max_abs']}; ClipPPOLoss na minibatchu: clip_fraction "
      f"{lp['loss_minibatch'].get('clip_fraction')}, kl_approx {lp['loss_minibatch'].get('kl_approx')}. Zmiana "
      f"{lp['inactive_values_changed']:,} wartości nieaktywnych: log_prob bitowo bez zmian "
      f"({lp['inactive_change_bitwise_equal']}); zmiana aktywnych zmienia go we wszystkich {lp['active_rows']:,} wierszach "
      f"({lp['active_change_changes']}).")
    keys = [k for k in dr if "/" in k]
    A("- **Odtworzenie starych checkpointów (tryb dyskretny, nowy silnik):** " + "; ".join(
        f"{k}: PnL {dr[k]['pnl_usd'][0]:+.4f} = {dr[k]['pnl_usd'][1]:+.4f}, krzywe equity bitowo {dr[k]['equity_curves_bitwise_equal']}"
        for k in keys) + f"; trening dyskretny s00 do 12 iteracji = zapisany `ckpt_0012.pt` arch study (aktor / krytyk "
      f"{dr['pipeline_s00_ckpt12']['actor_bitwise_equal']} / {dr['pipeline_s00_ckpt12']['critic_bitwise_equal']}).")
    A(f"- **Smoke A / B** (1 iteracja, tryb ciągły): identyczne wagi początkowe w parze (aktor {sm['same_initial_weights_A_B']['actor']}, krytyk "
      f"{sm['same_initial_weights_A_B']['critic']}), "
      f"A: 87 zer ({sm['A']['extra_all_zero']}), B: tabela t136 ({sm['B']['extra_columns_match_table']}), wagi t136 "
      f"niezmienione ({sm['t136_weights_unchanged']['equal']}).")
    for k, v in replays.items():
        A(f"- **Replay z rejestrowaniem sieci vs zwykła ewaluacja** (`{k}`, {v['segment']}, okno {v['window_steps']} "
          f"decyzji od kroku {v['window_first_step']}, {v['fills_in_window']} filli): akcje {v['actions_equal']}, equity "
          f"{v['equity_equal']}, nagrody {v['rewards_equal']}, pozycje {v['pos_equal']}, prowizje {v['fees_equal']}, "
          f"funding {v['funding_equal']}, fille {v['fill_lots_equal']}"
          + (f", zapisana krzywa ewaluacji {v['stored_eval_curve_window_equal']}" if "stored_eval_curve_window_equal" in v else "")
          + ".")
    for k, v in bc.items():
        if "pan" not in v:                      # live-mode check
            A(f"- **Przeglądarka, tryb na żywo** (`{k}`): {v.get('models_listed')} wyuczonych modeli na liście, "
              f"przygotowanie danych {v.get('prepare_s')} s, decyzje liczone podczas odtwarzania "
              f"({v.get('computed_while_playing')}), po pauzie stop ({v.get('stops_when_paused')}), rysunek sieci "
              f"zmienia się z kursorem ({v.get('net_values_change_with_cursor')}); {v.get('t136_signals_vs_agent_input', '')}; "
              f"błędy strony: {len(v.get('page_errors', []))}.")
            continue
        A(f"- **Przeglądarka** (Edge/Chromium przez Playwright, replay `{k}`): przeciąganie osi {v['pan']['moved']}; klik w "
          f"fill → pauza {v['fill_click']['paused']} i decyzja filla {v['fill_click']['cursor_at_fill_decision']} (krok "
          f"{v['fill_click']['fill_step']}); po skoku do następnego filla kolumna aktywacji `{v['activation_after_jump']['layer']}` "
          f"zmieniona {v['activation_after_jump']['column_changed']}; przebieg neuronu {v['unit_line_drawn']}; arkusz "
          f"otwarty; błędy strony: {len(v['page_errors'])}. Zrzuty: `data/rl/runs/replay_view/_browser_check/{k}/`.")
    A("")
    A("## Ustawienie treningu (bez zmian względem pierwszego pilota poza akcjami)")
    A("")
    fr = plan["train_fragment_ranges"]
    A(f"- s00 (MLP W1, 2 × 128 tanh, LayerNorm), lr 3e-4, γ 0,999, entropia 0,01, PPO 1024 × 60 = 61 440 decyzji na "
      f"iterację, {plan['target_iterations']} iteracji = 6 021 120 decyzji, checkpointy {', '.join(map(str, plan['checkpoints']))}; "
      f"{len(plan['train_fragments'])} fragmentów {fr[0][0][:10]} … {fr[-1][1][:10]}; start 100 USDC, nagroda ΔE, koszty, "
      "opóźnienia (obs 200 ms, egzekucja 300 ms) i model egzekucji (hyb, replay_depth, central) jak w pierwszym pilocie; "
      "seed PPO s ↔ seed t136 s, identyczna inicjalizacja w parze. Różnice env względem pierwszego pilota: "
      + ", ".join(f"`{k}`" for k in sorted(plan["env_diff_vs_first_pilot"])) + ".")
    A("- Replaye pierwszego pilota: lipiec (główny, ckpt 98; 49 pokazany), luty i kwiecień (diagnostyka, w zakresie "
      "treningu). Ciągły rachunek od 100 USDC na segment, deterministyczny wybór akcji, mtm_v2, FLAT = 0.")
    A("")
    A("## Tabele")
    A("")
    A("„vs FLAT” = PnL netto (FLAT = 0). Zamknięcie = krok, po którym pozycja jest zerowa, a przed nim nie była. Obrót "
      "w USD. W nawiasie pierwszy pilot (siatka dyskretna) dla tego samego seedu i checkpointu, wyłącznie jako odniesienie.")
    for b, role in BLOCKS:
        for it in (98, 49):
            x = [r for r in rs if r["block"] == b and r["iteration"] == it]
            if not x:
                continue
            A("")
            A(f"#### {b}, checkpoint {it} — {role}")
            A("")
            A("| ziarno | PnL bez t136 (A) | PnL z t136 (B) | B−A | A vs FLAT | B vs FLAT | prowizje A / B | obrót A / B | zamknięcia A / B | "
              "odwrócenia A / B | pilot 1 (siatka): PnL A / B |")
            A("|---|---|---|---|---|---|---|---|---|---|---|")
            for r in x:
                o = [v1.get((v, r["seed"], b, it)) for v in ("A", "B")]
                A(f"| {r['seed']} | {f(r['A_pnl_usd'])} | {f(r['B_pnl_usd'])} | {f(r['B_minus_A_usd'])} | "
                  f"{f(r['A_vs_flat_usd'])} | {f(r['B_vs_flat_usd'])} | {u(r['A_fees_usd'], 2)} / {u(r['B_fees_usd'], 2)} | "
                  f"{u(r['A_turnover_usd'])} / {u(r['B_turnover_usd'])} | {r['A_closes']} / {r['B_closes']} | "
                  f"{r['A_reversals']} / {r['B_reversals']} | "
                  f"({f(o[0][0]) if o[0] else '—'} / {f(o[1][0]) if o[1] else '—'}) |")
    A("")
    A("#### Podsumowanie")
    A("")
    A("| blok | ckpt | pary | śr. B−A USD | mediana B−A | B > A | B > FLAT | A > FLAT | B > A i FLAT | śr. PnL A | śr. PnL B | śr. prowizje A / B |")
    A("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for s in sums:
        A(f"| {s['block']} | {s['iteration']} | {s['pairs']} | {f(s['mean_B_minus_A_usd'])} | {f(s['median_B_minus_A_usd'])} "
          f"| {s['B_beats_A']} | {s['B_beats_flat']} | {s['A_beats_flat']} | {s['B_beats_A_and_flat']} | "
          f"{f(s['mean_A_usd'])} | {f(s['mean_B_usd'])} | {u(s['mean_A_fees'], 2)} / {u(s['mean_B_fees'], 2)} |")
    A("")
    A("## Wybierane akcje i odrzuty")
    A("")
    A("Akcje deterministycznego replayu (moda), przed zaokrągleniem w silniku. Rozmiar = ułamek dostępnego rozmiaru "
      "zlecenia w decyzjach BUY / SELL (p10 / p50 / p90). Odległości SL / TP w bps przy SET (p10 / p50 / p90). Odrzuty "
      "zlecenia liczone przy statusie „odrzucone”; dźwignia, SL i TP osobno.")
    for b, _ in BLOCKS:
        for it in (98, 49):
            x = [r for r in rs if r["block"] == b and r["iteration"] == it]
            if not x:
                continue
            A("")
            A(f"#### {b}, checkpoint {it}")
            A("")
            A("| wersja/ziarno | decyzje BUY / SELL / CLOSE | rozmiar p10/p50/p90 | dźwignia (wybór) | SL SET: liczba, bps p10/p50/p90 "
              "| TP SET: liczba, bps p10/p50/p90 | odrzuty zlecenia | odrzuty dźwigni | odrzuty SL / TP |")
            A("|---|---|---|---|---|---|---|---|---|")
            for r in x:
                for v in ("A", "B"):
                    k = r[f"{v}_order_kind"]
                    A(f"| {v}/{r['seed']} | {k.get('BUY', 0):,} / {k.get('SELL', 0):,} / {k.get('CLOSE', 0):,} | "
                      f"{q(r[f'{v}_size'], n=3)} | {levs(r[f'{v}_lev_chosen'])} | {len(r[f'{v}_sl_bps']):,}, {q(r[f'{v}_sl_bps'], n=1)} | "
                      f"{len(r[f'{v}_tp_bps']):,}, {q(r[f'{v}_tp_bps'], n=1)} | {rej(r[f'{v}_order_rejects'])} | "
                      f"{rej(r[f'{v}_lev_rejects'])} | {rej(r[f'{v}_sl_rejects'])} / {rej(r[f'{v}_tp_rejects'])} |")
    if train:
        A("")
        A("#### Trening")
        A("")
        A("| wersja/ziarno | decyzje | czas s (z kontrolą) | decyzje/s (mediana) | VRAM GB | skaler | sha 87 kolumn |")
        A("|---|---|---|---|---|---|---|")
        for k, t in train.items():
            A(f"| {k} | {t['decisions']:,} | {t['wall_s']:.0f} | {t['steps_per_s']:,.0f} | {t['cuda_max_alloc_gb']:.2f} | "
              f"{t['scaler_sha']} | `{(t['table_extra_sha256'] or '')[:16]}` |")
    A("")
    A("## Podgląd replayu")
    A("")
    A("Serwer lokalny: `scripts\\run_rl_replay_view.ps1` → http://127.0.0.1:8765/ (wybór checkpointu, okresu i trybu "
      "startu: świeży rachunek 100 USDC od daty albo wycinek replayu całego segmentu z faktycznym saldem i pozycją). "
      "Gotowe replaye: " + ", ".join(f"`data/rl/runs/replay_view/{k}`" for k in replays) + "; otwarcie bezpośrednie: "
      "`http://127.0.0.1:8765/?replay=<katalog>`.")
    A("")
    A("## Ograniczenia")
    A("")
    A("- Trzy pary w bloku głównym: wynik pilota, nie test istotności.")
    A("- Luty i kwiecień leżą w treningu PPO i w wierszach treningowych t136: diagnostyka.")
    A("- Parametryzacja rozkładów (Beta, liniowy rozmiar, logarytmiczne odległości) i zasada masek BUY/SELL to wybory "
      "techniczne zapisane przed treningiem; nie były strojone.")
    A("- Wynik A wobec pierwszego pilota nie jest porównaniem kontrolowanym (inna sieć wyjściowa, inny rozkład akcji, ta "
      "sama inicjalizacja tylko w parze A/B).")
    return "\n".join(L) + "\n"
