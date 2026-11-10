"""Report of the Students v2 MTM pilot (reports/simple_students_v2_pilot_20261110.md). PnL first: the first table is
the holdout result of the pilot variants; hand-written answers are taken from
reports/simple_students_v2_pilot_answers.md (if present) and inserted after it."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import common as C
from . import v2common as V

REPORT = C.ROOT / "reports" / "simple_students_v2_pilot_20261110.md"
ANSWERS = C.ROOT / "reports" / "simple_students_v2_pilot_answers.md"
CSV_A = C.ROOT / "reports" / "tables" / "simple_students_v2_stage_a.csv"


def _j(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def _row(name, S, extra=""):
    op = S.get("open_position")
    ops = "—" if not op else f"{'LONG' if op['side'] > 0 else 'SHORT'} {op['qty']:.5f} BTC, niezreal. {op['unrealized']:+,.0f}"
    pnl = S["equity_final"] - S["equity0"]
    return (f"| {name} | {pnl:+,.0f} | {100 * S['net_return']:+.2f}% | {S['equity_final']:,.0f} | "
            f"{100 * S['max_drawdown_close']:.1f}% | {S['fees']:,.0f} | {S['funding']:+,.0f} | "
            f"{S.get('n_openings', S['n_trades'])} | {S.get('n_closes', '?')} | {ops} |{extra}")


HDR = ("| wariant | PnL netto USDC | PnL % | kapitał końcowy | MDD | opłaty | funding | otwarcia | rzecz. zamknięcia | "
       "pozycja otwarta na T |")
SEP = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"


def build(cfg: dict) -> str:
    rd = V.run_dir(cfg)
    A = rd / "A"
    B = rd / "B"
    L = []
    stB = _j(B / "status_B.json") or {}
    stC = _j(rd / "C" / "status_C.json") or {}
    stA = _j(A / "status_A.json") or {}
    ctr = (_j(A / "controls" / "controls.json") or {}).get("controls", {})
    L.append("# Studenci v2 — wycena MTM otwartych pozycji i ograniczony pilot uczenia (2026-11-10)\n")
    L.append(f"Run `{V.run_id(cfg)}` (`data/results/students/v2/{V.run_id(cfg)}/`, poza gitem). Config "
             "[`configs/simple_students_v2_pilot.json`](../configs/simple_students_v2_pilot.json), kontrakt "
             "[`docs/simple_students_v2_contract.md`](../docs/simple_students_v2_contract.md). Semantyka końca: "
             "**`mtm_v2`** — brak zamknięcia z powodu końca okresu; otwarta pozycja wyceniona na close[L]. "
             "Okres oceny 2026-08-01 … 2026-11-03 (94 dni) był już oglądany (v1, zgoda użytkownika) — wynik nie jest "
             "niezależnym testem.\n")
    # ---- first table: PnL of the pilot (B) ----
    L.append("## 1. PnL na okresie oceny — pilot (3 Oracle'e, BASE+, MTM)\n")
    L.append(HDR)
    L.append(SEP)
    tdir = B / "teacher"
    for o in cfg["stage_b"]["oracles"]:
        la = _j(A / "variants" / f"{o}__BASEPLUS__lgbm15" / "result.json")
        if la:
            L.append(_row(f"{o} legacy LGBM-15 (A, stary trening)", la["summary"]))
        for v, nm in (("l2_mtm", "L2 na targetach MTM"), ("pi0", "pi0 (wybór akcji, teacher-only)"),
                      ("pi1", "pi1"), ("pi2", "pi2")):
            r = _j(B / "variants" / f"{o}__BASEPLUS__{v}" / "result.json") or \
                _j(rd / "C" / "variants" / f"{o}__BASEPLUS__{v}" / "result.json")
            if r and "summary" in r:
                L.append(_row(f"{o} {nm}", r["summary"]))
            elif v in ("l2_mtm", "pi0"):
                L.append(f"| {o} {nm} | {stB.get('oracles', {}).get(o, {}).get('status', 'nie policzono')} | | | | | | | | |")
        x = _j(tdir / f"ref_eval_{o}.json")
        if x:
            s = x["summary"]
            s = dict(s, open_position=None, n_openings=x["n_trades"])
            L.append(_row(f"{o} referencja X MTM (hindsight)", s))
    for nm in ("FLAT", "HOLD_LONG", "HOLD_SHORT"):
        if nm in ctr:
            L.append(_row(f"kontrola {nm}", ctr[nm]["summary"]))
    L.append("")
    if ANSWERS.exists():
        L.append(ANSWERS.read_text(encoding="utf-8").strip() + "\n")
    # ---- pairs and C ----
    L.append("## 2. Pary pi0 − L2 i reguła C\n")
    d = stB.get("pi0_minus_l2_pnl")
    L.append(f"- Status B: **{stB.get('status', 'NOT_STARTED')}**; nauczyciel: {stB.get('teacher_status')}.")
    L.append(f"- Różnice PnL(pi0) − PnL(L2) [USDC]: {[round(x, 2) for x in d] if d else d}; mediana "
             f"{stB.get('median_pi0_minus_l2')}.")
    L.append(f"- Decyzja C (reguła zamrożona przed wynikami): **{stB.get('c_decision')}**; status C: "
             f"**{stC.get('status')}**.\n")
    # ---- monthly ----
    L.append("## 3. Wyniki miesięczne (jedno ciągłe konto na wariant, MTM)\n")
    L.append("| wariant | " + " | ".join(["2026-08", "2026-09", "2026-10", "2026-11"]) + " |")
    L.append("|---|---:|---:|---:|---:|")
    for o in cfg["stage_b"]["oracles"]:
        for v in ("l2_mtm", "pi0"):
            r = _j(B / "variants" / f"{o}__BASEPLUS__{v}" / "result.json")
            if r and "summary" in r:
                ms = {m["month"]: m["equity_end"] - m["equity_start"] for m in r["summary"]["months"]}
                L.append(f"| {o} {v} | " + " | ".join(f"{ms.get(k, float('nan')):+,.0f}" for k in
                                                       ("2026-08", "2026-09", "2026-10", "2026-11")) + " |")
    L.append("")
    # ---- teacher cost ----
    L.append("## 4. Koszt nauczyciela B (limit 2 h / 32 GB, zegar kumulowany)\n")
    bud = _j(tdir / "budget.json") or {}
    L.append(f"- Czas ścienny: {bud.get('spent_seconds', 0):.0f} s z {bud.get('limit_seconds')} s; szczyt RAM drzewa "
             f"procesów {bud.get('peak_tree_rss_gb', 0):.1f} GB; status {bud.get('status')}"
             f"{'; powód ' + bud['limit_reason'] if bud.get('limit_reason') else ''}.")
    L.append("\n| Oracle | K_cal | h_min | ref. kalibracji [s] | X eval [s] | zapytania | statusy | wiersze kompletne | "
             "czas targetów [s] | szczyt RAM workera |")
    L.append("|---|---:|---:|---:|---:|---:|---|---:|---:|---:|")
    for o in cfg["stage_b"]["oracles"]:
        rc = _j(tdir / f"ref_calibration_{o}.json") or {}
        re_ = _j(tdir / f"ref_eval_{o}.json") or {}
        p = _j(tdir / f"partition_{o}.json")
        ck = tdir / "_ckpt" / o
        if p:
            L.append(f"| {o} | {p['K_calibration']} | {p['h_min']} | {rc.get('seconds', 0):.0f} | "
                     f"{re_.get('seconds', 0):.0f} | {p['queries']} | {p['query_status']} | {p['rows_complete']}/"
                     f"{p['rows']} | {p['seconds_total']:.0f} | {p['peak_rss_gb_worker']:.1f} GB |")
        else:
            nck = len(list(ck.glob("chunk_*.npy"))) if ck.exists() else 0
            gp = _j(tdir / f"gaps_{o}.json")
            gtxt = (f"pierwszy przebieg {gp['first_pass_status']}; ponowienie {gp['failed_first_pass']} zapytań przerwane "
                    f"limitem; dotknięte wiersze {gp['failed_rows_unique']} ({100 * gp['rows_affected_share']:.3f}%), "
                    f"decyle okresu {gp['failed_by_period_decile']}, akcje {gp['failed_by_action']}") if gp else ""
            L.append(f"| {o} | | | {rc['seconds']:.0f} | {re_['seconds']:.0f} | {gp['queries'] if gp else ''} | "
                     f"**PARTIAL_BUDGET_LIMIT** (checkpointy: {nck} porcji); {gtxt} | — | | |")
    L.append("")
    # ---- B diagnostics ----
    L.append("## 5. Diagnostyka B (nie zastępuje PnL)\n")
    L.append("| wariant | wiersze treningu | loss/agreement (in-sample) | decyzje w ocenie | kontrola predykcji |")
    L.append("|---|---:|---|---|---|")
    for o in cfg["stage_b"]["oracles"]:
        for v in ("l2_mtm", "pi0"):
            r = _j(B / "variants" / f"{o}__BASEPLUS__{v}" / "result.json")
            if not r or "summary" not in r:
                continue
            if v == "l2_mtm":
                diag, rows = f"L2 loss {r['teacher_forced_loss']:.3e}", r["train_minutes"]
            else:
                t = r["train"]
                diag = (f"zgodność argmax z nauczycielem {t['argmax_agreement_with_teacher']:.3f}, śr. żal "
                        f"{t['mean_regret_log_in_sample']:.2e}, wybory {t['chosen_hist']}")
                rows = t["train_rows_complete"]
            L.append(f"| {o} {v} | {rows} | {diag} | {r['decisions']['actions']} | "
                     f"{'OK' if r['prediction_check'].get('ok') else 'FAIL'} |")
    L.append("")
    # ---- A ----
    L.append("## 6. Etap A — 144 zapisane modele v1 ponownie wycenione MTM (`legacy_model_revalued_mtm`)\n")
    L.append(f"Status A: **{stA.get('status')}** ({stA.get('complete')}/{stA.get('variants')} kompletnych). Modele "
             "uczone na starych targetach (close_v1), bez refitu; ocena z nową legalnością i wyceną. Pełna tabela: "
             f"[`reports/tables/{CSV_A.name}`](tables/{CSV_A.name}).\n")
    rows = []
    for f in sorted((A / "variants").glob("*/result.json")):
        r = json.loads(f.read_text())
        S = r["summary"]
        pv = r.get("paired_vs_v1", {})
        op = S.get("open_position")
        rows.append({"variant_id": r["variant_id"], "oracle": r["oracle"], "arm": r.get("arm", ""),
                     "model": r.get("model", ""), "status": r["status"], "pnl_mtm": S["equity_final"] - 1e4,
                     "return_mtm": S["net_return"], "pnl_v1": pv.get("equity_final_v1", 1e4) - 1e4,
                     "diff_mtm_minus_v1": pv.get("pnl_diff_mtm_minus_v1", 0.0), "mdd": S["max_drawdown_close"],
                     "fees": S["fees"], "funding": S["funding"], "openings": S.get("n_openings"),
                     "real_closes": S.get("n_closes"), "open_at_T": op is not None,
                     "unrealized": op["unrealized"] if op else 0.0,
                     "saved_fictitious_fee": pv.get("saved_fictitious_exit_fee", 0.0),
                     "first_divergence_min_before_end": r.get("compare_v1_decisions", {}).get(
                         "minutes_before_end_at_divergence")})
    if rows:
        import polars as pl
        df = pl.DataFrame(rows)
        CSV_A.parent.mkdir(parents=True, exist_ok=True)
        df.write_csv(CSV_A)
        m = df.filter(pl.col("model") != "")
        L.append(f"- Wariantów z modelem: {m.height}; zmiana PnL MTM − v1: mediana "
                 f"{m['diff_mtm_minus_v1'].median():+.2f} USDC, min {m['diff_mtm_minus_v1'].min():+.2f}, max "
                 f"{m['diff_mtm_minus_v1'].max():+.2f}; pozycja otwarta na T w {int(m['open_at_T'].sum())} "
                 f"wariantach; suma zaoszczędzonych fikcyjnych opłat {m['saved_fictitious_fee'].sum():,.0f} USDC; "
                 f"decyzje różne od v1 w {int((m['first_divergence_min_before_end'] > 0).sum())} wariantach "
                 f"(zawsze tylko przy końcu okresu).")
        L.append(f"- Pokonuje HOLD_LONG MTM ({ctr.get('HOLD_LONG', {}).get('summary', {}).get('equity_final', 0) - 1e4:+,.0f}"
                 f" USDC): {int((m['pnl_mtm'] > ctr.get('HOLD_LONG', {}).get('summary', {}).get('equity_final', 1e4) - 1e4).sum())}"
                 f" / {m.height}.\n")
        L.append("| wariant | PnL MTM | PnL v1 | Δ | otwarcia | rzecz. zamknięcia | otwarta na T | niezreal. | "
                 "zaoszcz. opłata |")
        L.append("|---|---:|---:|---:|---:|---:|---|---:|---:|")
        for r in rows:
            L.append(f"| {r['variant_id']} | {r['pnl_mtm']:+,.0f} | {r['pnl_v1']:+,.0f} | {r['diff_mtm_minus_v1']:+,.1f} | "
                     f"{r['openings']} | {r['real_closes']} | {'tak' if r['open_at_T'] else 'nie'} | "
                     f"{r['unrealized']:+,.0f} | {r['saved_fictitious_fee']:,.1f} |")
        L.append("")
    L.append("## 7. Kontrole i zakres\n")
    L.append("- Kontrole FLAT / HOLD_LONG / HOLD_SHORT w tej samej księgowości MTM (wejście na pierwszym wykonalnym "
             "open, bez wyjścia). Stare X całej rodziny i stare kolana Pareto pozostają historyczne; nowe X MTM tylko dla "
             "trzech Oracle'i pilota, bez łączenia ze starym frontem. Trzy Oracle'e nie są frontem Pareto rodziny.")
    L.append("- Cechy kampanii `d511f4fafd7e` świadomie zamrożone mimo zmiany nauczyciela (pilot na zastanych cechach).")
    REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")
    return str(REPORT)


def teacher_gaps(cfg: dict, o: str) -> dict | None:
    """Distribution of the missing / failed teacher queries of an incomplete partition, from the saved chunk
    checkpoints only (no new Oracle computation): the query set is rebuilt from the stored calibration reference."""
    import polars as pl
    from .. import oracle_action_targets as oat
    from .. import oracle_bnb as bb
    from ..market import load_frozen
    from .teacher import _trades_of, calibration_grid, oracle_meta, tdir
    td = tdir(cfg)
    ck = td / "_ckpt" / o
    fr = td / f"ref_calibration_{o}.parquet"
    if not ck.exists() or not fr.exists():
        return None
    meta = oracle_meta(cfg)[o]
    _, hz, g = calibration_grid(load_frozen())
    tr = _trades_of(pl.read_parquet(fr))
    st = oat.reference_states(g, tr)
    rs, ca = oat.legality(g, st, meta["K_calibration"], meta["h_eff"])
    Q = oat.build_queries(g, st, rs, ca, meta["K_calibration"])
    n = len(Q["row"])
    CH = cfg["stage_b"]["teacher"]["search"]["chunk_queries"]
    status = np.full(n, -1.0)
    for c0 in range(0, n, CH):
        f = ck / f"chunk_{c0 // CH:05d}.npy"
        if f.exists():
            status[c0:min(n, c0 + CH)] = np.load(f)[:, 2]
    miss = status == -1
    bad = (status != bb.OK) & (status != bb.GREEDY_FALLBACK) & ~miss
    rows_bad = Q["row"][bad]
    frac = rows_bad / g.n
    out = {"oracle": o, "queries": int(n), "not_computed": int(miss.sum()),
           "first_pass_status": {bb.STATUS_NAMES.get(int(k), str(k)): int((status == k).sum())
                                 for k in np.unique(status[~miss])},
           "failed_first_pass": int(bad.sum()), "failed_rows_unique": int(len(np.unique(rows_bad))),
           "failed_by_action": {oat.ACTIONS[a]: int((Q["action"][bad] == a).sum()) for a in range(4)},
           "failed_by_period_decile": np.histogram(frac, bins=10, range=(0, 1))[0].tolist(),
           "rows_affected_share": float(len(np.unique(rows_bad)) / g.n),
           "note": "first-pass statuses from the chunk checkpoints; the retry with max_live 32768 of these queries "
                   "was cut by the budget (no value, never 0); rows with a failed legal action are incomplete"}
    from hlhist.io import atomic_write_json
    atomic_write_json(out, td / f"gaps_{o}.json")
    return out
