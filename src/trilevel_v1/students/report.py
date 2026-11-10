"""Report of the simple-Student run: table of every planned variant, BASE+ - BASE, controls, references, monthly
stability, Pareto fronts with knees, figures. Writes reports/simple_students_v1_20261110.md,
reports/tables/simple_students_v1/*.csv|json and reports/figures/simple_students_v1/*.png. Interpretation text is
taken from reports/tables/simple_students_v1/notes.md when present (written after reading the results)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import polars as pl

from hlhist.io import atomic_write_json, atomic_write_text

from . import common as C
from . import pareto as PA

REPORT = C.ROOT / "reports" / "simple_students_v1_20261110.md"
TAB = C.ROOT / "reports" / "tables" / "simple_students_v1"
FIG = C.ROOT / "reports" / "figures" / "simple_students_v1"


def _f(x, nd=4):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "—"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    ax = abs(x)
    if ax != 0 and (ax >= 1e5 or ax < 1e-3):
        return f"{x:.3e}"
    return f"{x:.{nd}f}"


def _md(df: pl.DataFrame, cols=None, nd=4) -> str:
    cols = cols or df.columns
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df.select(cols).rows():
        out.append("| " + " | ".join(_f(v, nd) if isinstance(v, (float, int)) and not isinstance(v, bool)
                                     else ("—" if v is None else str(v)) for v in r) + " |")
    return "\n".join(out)


def collect(plan: dict, rd: Path) -> dict:
    refs, var = {}, {}
    for o in plan["oracles"]:
        f = rd / "reference" / f"{o}.json"
        refs[o] = json.loads(f.read_text()) if f.exists() else None
    ctl = json.loads((rd / "reference" / "controls.json").read_text()) if (rd / "reference" / "controls.json").exists() \
        else None
    for d in sorted((rd / "variants").glob("*")) if (rd / "variants").exists() else []:
        f = d / "result.json"
        if f.exists():
            r = json.loads(f.read_text())
            if r.get("run_id") == plan["run_id"]:
                var[r["variant_id"]] = r
    errs = {p.stem: json.loads(p.read_text()) for p in (rd / "errors").glob("*.json")} if (rd / "errors").exists() \
        else {}
    return {"refs": refs, "variants": var, "controls": ctl, "errors": errs}


def variant_table(plan, D) -> pl.DataFrame:
    rows = []
    for o, po in sorted(plan["oracles"].items()):
        if o == C.CONTROL:
            continue
        ref = D["refs"].get(o)
        X = ref["summary"]["net_return"] if ref else None
        for arm in C.ARMS:
            for mo in C.MODELS:
                vid = C.variant_id(o, arm, mo)
                r = D["variants"].get(vid)
                base = {"variant_id": vid, "oracle": o, "f": "unl" if po["f"] is None else po["f"],
                        "h_min": po["h_min"], "K_eval": po["K_eval"], "model": mo, "arm": arm, "X_oracle_return": X}
                if r is None:
                    st = "ERROR" if o in D["errors"] else "MISSING"
                    rows.append(dict(base, status=st))
                    continue
                S = r["summary"]
                rows.append(dict(base, status=r["status"], n_features=r["n_features"],
                                 n_market=r["n_market_features"], train_minutes=r["train"]["train_minutes"],
                                 eval_minutes=r["eval"]["minutes"], net_return=S["net_return"],
                                 equity_final=S["equity_final"], log_return=S["log_return"],
                                 price_pnl=S["price_pnl"], fees=S["fees"], funding=S["funding"],
                                 mdd=S["max_drawdown_close"], n_trades=S["n_trades"],
                                 turnover_x=S["turnover_x_equity0"], exposure=S["exposure_frac"],
                                 long_frac=S["long_frac"], short_frac=S["short_frac"],
                                 hold_median_min=S.get("hold_median_min"),
                                 months_positive=S["concentration"]["months_positive"],
                                 best_month_share=S["concentration"]["best_month_share_of_total_log"],
                                 tf_loss=r["teacher_forced"]["loss"], tf_loss0=r["teacher_forced"]["loss_zero_prediction"],
                                 tf_sign=r["teacher_forced"]["sign_agreement"],
                                 fit_s=r["fit_seconds"], replay_s=r["replay_seconds"], seconds=r["seconds"]))
    return pl.DataFrame(rows, infer_schema_length=None)


def diff_table(vt: pl.DataFrame) -> pl.DataFrame:
    ok = vt.filter(pl.col("status") == "COMPLETE")
    a = ok.filter(pl.col("arm") == "BASEPLUS").select("oracle", "model", pl.col("net_return").alias("ret_plus"),
                                                       pl.col("n_trades").alias("trades_plus"))
    b = ok.filter(pl.col("arm") == "BASE").select("oracle", "model", pl.col("net_return").alias("ret_base"),
                                                   pl.col("n_trades").alias("trades_base"))
    return a.join(b, on=["oracle", "model"], how="inner").with_columns(
        (pl.col("ret_plus") - pl.col("ret_base")).alias("plus_minus_base")).sort("oracle", "model")


def fronts(plan, vt: pl.DataFrame, cfg) -> dict:
    md = cfg["pareto"]["min_knee_distance"]
    ok = vt.filter(pl.col("status") == "COMPLETE")
    out = {}

    def one(sub: pl.DataFrame, label_col: str):
        ids = sub[label_col].to_list() + ["FLAT_f0"]
        X = sub["X_oracle_return"].to_list() + [0.0]
        Y = sub["net_return"].to_list() + [0.0]
        k = PA.knee(ids, X, Y, md)
        k["points"] = {i: [x, y] for i, x, y in zip(ids, X, Y)}
        k["flat_on_front"] = "FLAT_f0" in k["front"]
        k["dominated_by_flat"] = sorted(i for i, x, y in zip(ids, X, Y) if i != "FLAT_f0" and
                                        PA.dominates(0.0, 0.0, x, y))
        return k
    for arm in C.ARMS:
        for mo in C.MODELS:
            sub = ok.filter((pl.col("arm") == arm) & (pl.col("model") == mo))
            out[f"{arm}__{mo}"] = one(sub, "oracle")
    out["JOINT_all"] = one(ok, "variant_id")
    return out


def figures(plan, rd, vt, fr, D):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)
    files = []
    ok = vt.filter(pl.col("status") == "COMPLETE")
    for mo in C.MODELS:
        fig, ax = plt.subplots(figsize=(8, 5.5))
        for arm, mk, col in (("BASE", "o", "#9aa0a6"), ("BASEPLUS", "s", "#1f6feb")):
            s = ok.filter((pl.col("arm") == arm) & (pl.col("model") == mo))
            ax.scatter(s["X_oracle_return"], s["net_return"], marker=mk, c=col, s=28, label=arm, zorder=3)
            if arm == "BASEPLUS":
                for o, x, y in zip(s["oracle"], s["X_oracle_return"], s["net_return"]):
                    ax.annotate(o, (x, y), fontsize=6, xytext=(3, 2), textcoords="offset points")
        k = fr[f"BASEPLUS__{mo}"]
        pts = sorted((k["points"][i] for i in k["front"]), key=lambda p: p[0])
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "-", c="#1f6feb", lw=1, zorder=2, label="front BASE+")
        if k["knee"]:
            x, y = k["points"][k["knee"]]
            ax.scatter([x], [y], s=160, facecolors="none", edgecolors="#d1242f", lw=1.5, zorder=4, label="knee")
        ax.scatter([0], [0], marker="*", c="k", s=90, zorder=4, label="FLAT / f0")
        ax.set_xscale("symlog", linthresh=1.0)
        ax.axhline(0, c="k", lw=0.5)
        ax.set_xlabel("X: net return of the period Oracle (symlog)")
        ax.set_ylabel("Y: net return of the standalone Student")
        ax.set_title(f"Pareto {mo}: BASE+ front ({k['status']})", fontsize=10)
        ax.legend(fontsize=7)
        fn = FIG / f"pareto_{mo}.png"
        fig.tight_layout()
        fig.savefig(fn, dpi=130)
        plt.close(fig)
        files.append(fn)
        # equity curves of BASE+ for this model
        fig, ax = plt.subplots(figsize=(9, 5))
        for o in sorted(plan["oracles"]):
            vid = C.variant_id(o, "BASEPLUS", mo)
            f = rd / "variants" / vid / "equity.parquet"
            if not f.exists():
                continue
            e = pl.read_parquet(f, columns=["t_ns", "equity"]).gather_every(60)
            ax.plot(e["t_ns"].cast(pl.Datetime("ns")), e["equity"], lw=0.7)
        for name, c in (("HOLD_LONG", "k"), ("HOLD_SHORT", "#d1242f")):
            f = rd / "reference" / f"control_{name}_equity.parquet"
            if f.exists():
                e = pl.read_parquet(f, columns=["t_ns", "equity"]).gather_every(60)
                ax.plot(e["t_ns"].cast(pl.Datetime("ns")), e["equity"], c=c, lw=1.4, ls="--", label=name)
        ax.axhline(10_000, c="k", lw=0.5)
        ax.set_ylabel("equity USDC (mark at close)")
        ax.set_title(f"Students {mo} on BASE+, 24 Oracles, 2026-08-01 .. 2026-11-03", fontsize=10)
        ax.legend(fontsize=7)
        fn = FIG / f"equity_{mo}_baseplus.png"
        fig.tight_layout()
        fig.savefig(fn, dpi=130)
        plt.close(fig)
        files.append(fn)
    return files


def build(cfg, plan, rd) -> Path:
    TAB.mkdir(parents=True, exist_ok=True)
    D = collect(plan, rd)
    vt = variant_table(plan, D)
    vt.write_csv(TAB / "variants.csv")
    dt = diff_table(vt)
    dt.write_csv(TAB / "baseplus_minus_base.csv")
    fr = fronts(plan, vt, cfg)
    atomic_write_json(fr, TAB / "pareto.json")
    # references and controls
    rrows = []
    for o, r in sorted(D["refs"].items()):
        if r is None:
            rrows.append({"oracle": o, "status": "MISSING"})
            continue
        S = r["summary"]
        rrows.append({"oracle": o, "f": "unl" if r["f"] is None else r["f"], "h_min": r["h_min"],
                      "K_eval": r["K_eval"], "status": r["status"], "log_opt": r["log_opt"],
                      "net_return": S["net_return"], "n_trades": r["n_trades"], "fees": S["fees"],
                      "funding": S["funding"], "exposure": S["exposure_frac"], "replay_ok": r["replay_consistent"],
                      "constraints_ok": r["constraints_ok"], "solve_s": r["solve_seconds"]})
    rt = pl.DataFrame(rrows, infer_schema_length=None)
    rt.write_csv(TAB / "references.csv")
    crow = []
    for name, c in (D["controls"] or {"controls": {}})["controls"].items():
        S = c["summary"]
        crow.append({"control": name, "net_return": S["net_return"], "equity_final": S["equity_final"],
                     "price_pnl": S["price_pnl"], "fees": S["fees"], "funding": S["funding"],
                     "mdd": S["max_drawdown_close"], "n_trades": S["n_trades"]})
    ct = pl.DataFrame(crow)
    # monthly table of every variant
    mrows = []
    for vid, r in sorted(D["variants"].items()):
        for m_ in r["summary"].get("months", []):
            mrows.append({"variant_id": vid, "month": m_["month"], "return": m_["return"],
                          "equity_end": m_["equity_end"]})
    mt = pl.DataFrame(mrows, infer_schema_length=None)
    if mt.height:
        mt.write_csv(TAB / "monthly.csv")
    figs = figures(plan, rd, vt, fr, D)
    f0 = D["variants"].get(C.variant_id(C.CONTROL, "BASE", "none"))
    notes = (TAB / "notes.md").read_text(encoding="utf-8") if (TAB / "notes.md").exists() else \
        "_(interpretacja dopisywana po przeczytaniu wyników)_"
    done = vt.filter(pl.col("status") == "COMPLETE").height
    status_counts = vt.group_by("status").len().sort("status")
    lines = [f"# Prości Studenci v1 — backtest i pierwszy front Pareto (run `{plan['run_id']}`)", "",
             "Instrukcja `TRILEVELOPTTRADER_PROSCI_STUDENCI_PARETO_20261110.md`; kontrakt "
             "[docs/simple_students_contract.md](../docs/simple_students_contract.md); config "
             "[configs/simple_students_v1.json](../configs/simple_students_v1.json); tabele "
             "`reports/tables/simple_students_v1/`; wykresy `reports/figures/simple_students_v1/`.", "",
             "**Status okresu 2026-08-01 … 2026-11-03:** użyty za zgodą użytkownika do porównania prostych Studentów "
             "(`holdout_use.status = USED_FOR_SIMPLE_STUDENT_COMPARISON`). Późniejszy test końcowy na tych danych jest "
             "dozwolony, ale **nie jest niezależny** ani „nigdy nieoglądany”.", "",
             "## 1. Zakres", "",
             f"- Rozgrzewka (tylko generatory/BASE): `{plan['data']['grid_start']}` … `{plan['data']['train_start']}` "
             f"(wiersze 0 … {plan['data']['train_rows'][0]}, 30 dni).",
             f"- Trening: `{plan['data']['train_start']}` … `{plan['data']['train_end_exclusive']}` (wiersze "
             f"{plan['data']['train_rows'][0]} … {plan['data']['train_rows'][1]}), targety partycji `calibration`.",
             f"- Ocena: `{plan['data']['eval_start']}` … `{plan['data']['eval_end_exclusive']}` "
             f"({plan['data']['eval_minutes']} minut, {plan['data']['eval_days']} dni, ostatnia minuta "
             f"`{plan['data']['last_eval_minute']}`), start FLAT 10 000 USDC, K_eval = floor(f·{plan['data']['eval_days']}).",
             f"- Kampania cech `{cfg['inputs']['feature_campaign_id']}`; plan zamrożony przed oceną "
             f"(`plan.json`, code hash `{plan['code_hash']}`, LightGBM {plan['lightgbm']}).", "",
             "## 2. Ukończenie", "",
             f"Zaplanowane warianty: {plan['variants_planned']} (24 Oracle'e × 3 modele × 2 ramiona); ukończone "
             f"`COMPLETE`: **{done}**. Wszystkie 24 Oracle'e mają ≥ 1 przyjęty generator, więc żadne ramię BASE+ nie "
             "jest identyczne z BASE (brak współdzielonych wariantów).", "",
             _md(status_counts), "",
             f"Kontrola f0: {('status ' + f0['status'] + ', transakcji ' + str(f0['summary']['n_trades']) + ', equity ' + _f(f0['summary']['equity_final'], 2) + ', legalnych akcji poza KEEP w ocenie: ' + str(f0['legal_non_keep_minutes_eval']) + ', minut treningowych: ' + str(f0['train']['train_minutes'])) if f0 else 'brak'}.",
             "", "## 3. Kontrole ekonomiczne i referencje Oracle'a (X)", "", _md(ct, nd=4) if ct.height else "brak", "",
             _md(rt, nd=4), "",
             "## 4. Wyniki wszystkich wariantów", "",
             "Zwrot netto = equity_final / 10 000 − 1 (po prowizjach i fundingu, z terminalnym zamknięciem); MDD na "
             "close; obrót w krotnościach 10 000 USDC; `tf_loss` = strata teacher-forced na stanach nauczyciela "
             "(diagnostyka in-sample, `tf_loss0` = przewidywanie 0).", "",
             _md(vt.sort("oracle", "arm", "model"), ["oracle", "K_eval", "h_min", "model", "arm", "status",
                                                      "n_features", "net_return", "equity_final", "price_pnl", "fees",
                                                      "funding", "mdd", "n_trades", "turnover_x", "exposure",
                                                      "months_positive", "tf_loss", "tf_loss0", "seconds"]), "",
             "## 5. BASE+ minus BASE (ten sam Oracle i model)", "",
             _md(dt), "",
             "Podsumowanie per model: " + "; ".join(
                 f"{mo}: BASE+ > BASE w {int((dt.filter(pl.col('model') == mo)['plus_minus_base'] > 0).sum())}/"
                 f"{dt.filter(pl.col('model') == mo).height}, mediana różnicy "
                 f"{_f(dt.filter(pl.col('model') == mo)['plus_minus_base'].median())}" for mo in C.MODELS
                 if dt.filter(pl.col('model') == mo).height) + ".", "",
             "## 6. Fronty Pareto (X = zwrot Oracle'a okresu, Y = zwrot Studenta; punkt FLAT/f0 = (0, 0))", "",
             f"Reguła kolana zamrożona w configu: min-max osi na punktach frontu, odległość od odcinka max-X ↔ max-Y, "
             f"próg {cfg['pareto']['min_knee_distance']}; < 3 różne punkty / zerowy zakres → brak kolana.", ""]
    for key, k in fr.items():
        pts = ", ".join(f"{i} ({_f(k['points'][i][0], 3)}, {_f(k['points'][i][1], 4)})" for i in k["front"])
        lines.append(f"- **{key}**: front = {pts}; kolano: {k['knee'] or '—'} ({k['status']}); FLAT na froncie: "
                     f"{k['flat_on_front']}; zdominowane przez FLAT: {len(k['dominated_by_flat'])}")
    lines += ["", *[f"![{p.stem}](figures/simple_students_v1/{p.name})" for p in figs], "",
              "## 7. Stabilność miesięczna (jeden ciągły rachunek)", "",
              "Pełna tabela: `reports/tables/simple_students_v1/monthly.csv`. Kolumna `months_positive` w §4 = liczba "
              "miesięcy z dodatnim wynikiem (sierpień, wrzesień, październik, 1–2 listopada).", "",
              "## 8. Interpretacja", "", notes, ""]
    atomic_write_text("\n".join(lines), REPORT)
    return REPORT
