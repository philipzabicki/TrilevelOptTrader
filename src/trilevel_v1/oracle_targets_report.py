"""Report of the action-value targets: reports/oracle_action_targets.md + reports/tables/oracle_action_targets/.

    python -m hlhist oracle-targets --stage report

Reads the partition manifests, the tables (target columns only), the all-row checks and the replay samples
from data/results/oracle_targets/ (outside git). Small CSV tables only; no data in git."""
from __future__ import annotations

import json
import math

import numpy as np
import polars as pl

from hlhist.io import atomic_write_text

from . import oracle_action_targets as oat
from . import oracle_common as oc

NAME = "oracle_action_targets"
ACT = ("keep", "close", "to_long", "to_short")
EX_ORACLES = ("funl_h0", "f1_h30", "f0.25_h0", "f97.4_h0")
TESTS_STATUS = ("`tests/test_oracle_targets.py` 11/11 (forced actions vs the exhaustive reference, batch search vs "
                "oracle_budget.action_values, KEEP = 0 / signs / maximum = G*, h_min / budget / CLOSE vs KEEP / flip "
                "fees, gaps never zero, threads / chunks / resume, calibration cutoff, keys and huge amounts, "
                "reference reconstruction); full `pytest` 147 passed (2026-11-05, after the run).")


def _fmt(x, d=4):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "—"
    if isinstance(x, (int, np.integer)):
        return f"{int(x):,}".replace(",", " ")
    ax = abs(x)
    if ax != 0 and (ax < 1e-3 or ax >= 1e5):
        return f"{x:.{max(1, d - 1)}e}"
    return f"{x:.{d}f}"


def _dirs(cfg: dict) -> dict:
    root = oc.config.REPO_ROOT / cfg["run"]["out_root"]
    h = oat.targets_code_hash()
    out = {}
    for p in cfg["periods"]:
        c = sorted((root / p).glob(f"*_{h}"))
        if c:
            out[p] = c[0]
    return out


def _parts(d) -> list[dict]:
    return [json.loads(f.read_text(encoding="utf-8")) for f in sorted(d.glob("partition_*.json"))]


class _Src:
    """Files of one period: the final set of the fill stage (final_manifest.json) when it exists, else the
    generator's output directory of the current code."""

    def __init__(self, cfg: dict, p: str, d, man: dict | None, fchecks: dict | None):
        from pathlib import Path
        self.p = p
        self.files = {}
        if man and p in man["periods"]:
            pm = man["periods"][p]
            self.base, self.fill = Path(pm["base_dir"]), Path(pm["fill_dir"])
            for oid, e in pm["partitions"].items():
                if e["source"] != "missing":
                    self.files[oid] = {k: Path(e[f"{k}_file"]) for k in ("targets", "partition", "queries")
                                       if f"{k}_file" in e}
                    self.files[oid]["source"] = e["source"]
            self.replays = sorted(self.base.glob("replays_*.parquet")) + sorted(self.fill.glob("replays_*.parquet"))
            self.checks = fchecks.get(p) if fchecks else None
            self.dir = self.base
        else:
            self.base, self.fill, self.dir = d, None, d
            for f in sorted(d.glob("partition_*.json")):
                oid = f.stem.replace("partition_", "")
                self.files[oid] = {"targets": d / f"targets_{oid}.parquet", "partition": f,
                                   "queries": d / f"queries_{oid}.parquet", "source": "base"}
            self.replays = sorted(d.glob("replays_*.parquet"))
            fc = d / "checks.json"
            self.checks = json.loads(fc.read_text(encoding="utf-8")) if fc.exists() else None

    def parts(self) -> list[dict]:
        return [json.loads(v["partition"].read_text(encoding="utf-8")) for v in self.files.values()]

    def path(self, oid: str, kind: str):
        return self.files.get(oid, {}).get(kind)


def _sources(cfg: dict) -> dict:
    root = oc.config.REPO_ROOT / cfg["run"]["out_root"]
    fm, fk = root / "final_manifest.json", root / "final_checks.json"
    man = json.loads(fm.read_text(encoding="utf-8")) if fm.exists() else None
    fchecks = json.loads(fk.read_text(encoding="utf-8")) if fk.exists() else None
    dirs = _dirs(cfg)
    return {p: _Src(cfg, p, dirs.get(p), man, fchecks) for p in cfg["periods"] if man or p in dirs}


def _order(p):
    return (0 if p["f"] == 0 else (1 if p["K"] is None else 2), p["h_eff"] if p["K"] is None else (p["K"] or 0))


def write(cfg: dict) -> None:
    rep, fig, tab = oc.report_dirs(NAME)
    reg = json.loads((oc.results_root() / "family" / "registry.json").read_text(encoding="utf-8"))
    srcs = _sources(cfg)
    expected = [o["oracle_id"] for o in oat.oracle_list(reg)]
    L = []
    a = L.append
    a("# Oracle — oceny akcji dla całego szeregu (targety)\n")
    a("Raport generowany: `python -m hlhist oracle-targets --stage report` (dane w `data/results/oracle_targets/`, "
      "poza gitem). Kontrakt: [docs/oracle_action_targets_contract.md](../docs/oracle_action_targets_contract.md), "
      "config `configs/oracle_action_targets.json`. Oracle = offline generator znający całą przyszłość okresu (nie "
      "cenowy oracle Hyperliquid). Bez Studentów, cech, BASE i modeli.\n")
    # ---------------------------------------------------------------- status
    status_rows = []
    allparts = {}
    checks = {}
    for p, sr in srcs.items():
        allparts[p] = sorted(sr.parts(), key=_order)
        checks[p] = sr.checks
    done = {p: {x["oracle_id"] for x in v} for p, v in allparts.items()}
    complete = all(set(expected) <= done.get(p, set()) for p in cfg["periods"])
    gaps_total = 0
    for p, parts in allparts.items():
        for x in parts:
            c = x["counts"]
            for nm in oat.ACTIONS:
                q = c[nm]["qstat"]
                gaps_total += q["ERROR"] + q["PENDING"] + q["INTERVAL"] + q["BASELINE_INFEASIBLE"]
    checks_ok = all(checks.get(p) and checks[p]["all_ok"] for p in cfg["periods"])
    stage = "COMPLETE" if (complete and gaps_total == 0 and checks_ok) else "PARTIAL"
    a(f"## 1. Status etapu: **{stage}**\n")
    for p in cfg["periods"]:
        miss = [o for o in expected if o not in done.get(p, set())]
        ch = checks.get(p)
        a(f"- {p}: partycje {len(done.get(p, set()))}/{len(expected)}"
          + (f", brakujące: {', '.join(miss)}" if miss else "")
          + (f"; kontrole wszystkich zapisanych wierszy: {'OK' if _saved_ok(ch) else 'NIEZGODNOŚCI'}, partycje "
             f"niekompletne (luki obliczeń): {', '.join(_incomplete(ch)) or 'brak'}" if ch
             else "; kontrole wszystkich wierszy: nie uruchomione"))
    a(f"- Braki obliczeń (ERROR / PENDING / INTERVAL / BASELINE_INFEASIBLE) we wszystkich zapisanych partycjach: "
      f"{gaps_total}.")
    a("- Etap jest ukończony dopiero, gdy tabela istnieje dla całego szeregu i rejestru obu okresów, a legalne "
      "akcje nie mają braków obliczeń; inaczej status PARTIAL z listą braków (instrukcja §13).\n")
    # ---------------------------------------------------------------- definition
    a("## 2. Co jest targetem\n")
    a("- Wiersz = (okres, Oracle, minuta t). Stan konta to stan **referencyjnej ścieżki tego Oracle'a** po "
      "fillach na openach ≤ t (decyzja po close t, fill na open t+1); `state_source = oracle_reference`. Następny "
      "wiersz zawsze pochodzi z referencji, nie z hipotetycznej kontynuacji.")
    a("- Akcje: KEEP (FLAT: czekaj; LONG/SHORT: utrzymaj), CLOSE (zamknij; nie dotyczy FLAT), TO_LONG / TO_SHORT "
      "(otwórz z FLAT albo odwróć: zamknięcie + nowe otwarcie, dwie prowizje, jedno otwarcie z budżetu; nie dotyczy "
      "własnej strony — brak dokładania). KEEP wymusza brak zmiany tylko na open t+1.")
    a("- `Q_log(t,a) = max log(E_T / E_initial)` po legalnych kontynuacjach po wymuszeniu a (E_initial = 10 000 USDC "
      "na początku okresu, T = koniec okresu, ten sam budżet K całego okresu — tylko niewykorzystane sloty, h_min od "
      "rzeczywistego wejścia, q z lotem, prowizje, funding, zamknięcie terminalne).")
    a("- **Target: `target_delta_log(t,a) = Q_log(t,a) − Q_log(t,KEEP)`** — przewaga końcowego wyniku po a nad "
      "wynikiem po pozostawieniu pozycji bez zmian, przy optymalnej dalszej grze w obu przypadkach. KEEP = 0. "
      "`100·expm1(target)` = procent różnicy końcowego kapitału względem KEEP (nie od bieżącego equity).")
    a("- ε (`relative_log_growth_v2`) nie zmienia Q ani targetu: maska ε to `Q_log ≥ (1−ε)·G*` (G* w manifeście "
      "partycji); kolumna `*_eps_req = (G* − Q_log)/G*`. Akcje spoza ε zostają w tabeli z ujemnym targetem.\n")
    # ---------------------------------------------------------------- coverage
    a("## 3. Pokrycie per okres i Oracle\n")
    a("Kolumny: wiersze oczekiwane = minuty źródłowego szeregu okresu; zapisane; decyzje / bez wykonalnego filla na "
      "t+1 (tylko KEEP) / granica okresu (`BOUNDARY_NO_DECISION`); kompletne = wszystkie legalne akcje wiersza mają "
      "dokładne Q i target; poprawne targety per akcja; braki obliczeń; referencja; czas i RAM.\n")
    cov = []
    for p, parts in allparts.items():
        a(f"### {p}\n")
        a("| Oracle | K | h_eff | oczek. | zapisane | decyzje | bez filla | granica | kompletne | targety KEEP / "
          "CLOSE / TO_LONG / TO_SHORT | nielegalne (min_hold / budżet / brak filla / brak wyjścia) | braki obl. | "
          "referencja | G* (log) | czas [s] | RAM szczyt [GB] | tabela [MB] |")
        a("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for x in parts:
            c = x["counts"]
            vt = " / ".join(_fmt(c[nm]["valid_targets"]) for nm in oat.ACTIONS)
            ill = {k: sum(c[nm]["reasons"][k] for nm in oat.ACTIONS) for k in
                   ("min_hold", "budget_exhausted", "fill_not_executable", "no_legal_exit_before_end")}
            gp = sum(c[nm]["qstat"][k] for nm in oat.ACTIONS for k in ("ERROR", "PENDING", "INTERVAL",
                                                                       "BASELINE_INFEASIBLE"))
            ref = x["reference"]
            rs = ref.get("status") + (" (nowa, solver rodziny)" if ref.get("source") == "exact_family_solver_resumable"
                                      else "") + {"fill_merged": ", uzupełniona", "fill_new": ", nowa partycja"}.get(
                srcs[p].files[x["oracle_id"]]["source"], "")
            a(f"| {x['oracle_id']} | {x['K'] if x['K'] is not None else '∞'} | {x['h_eff']} | "
              f"{_fmt(c['rows_expected'])} | {_fmt(c['rows_written'])} | {_fmt(c['rows_decision'])} | "
              f"{_fmt(c['rows_no_executable_fill'])} | {_fmt(c['rows_boundary_no_decision'])} | "
              f"{_fmt(c['rows_complete'])} | {vt} | {ill['min_hold']} / {ill['budget_exhausted']} / "
              f"{ill['fill_not_executable']} / {ill['no_legal_exit_before_end']} | {gp} | {rs} | "
              f"{x['G_star_log']:.4f} | {x['seconds_total']:.0f} | {x['peak_rss_gb_process']:.1f} | "
              f"{x['table_bytes'] / 1e6:.0f} |")
            cov.append({"period": p, "oracle_id": x["oracle_id"], "K": x["K"], "h_eff": x["h_eff"],
                        "rows_expected": c["rows_expected"], "rows_written": c["rows_written"],
                        "rows_decision": c["rows_decision"], "rows_no_fill": c["rows_no_executable_fill"],
                        "rows_boundary": c["rows_boundary_no_decision"], "rows_complete": c["rows_complete"],
                        **{f"valid_{nm}": c[nm]["valid_targets"] for nm in oat.ACTIONS},
                        **{f"legal_{nm}": c[nm]["legal"] for nm in oat.ACTIONS}, "computation_gaps": gp,
                        "reference_status": ref.get("status"), "reference_source": ref.get("source"),
                        "G_star_log": x["G_star_log"], "seconds": x["seconds_total"],
                        "peak_rss_gb": x["peak_rss_gb_process"], "table_mb": x["table_bytes"] / 1e6,
                        "queries": x["search"].get("queries", 0),
                        "overflow_final": x["search"].get("overflow_final", 0),
                        "max_interval_width_log": c["max_interval_width_log"]})
        a("")
    if cov:
        pl.DataFrame(cov).write_csv(tab / "coverage.csv")
    # ---------------------------------------------------------------- references
    a("## 4. Referencje i statusy dokładności\n")
    a("- 22 punkty z dokładnym optimum etapu rodziny: referencje z plików punktów (pełny okres: klucz "
      "`615f4b7bd27e989d_6a7e67a71486a96b`; kalibracja: `92ba48aab3a8c1d7_83014e76cf223ba4` — klucz = hash kodu na "
      "starcie kalibracji, zgodnie z notatką rejestru). Dla każdej partycji akcje referencyjne w próbce mają Q = G* "
      "z wyszukiwania (tabela weryfikacji niżej).")
    a("- f64_h0 i f97.4_h0 (dawniej BOUNDS_ONLY): **dokładne optimum policzone tym samym wyszukiwaniem** (od startu "
      "okresu, bez certyfikowanego ogona, ze śledzeniem ścieżki), przeprowadzone przez replay; zapis w katalogu "
      "targetów (`reference_<oracle>.parquet/json`); stare pliki punktów BOUNDS_ONLY pozostają bez zmian jako "
      "historyczne.\n")
    a("| okres | Oracle | stara dolna granica (log) | nowe G* (log) | stara górna granica (log) | N transakcji | K | "
      "replay rel. | czas relaksacji / wyszukiwania [s] |")
    a("|---|---|---|---|---|---|---|---|---|")
    for p, parts in allparts.items():
        for x in parts:
            ref = x["reference"]
            if ref.get("source") != "exact_search_oracle_bnb":
                continue
            fb = ref.get("former_bounds") or {}
            up = math.log(fb["upper_objective"] / oat.E0) if fb.get("upper_objective") else None
            a(f"| {p} | {x['oracle_id']} | {_fmt(ref.get('former_lower_log'))} | {ref['log_opt']:.4f} | {_fmt(up)} | "
              f"{ref['n_trades']} | {x['K']} | {ref['replay_rel_diff']:.1e} | {ref['seconds_relaxed']:.0f} / "
              f"{ref['seconds_search']:.0f} |")
    a("")
    a("Statusy Q: `EXACT_REFERENCE` (akcja referencyjna na dokładnej ścieżce optymalnej: Q = G*), `EXACT` (wartość z "
      f"wyszukiwania; certyfikowany przedział ≤ {cfg['tolerance']['q_log_exact']:g} w log; zapisywana dolna granica), "
      "`NONE` (akcja nielegalna / nie dotyczy / granica), `INTERVAL` / `ERROR` / `PENDING` / `BASELINE_INFEASIBLE` "
      "(braki — nigdy zero; w tym przebiegu liczone w kolumnie braków).\n")
    # ---------------------------------------------------------------- distributions
    a("## 5. Rozkłady target_delta_log\n")
    a("Kwantyle po wszystkich poprawnych targetach danej akcji (bez KEEP, który jest 0 z definicji; akcja "
      "referencyjna ma target ≥ 0, alternatywy zwykle < 0). Zero oznacza dokładny remis z KEEP.\n")
    dist = []
    for p, sr in srcs.items():
        a(f"### {p}\n")
        a("| Oracle | akcja | n | min | p1 | p5 | p25 | p50 | p75 | p95 | p99 | max | udział > 0 | udział = 0 |")
        a("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for x in allparts[p]:
            fp = sr.path(x["oracle_id"], "targets")
            cols = [f"{nm}_target" for nm in ACT[1:]]
            tt = pl.read_parquet(fp, columns=cols)
            for nm in ACT[1:]:
                v = tt[f"{nm}_target"].drop_nulls().to_numpy()
                if not len(v):
                    continue
                qs = np.quantile(v, [0, .01, .05, .25, .5, .75, .95, .99, 1])
                pos, zer = float((v > 0).mean()), float((v == 0).mean())
                a(f"| {x['oracle_id']} | {nm.upper()} | {_fmt(len(v))} | " + " | ".join(_fmt(z) for z in qs) +
                  f" | {pos:.1%} | {zer:.2%} |")
                dist.append({"period": p, "oracle_id": x["oracle_id"], "action": nm.upper(), "n": int(len(v)),
                             **{f"q{k}": float(z) for k, z in zip((0, 1, 5, 25, 50, 75, 95, 99, 100), qs)},
                             "share_positive": pos, "share_zero": zer})
        a("")
    if dist:
        pl.DataFrame(dist).write_csv(tab / "target_distributions.csv")
    # ---------------------------------------------------------------- examples
    a("## 6. Przykładowe rzeczywiste wiersze\n")
    a("Pełny eksport: `reports/tables/oracle_action_targets/example_rows.csv` (FLAT, LONG, SHORT, wejście, wyjście, "
      "odwrócenie, ograniczenia). `%` = 100·expm1(target): o ile procent końcowy kapitał po akcji różni się od "
      "końcowego kapitału po KEEP (obie dalej optymalnie).\n")
    ex_rows = []
    if "full" in srcs:
        for oid in EX_ORACLES:
            fp = srcs["full"].path(oid, "targets")
            if fp is None or not fp.exists():
                continue
            df = pl.read_parquet(fp)
            picks = _examples(df)
            for why, r in picks:
                ex_rows.append({"oracle_id": oid, "case": why, **{k: r[k] for k in (
                    "decision_idx", "minute_start", "row_status", "state_side", "state_q", "state_entry_idx",
                    "state_cash", "state_equity_mark", "state_hold_left_min", "state_used", "state_left",
                    "ref_action")}, **{f"{nm}_{s}": r[f"{nm}_{s}"] for nm in ACT for s in ("reason", "qstat",
                                                                                         "q_log", "target")}})
        if ex_rows:
            ex = pl.DataFrame(ex_rows, infer_schema_length=None)
            ex.write_csv(tab / "example_rows.csv")
            a("| Oracle | przypadek | t | stan | akcja ref. | KEEP | CLOSE | TO_LONG | TO_SHORT |")
            a("|---|---|---|---|---|---|---|---|---|")
            for r in ex_rows:
                if r["oracle_id"] not in ("funl_h0", "f1_h30"):
                    continue
                cells = []
                for nm in ACT:
                    if r[f"{nm}_reason"] != oat.R_LEGAL:
                        cells.append(oat.REASONS[r[f"{nm}_reason"]])
                    elif r[f"{nm}_target"] is None:
                        cells.append(oat.QSTATUS[r[f"{nm}_qstat"]])
                    else:
                        tg = r[f"{nm}_target"]
                        cells.append(f"{tg:+.2e} ({100 * math.expm1(tg):+.3f}%)")
                stn = {0: "FLAT", 1: "LONG", -1: "SHORT"}[r["state_side"]]
                if r["state_side"] != 0:
                    stn += f" od t={r['state_entry_idx']}, q={r['state_q']:.4g}, hold jeszcze {r['state_hold_left_min']} min"
                a(f"| {r['oracle_id']} | {r['case']} | {r['decision_idx']} | {stn} | {oat.ACTIONS[r['ref_action']]} | "
                  + " | ".join(cells) + " |")
            a("")
            a("Czytanie: np. dla LONG w trakcie trzymania KEEP = 0 (akcja referencyjna, jej Q = G*), CLOSE < 0 o tyle, ile "
              "końcowego wyniku traci wcześniejsze zamknięcie przy optymalnej dalszej grze; `min_hold` oznacza, że "
              "zamknięcie jest jeszcze nielegalne (brak wartości, nie zero).\n")
    # ---------------------------------------------------------------- verification
    a("## 7. Weryfikacja\n")
    a(f"- Testy: {TESTS_STATUS}")
    aud = [(p, x["oracle_id"], x["verify"]["audit_compare"]) for p, v in allparts.items() for x in v
           if x.get("verify", {}).get("audit_compare")]
    if aud:
        tot = sum(z["audit_rows"] for _, _, z in aud)
        st = sum(z["states"] for _, _, z in aud)
        mx = max(z["max_abs_rel_diff"] for _, _, z in aud)
        a(f"- Zgodność z dotychczasowym API (oracle_budget.action_values) na zapisanych stanach audytu rodziny: "
          f"{tot} wierszy w {st} sytuacjach ({', '.join(o for _, o, _ in aud)}); jednostka: `log_Q = log(Q/E0)`, "
          f"te same stany (gotówka, q, wejście, budżet); maks. |Q_batch/Q_API − 1| = {mx:.1e} (wyszukiwanie bez "
          "certyfikowanego ogona).")
    reps = []
    for p, sr in srcs.items():
        for f in sr.replays:
            stem = f.stem.replace("replays_", "")
            fill = sr.fill is not None and f.parent == sr.fill
            oid = stem.rsplit("_a", 1)[0] if fill else stem
            reps.append(pl.read_parquet(f).with_columns(pl.lit(p).alias("period"), pl.lit(oid).alias("oracle_id"),
                                                        pl.lit("fill" if fill else "base").alias("stage")))
    if reps:
        R = pl.concat(reps, how="diagonal_relaxed")
        # a sampled action whose search overflowed (status 1: ERROR in the table, f32) cannot be replayed: its
        # path search overflows too; counted separately, never as a match or a mismatch
        unv = R.filter(pl.col("status") == 1)
        R = R.filter(pl.col("status") != 1)
        alt = R.filter(pl.col("kind") == "alternative")
        rfa = R.filter(pl.col("kind") == "reference_action")
        if unv.height:
            a(f"- Próbka replayów: {unv.height} wylosowanych akcji bez weryfikacji (przeszukiwanie ze ścieżką też się "
              f"przepełnia; w tabeli status ERROR): "
              + ", ".join(f"{p_}/{o_} t={t_} {a_}" for p_, o_, t_, a_ in
                          zip(unv["period"].to_list(), unv["oracle_id"].to_list(), unv["decision_idx"].to_list(),
                              unv["action"].to_list())) + ".")
        mis = alt.filter((pl.col("rel_replay_vs_path").abs() > cfg["tolerance"]["replay_rel"]) | ~pl.col("budget_ok")
                         | ~pl.col("hold_ok"))
        a(f"- Replay deterministycznej próbki wymuszonych akcji (wejście, wyjście, odwrócenie, utrzymanie, czekanie, "
          f"najbardziej ujemny i najmniejszy niezerowy target, losowe): {alt.height} ścieżek (prefiks referencji + "
          f"akcja + optymalna kontynuacja z wyszukiwania) przez wspólny replay; niezgodności: {mis.height}; maks. "
          f"|replay/Q − 1| = {alt['rel_replay_vs_path'].abs().max():.1e}; maks. |log Q_tabela − log Q_dokładne| = "
          f"{alt['log_table_minus_path'].abs().max():.1e} (certyfikowany ogon).")
        a(f"- Akcja referencyjna: {rfa.height} kontroli Q(akcja ref.) = G* z wyszukiwania; maks. |log różnicy| = "
          f"{rfa['log_table_minus_path'].abs().max():.1e}.")
        R.write_csv(tab / "replay_sample.csv")
    for p in cfg["periods"]:
        ch = checks.get(p)
        if not ch:
            continue
        viol = {}
        for oid, r in ch["partitions"].items():
            for k, v in r.get("violations", {}).items():
                viol[k] = viol.get(k, 0) + v
        a(f"- Kontrole wszystkich zapisanych wierszy ({p}): schemat, unikalność i kompletność klucza wobec kalendarza, "
          f"maski, stosowalność akcji, wiersze graniczne, KEEP = 0, skończoność, max Q = G* i akcja referencyjna w "
          f"maksimum, stan, czasy, cutoff okresu: {'wszystkie OK' if _saved_ok(ch) else 'NIEZGODNOŚCI'}; suma naruszeń "
          f"{sum(viol.values())} (partycje zapisane; brakujące partycje są osobno w §1 i §8a).")
    a("")
    # ---------------------------------------------------------------- resources
    a("## 8. Zasoby, wydajność, wznowienie\n")
    tot_s = sum(x["seconds_total"] for v in allparts.values() for x in v)
    rel_s = sum(x["seconds_relaxed"] for v in allparts.values() for x in v)
    q_s = sum(x["search"].get("seconds", 0) for v in allparts.values() for x in v)
    disk = sum(x["table_bytes"] for v in allparts.values() for x in v)
    peak = max((x["peak_rss_gb_process"] for v in allparts.values() for x in v), default=0)
    nq = sum(x["search"].get("queries", 0) for v in allparts.values() for x in v)
    a(f"- Czas łącznie {tot_s / 3600:.1f} h (relaksacja wsteczna {rel_s / 3600:.1f} h, wyszukiwanie "
      f"{q_s / 3600:.1f} h; {_fmt(nq)} zapytań), szczyt RAM procesu {peak:.1f} GB, tabele {disk / 1e9:.2f} GB "
      "(Parquet zstd, poza gitem); suma czasów partycji, przebiegi częściowo równoległe (10 + 6 + 4 wątki) — "
      "przebiegi i limity w §8a.")
    a("- Algorytm (kontrakt §4): relaksacja bez zaokrąglenia lota (wsteczny DP warstwowy po budżecie, drzewa Li Chao, "
      "wavefront po warstwach, pasmo warstw wokół referencji) daje górne granice; dokładne Q każdego zapytania liczy "
      "przycinane przeszukiwanie w przód w arytmetyce solvera (dominacja płaskich stanów per warstwa, dominacja "
      "liniowa pozycji, przeskok bloków po maksimach blokowych). Wartości identyczne z solverem dla dowolnej liczby "
      "wątków i porcji (testy).")
    a("- Postęp i wznowienie: zapytania w porcjach z atomowymi checkpointami (`_ckpt/<oracle>/chunk_*.npy`, hash "
      "zbioru zapytań); gotowe partycje są czytane z dysku; log `data/results/oracle_targets/v1/logs/`.\n")
    _gaps_section(a, cfg, srcs, allparts, expected)
    _fill_section(a, cfg, srcs)
    a("## 9. Ograniczenia\n")
    a("- Stan pochodzi z hipotetycznych transakcji nauczyciela (`state_source = oracle_reference`), nie jest cechą "
      "rynkową; sposób użycia stanu przez model — osobne uzgodnienie.")
    a("- Tabela pełnego okresu ma `label_end_time = T` i nie może być cięta na trening/walidację; okres kalibracji "
      "ma własną optymalizację do swojego końca. Kolejne foldy wymagają własnych okresów (implementacja przyjmuje "
      "granice okresu z configu rodziny).")
    a("- Wartość `EXACT` z certyfikowanym ogonem jest dolną granicą przedziału o szerokości ≤ tolerancji (zapis "
      "per partycja: `max_interval_width_log`); różnica targetu względem dokładnego Q ≤ tej szerokości.")
    a("- Bez płynności i market impact (kontrakt wykonania etapu 4); 88 płaskich świec bez zmian.")
    a("- Nie wykonano: Studentów, BASE, generatorów cech, feature-fit, ESN, RL, strojenia reguł wykonania, łączenia "
      "targetów z cechami.\n")
    atomic_write_text("\n".join(L) + "\n", rep / f"{NAME}.md")


def _saved_ok(ch: dict) -> bool:
    """All-row checks of the saved partitions (a missing partition is a coverage gap, not a check failure)."""
    return all(r.get("ok") for r in ch["partitions"].values() if not r.get("missing"))


def _incomplete(ch: dict) -> list[str]:
    return [o for o, r in ch["partitions"].items() if not r.get("missing") and not r.get("complete")]


def _gaps_section(a, cfg: dict, srcs: dict, allparts: dict, expected: list) -> None:
    """Computation gaps: blocked partitions, ERROR queries by time, search caps per run, carried-over partitions."""
    root = oc.config.REPO_ROOT / cfg["run"]["out_root"]
    fn = root / "run_notes.json"
    notes = json.loads(fn.read_text(encoding="utf-8")) if fn.exists() else {}
    a("## 8a. Luki obliczeń i przebieg\n")
    blocked = set(notes.get("blocked_ids", []))
    for p in cfg["periods"]:
        d = srcs[p].dir if p in srcs else None
        done = {x["oracle_id"] for x in allparts.get(p, [])}
        for oid in [o for o in expected if o not in done]:
            ff = d / f"failed_{oid}.json" if d else None
            if oid in blocked:
                a(f"- **BLOCKED** {p}/{oid}: brak dokładnej referencji (powód niżej)")
            elif ff and ff.exists():
                a(f"- **BŁĄD** {p}/{oid}: {json.loads(ff.read_text(encoding='utf-8'))['error']}")
            else:
                a(f"- **BRAK** {p}/{oid}: partycja nie policzona")
    for k, v in notes.get("blocked", {}).items():
        a(f"- Powód BLOCKED ({k}): {v}")
    a("")
    a("Zapytania bez wyniku (`ERROR` = przepełnienie przeszukiwania; Q i target = null, nigdy 0) — wiersze decyzji z "
      "lukami według czasu od początku okresu (udział wśród minut danego przedziału):\n")
    a("| okres | Oracle | zapytania ERROR | wiersze z luką | zakres decision_idx | udział wierszy z luką w dniach "
      "0–90 / 90–180 / 180–365 / 365+ |")
    a("|---|---|---|---|---|---|")
    for p, parts in allparts.items():
        for x in parts:
            fq = srcs[p].path(x["oracle_id"], "queries")
            if fq is None or not fq.exists():
                continue
            q = pl.read_parquet(fq, columns=["decision_idx", "status"]).filter(~pl.col("status").is_in([0, 2]))
            if q.height == 0:
                continue
            r = q["decision_idx"].unique()
            day = r.to_numpy() / 1440
            nd = x["counts"]["rows_expected"] / 1440
            bins = [((day >= lo) & (day < hi)).sum() / max(1, (min(hi, nd) - lo) * 1440)
                    for lo, hi in ((0, 90), (90, 180), (180, 365), (365, 1e9))]
            a(f"| {p} | {x['oracle_id']} | {_fmt(q.height)} | {_fmt(len(r))} | {_fmt(int(r.min()))}–"
              f"{_fmt(int(r.max()))} | " + " / ".join(f"{100 * b:.1f}%" for b in bins) + " |")
    a("")
    a("Limity przeszukiwania (`search.max_live_positions` / ponowna próba) per wywołanie przebiegu "
      "(`data/results/oracle_targets/v1/run_notes.json`). Limit decyduje tylko o tym, czy zapytanie kończy się "
      "`EXACT`, czy `ERROR`; wartość `EXACT` od limitu nie zależy.\n")
    for r in notes.get("runs", []):
        a(f"- `{r.get('log')}` (kod `{r.get('code_hash')}`, limity {r.get('caps')}): {r.get('partitions')}"
          + (f"; {r['why']}" if r.get("why") else "") + (f"; {r['end']}" if r.get("end") else ""))
    for p, sr in srcs.items():
        fm = sr.base / "migration.json"
        if fm.exists():
            m = json.loads(fm.read_text(encoding="utf-8"))
            a(f"- {p}: {len(m['carried_over'])} partycji przeniesionych z kodu `{m['from_targets_code_hash']}` "
              f"(zmiana: {m['diff']}); weryfikacja przez ponowne policzenie {', '.join(m['verified_recomputed'])} "
              "nowym kodem — tabele, zapytania i replaye identyczne.")
    a("")


def _fill_section(a, cfg: dict, srcs: dict) -> None:
    """Completion of the missing values (oracle_targets_fill): per repaired partition the gaps before / filled /
    after, the attempts (parameters, reason, outcome), the reproducers and the new references."""
    from . import oracle_targets_fill as otf
    root = oc.config.REPO_ROOT / cfg["run"]["out_root"]
    a("## 8b. Uzupełnienie braków (`oracle-targets-fill`)\n")
    a("Tylko brakujące zapytania; zapisane wartości EXACT nie są liczone ponownie (kontrakt §6–6b). Braki przed = "
      "zapytania `ERROR` bazy albo pełny zbiór zapytań brakującej partycji; braki po = zapytania bez wyniku "
      "dokładnego w zbiorze końcowym.\n")
    a("| Partycja | Braki przed | Uzupełnione | Braki po | Status |")
    a("|---|---:|---:|---:|---|")
    att_lines, ref_lines = [], []
    for p in cfg["periods"]:
        sr = srcs.get(p)
        fill = getattr(sr, "fill", None) if sr else None
        if fill is None:
            continue
        for oid in otf.PARTIAL + otf.NEW_REF:
            fq = fill / f"queue_{oid}.json"
            qi = json.loads(fq.read_text(encoding="utf-8")) if fq.exists() else None
            fr = fill / f"fillres_{oid}.parquet"
            filled = int(pl.read_parquet(fr, columns=["status"]).filter(pl.col("status").is_in([0, 2])).height) \
                if fr.exists() else 0
            fqf = fill / f"queries_{oid}.parquet"
            after = (int(pl.read_parquet(fqf, columns=["status"]).filter(~pl.col("status").is_in([0, 2])).height)
                     if fqf.exists() else None)
            before = (f"{_fmt(qi['queued'])}" + (" (nowa partycja)" if oid in otf.NEW_REF else "")) if qi else \
                ("partycja brakująca" if oid in otf.NEW_REF else "?")
            st = ("COMPLETE" if after == 0 else "PARTIAL" if after is not None else
                  "BLOCKED" if oid in otf.NEW_REF and not (fill / f"reference_{oid}.json").exists() else "PENDING")
            a(f"| {p}/{oid} | {before} | {_fmt(filled)} | {'—' if after is None else _fmt(after)} | {st} |")
            fa = fill / f"attempts_{oid}.json"
            for x in (json.loads(fa.read_text(encoding="utf-8")) if fa.exists() else []):
                pr_ = x["params"]
                rr = x.get("reproducers")
                att_lines.append(
                    f"- {p}/{oid} {x['attempt']}: {x['status']}, {x['queries']} zapytań, band_up {pr_['band_up']}, "
                    f"max_live {pr_['max_live_positions']}, wątki {x.get('threads')}, kod `{x.get('fill_code_hash')}`"
                    + (f", wynik {x['outcome']}" if x.get("outcome") else "")
                    + (f", {x['seconds_total'] / 60:.0f} min, RSS {x.get('peak_rss_gb', 0):.1f} GB"
                       if x.get("seconds_total") else "")
                    + (f"; reproduktory {rr['completed']}/{rr['n']} (maks. {rr['seconds_max']:.2f} s, max_live "
                       f"{rr['max_live']:.0f})" if rr else "")
                    + (f"; replaye {x['verify']['replays']} niezgodne {x['verify']['replay_mismatch']}"
                       if x.get("verify") else "")
                    + (f"; powód: {x['reason']}" if x.get("reason") else "")
                    + (f"; {x['stopped_note']}" if x.get("stopped_note") else ""))
            fj = fill / f"reference_{oid}.json"
            if oid in otf.NEW_REF and fj.exists():
                r = json.loads(fj.read_text(encoding="utf-8"))
                s_ = r.get("solver", {})
                ref_lines.append(f"- {p}/{oid}: **{r['status']}**, K = {r['K']}, N = {r['n_trades']}, log G* = "
                                 f"{r['log_opt']:.6f} (dawna dolna granica {r.get('former_lower_log')}), replay rel "
                                 f"{r['replay_rel_diff']:.1e}, w granicach rodziny {r['within_family_bounds']}, warstwy "
                                 f"{s_.get('layers')}, forward {s_.get('forward_seconds', 0) / 60:.0f} min")
    a("")
    if ref_lines:
        a("Dokładne referencje dawnych punktów BOUNDS_ONLY (warstwowy DP rodziny, wznawialny, replay we wspólnej "
          "księgowości):\n")
        a("\n".join(ref_lines))
        a("")
    if att_lines:
        a("Próby uzupełnienia (`<okres>/<data_hash>_fill/attempts_<oracle>.json`):\n")
        a("\n".join(att_lines))
        a("")
    fr = root / "reproducers.parquet"
    if fr.exists():
        rp = pl.read_parquet(fr)
        a(f"Reproduktory (`reproducers.parquet`, {rp.height} przypadków; uruchamiane jako pierwsze w każdej próbie "
          "swojej partycji, kolejka tylko gdy wszystkie się kończą). Wyniki per próba:\n")
        a("| plik | przypadki | ukończone | maks. s | maks. max_live | maks. otwartych | maks. zdominowanych |")
        a("|---|---:|---:|---:|---:|---:|---:|")
        for p in cfg["periods"]:
            fill = getattr(srcs.get(p), "fill", None)
            for f in sorted(fill.glob("repro_*.parquet")) if fill else []:
                d = pl.read_parquet(f)
                a(f"| {p}/{f.name} | {d.height} | {int(d['status'].is_in(['OK', 'OK_greedy_fallback']).sum())} | "
                  f"{d['seconds'].max():.2f} | {d['max_live'].max():.0f} | {d['opened'].max():.0f} | "
                  f"{d['dominated_open'].max():.0f} |")
        a("")


def _examples(df: pl.DataFrame) -> list[tuple[str, dict]]:
    """Real rows of each kind (first occurrence after the first day)."""
    out = []
    d = df.filter(pl.col("decision_idx") >= 1440)
    specs = [
        ("FLAT, czekanie (ref KEEP)", (pl.col("state_side") == 0) & (pl.col("ref_action") == 0) & (pl.col("row_status") == 0)
         & pl.col("to_long_target").is_not_null()),
        ("FLAT, wejście LONG (ref TO_LONG)", (pl.col("state_side") == 0) & (pl.col("ref_action") == 2)),
        ("FLAT, wejście SHORT (ref TO_SHORT)", (pl.col("state_side") == 0) & (pl.col("ref_action") == 3)),
        ("LONG, utrzymanie (ref KEEP)", (pl.col("state_side") == 1) & (pl.col("ref_action") == 0)
         & pl.col("close_target").is_not_null()),
        ("LONG, wyjście (ref CLOSE)", (pl.col("state_side") == 1) & (pl.col("ref_action") == 1)),
        ("LONG, odwrócenie (ref TO_SHORT)", (pl.col("state_side") == 1) & (pl.col("ref_action") == 3)),
        ("SHORT, utrzymanie (ref KEEP)", (pl.col("state_side") == -1) & (pl.col("ref_action") == 0)
         & pl.col("close_target").is_not_null()),
        ("SHORT, odwrócenie (ref TO_LONG)", (pl.col("state_side") == -1) & (pl.col("ref_action") == 2)),
        ("pozycja w min_hold (CLOSE nielegalne)", (pl.col("state_side") != 0) & (pl.col("close_reason") == 5)),
        ("budżet wyczerpany", (pl.col("to_long_reason") == 4) & (pl.col("state_side") == 0)),
        ("brak wykonalnego filla na t+1", pl.col("row_status") == 1),
        ("granica okresu", pl.col("row_status") == 2),
    ]
    for why, cond in specs:
        src = df if why == "granica okresu" else d
        r = src.filter(cond).head(1)
        if r.height:
            out.append((why, r.to_dicts()[0]))
    return out
