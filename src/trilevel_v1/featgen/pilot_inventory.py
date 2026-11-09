"""Inventory of the feature-generator runs that actually happened (instruction 2026-11-09 "push i inwentaryzacja").

Reads ONLY the stored checkpoints (no new run, no target / holdout access) and writes:
  reports/feature_generators_pilot_configuration.md   per generator: domain, proposal method, settings, counts,
                                                      outputs, actual sequence, result, time; per Oracle
  reports/featgen_pilot_export/manifest.json           small machine-readable manifest of both runs
  reports/featgen_pilot_export/<run>_<oracle>.csv      one row per evaluated configuration (params, status, score)

Runs covered:
  seq   2026-11-09 sequential trial (data/results/featgen/seq/<oracle>/<cfg>/): random + 2 refine rounds per
        generator; the plans are re-derived from the code / config (same code and config hash as the trial) and
        their hashes compared with the stored plan hashes -> the proposal counts (draws, rejected duplicates)
        are reproduced, not assumed;
  lgbm  2026-11-08 LightGBM pilot (data/results/featgen/search/<oracle>/<cfg>/): 3 rounds, every family per round,
        whole output group, LightGBM arbiter; its validation read 2026-08-01 .. 2026-09-15 (holdout).
Missing evidence is written as such.
"""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from . import common, registry
from .seqsearch import SeqSearch

ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / "data" / "results" / "featgen"
OUT_MD = ROOT / "reports" / "feature_generators_pilot_configuration.md"
OUT_DIR = ROOT / "reports" / "featgen_pilot_export"
ORACLES = ("f4_h0", "f4_h120")

GEN_IMPL = {
    "MA": ("Średnia i odległość ceny od średniej", "featgen/indicators.py `MADIST` + featgen/ma.py `ma_run`"),
    "MACD": ("MACD (linia, sygnał, histogram)", "featgen/indicators.py `MACD`"),
    "BB": ("Wstęgi Bollingera", "featgen/indicators.py `BB`"),
    "KC": ("Kanał Keltnera", "featgen/indicators.py `KC`"),
    "ADX": ("ADX / DI", "featgen/indicators.py `ADX`"),
    "STOCH": ("Oscylator stochastyczny", "featgen/indicators.py `STOCH`"),
    "CHAIKIN": ("Oscylator Chaikina (ADL)", "featgen/indicators.py `CHAIKIN`"),
    "VP": ("Profil wolumenu (Volume Profile)", "featgen/profiles.py `VolumeProfile` (`_vp_run`)"),
    "RP": ("Profil reakcji (Reaction Profile)", "featgen/profiles.py `ReactionProfile` (`_rp_run`)"),
}
UNAVAILABLE = [
    ("MAMA", "rodzaj średniej (`talib.MAMA`)", "nieprzeniesiony: period źródła nie działa, stan Hilberta nieprzeniesiony"),
    ("EHMA, LMA, SHMMA, AHMA", "rodzaje średnich (`tindicators`)", "nieprzeniesione: biblioteka niedostępna, niezweryfikowane"),
    ("CWMA", "rodzaj średniej", "tylko wewnętrznie (FWMA), nie jako osobny rodzaj"),
]


def _ts(t):
    return dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def _fmt(v):
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


def _domain_str(fam, cfg):
    dom = cfg["domains"]
    out = []
    for k, v in dom["families"][fam].items():
        if k in registry.FAMILY_META_KEYS:
            out.append(f"{k}={v}")
            continue
        if isinstance(v, str):
            out.append(f"{k} ∈ {v} ({len(dom[v])})")
        else:
            lg = " log" if k in registry.LOG_PARAMS else ""
            out.append(f"{k} ∈ [{v[0]}, {v[1]}]{lg}")
    return "; ".join(out)


def _range_str(recs, fam, cfg):
    dom = cfg["domains"]
    out = []
    for k, v in dom["families"][fam].items():
        if k in registry.FAMILY_META_KEYS:
            continue
        vals = [r["params"].get(k) for r in recs]
        if isinstance(v, str):
            out.append(f"{k}: {len(set(vals))}/{len(dom[v])} wartości")
        else:
            num = [x for x in vals if x is not None]
            s = f"{k}: {_fmt(min(num))}…{_fmt(max(num))}" if num else f"{k}: —"
            nn = sum(1 for x in vals if x is None)
            if nn:
                s += f" (+{nn}× all)"
            out.append(s)
    return "; ".join(out)


# ------------------------------------------------------------------------------------------- seq trial


def _replay_plans(ss: SeqSearch, si, fam, records, acc_keys, cfg):
    """Re-derive the three plans of a stage with the trial's code; count draws and rejected duplicates."""
    pg = cfg["search"]["per_generator"]
    res = {}
    # random phase: same loop as SeqSearch.plan_random, instrumented
    rng = np.random.default_rng([int(cfg["search"]["seed"]), si, si, 0])
    out, seen, tries, dup = [], set(acc_keys), 0, 0
    n = int(pg["n_random"])
    while len(out) < n and tries < 50 * n:
        tries += 1
        p = registry.sample(fam, rng, cfg)
        k = registry.key(fam, p)
        if k in seen:
            dup += 1
            continue
        seen.add(k)
        out.append(k)
    plan = ss.plan_random(si, si, fam, acc_keys)
    assert [c["key"] for c in plan] == out
    res["random"] = {"draws": tries, "rejected_duplicate_key": dup, "planned": len(out),
                     "hash": hashlib.sha1(json.dumps(out).encode()).hexdigest()[:16]}
    phases = ["random"] + [f"refine{r}" for r in range(1, int(pg["refine_rounds"]) + 1)]
    for ph in phases[1:]:
        prior = phases[:phases.index(ph)]
        prior_recs = [r for r in records if r["phase"] in prior]
        ok = sorted([c for c in prior_recs if c["status"] == "OK" and c.get("score") is not None],
                    key=lambda c: (-c["score"], c["key"]))[:int(pg["refine_top"])]
        seen = set(acc_keys) | {c["key"] for c in prior_recs}
        tries = dup = 0
        keys = []
        for rank, c in enumerate(ok):
            rng = np.random.default_rng([int(cfg["search"]["seed"]), si, si, int(ph[6:]), rank])
            made = 0
            for _ in range(20 * int(pg["refine_per_top"])):
                if made >= int(pg["refine_per_top"]):
                    break
                tries += 1
                p = registry.mutate(fam, c["params"], rng, cfg)
                k = registry.key(fam, p)
                if k in seen:
                    dup += 1
                    continue
                seen.add(k)
                keys.append(k)
                made += 1
        plan = ss.plan_refine(si, si, fam, int(ph[6:]), prior_recs, acc_keys)
        assert [c["key"] for c in plan] == keys
        res[ph] = {"draws": tries, "rejected_duplicate_key": dup, "planned": len(keys), "parents": len(ok),
                   "hash": hashlib.sha1(json.dumps(keys).encode()).hexdigest()[:16]}
    return res


def seq_inventory(cfg):
    cfgh = common.config_hash(cfg)
    code = common.code_hash()
    runs = {}
    for o in ORACLES:
        dirs = sorted((RES / "seq" / o).glob("*")) if (RES / "seq" / o).exists() else []
        if not dirs:
            runs[o] = {"status": "MISSING"}
            continue
        d = dirs[-1]
        st = json.loads((d / "state.json").read_text())
        same = st["versions"]["featgen_code"] == code and st["versions"]["config"] == cfgh
        ss = SeqSearch(o, cfg=cfg, log=lambda *a, **k: None)
        stages = []
        prev_t = st["created"]
        acc_before = []
        for si in sorted(st["stages"], key=int):
            stg = st["stages"][si]
            fam = stg["family"]
            f = d / f"stage{si}_{fam}.json"
            recs = json.loads(f.read_text())
            acc_keys = {a["key"] for a in st["accepted"] if a["stage"] < int(si)}
            replay = _replay_plans(ss, int(si), fam, recs, acc_keys, cfg) if same else None
            plan_match = None
            if replay:
                plan_match = all(replay[ph]["hash"] == stg["plans"][ph]["hash"] for ph in replay)
            cols = [c for r in recs for c in r.get("columns", [])]
            col_status = {s: sum(1 for c in cols if c["status"] == s) for s in sorted({c["status"] for c in cols})}
            t_end = f.stat().st_mtime
            nout = sorted({len(r.get("columns", [])) for r in recs})
            phase_counts = {ph: sum(1 for r in recs if r["phase"] == ph) for ph in stg["plans"]}
            acc = next((a for a in st["accepted"] if a["stage"] == int(si)), None)
            stages.append({
                "stage": int(si), "family": fam, "status": stg["status"], "reason": stg.get("reason"),
                "reference_hash": stg["reference"]["hash"], "reference_seconds": stg["reference"]["seconds"],
                "base_plus_before": list(stg.get("base_plus", [])),
                "base_plus_after": list(stg.get("base_plus", [])) + ([acc["column"]] if acc else []),
                "plans": stg["plans"], "plan_replay": replay, "plan_replay_match": plan_match,
                "phase_counts": phase_counts,
                "proposed": sum(p["planned"] for p in stg["plans"].values()),
                "unique_keys": len({r["key"] for r in recs}), "evaluated": len(recs),
                "status_counts": stg.get("status_counts"), "column_status": col_status,
                "columns_total": len(cols), "outputs_per_config": nout,
                "gen_s_sum": round(sum(r.get("gen_s", 0.0) for r in recs), 1),
                "probe_s_sum": round(sum(r.get("probe_s", 0.0) for r in recs), 1),
                "wall_s_approx": round(t_end - prev_t, 1), "t_end": _ts(t_end),
                "best": stg.get("best"), "null_max": (stg.get("null") or {}).get("max"),
                "param_range": _range_str(recs, fam, cfg), "records": recs,
            })
            prev_t = t_end
        runs[o] = {"dir": str(d.relative_to(ROOT)).replace(os.sep, "/"), "status": st["status"],
                   "versions": st["versions"], "same_code_and_config_as_now": same,
                   "created": _ts(st["created"]), "updated": _ts(st["updated"]),
                   "wall_s_session": st.get("wall_s_session"), "costs": st.get("costs"),
                   "candidates_evaluated": st["candidates_evaluated"], "data_ranges_read": st["data_ranges_read"],
                   "mask": st["mask"], "peak_rss_gb": st.get("peak_rss_gb"), "accepted": st["accepted"],
                   "stages": stages}
    return runs


# ------------------------------------------------------------------------------------------- lgbm pilot
def lgbm_inventory():
    runs = {}
    for o in ORACLES:
        dirs = sorted((RES / "search" / o).glob("*")) if (RES / "search" / o).exists() else []
        if not dirs:
            runs[o] = {"status": "MISSING"}
            continue
        d = dirs[-1]
        st = json.loads((d / "state.json").read_text())
        rounds = []
        for r in sorted(st["rounds"], key=int):
            recs = json.loads((d / f"candidates_r{r}.json").read_text())
            fin = json.loads((d / f"finalists_r{r}.json").read_text()) if (d / f"finalists_r{r}.json").exists() else []
            per = {}
            for fam in GEN_IMPL:
                fr = [x for x in recs if x["family"] == fam]
                cols = [c for x in fr for c in x.get("columns", [])]
                ok = [x for x in fr if x["status"] == "OK"]
                best = max((c.get("score", float("-inf")) for x in ok for c in x.get("columns", [])
                            if c.get("status") == "OK"), default=None)
                per[fam] = {"planned": len(fr),
                            "status": {s: sum(1 for x in fr if x["status"] == s) for s in sorted({x["status"] for x in fr})},
                            "columns": len(cols),
                            "column_status": {s: sum(1 for c in cols if c.get("status") == s)
                                              for s in sorted({c.get("status") for c in cols})},
                            "finalists": sum(1 for x in fin if x["family"] == fam and x["role"] == "finalist"),
                            "controls": sum(1 for x in fin if x["family"] == fam and x["role"] == "control"),
                            "best_proxy": best}
            acc = next((a for a in st["accepted"] if a["round"] == int(r)), None)
            rounds.append({"round": int(r), "planned": st["rounds"][r].get("planned"), "per_family": per,
                           "accepted": acc and {k: acc[k] for k in ("family", "key", "params", "rel_improvement_oof",
                                                                    "proxy_score")},
                           "finalists": [{k: x.get(k) for k in ("role", "family", "key", "proxy_score",
                                                                 "rel_improvement", "blocks_improved")} for x in fin],
                           "records": recs})
        val = json.loads((d / "validation.json").read_text()) if (d / "validation.json").exists() else None
        runs[o] = {"dir": str(d.relative_to(ROOT)).replace(os.sep, "/"), "status": st["status"],
                   "versions": st["versions"], "created": _ts(st["created"]), "updated": _ts(st["updated"]),
                   "candidates_evaluated": st["candidates_evaluated"], "costs": st.get("costs"),
                   "validation_range": val and val.get("validation_range"), "rounds": rounds,
                   "accepted": [{k: a[k] for k in ("round", "family", "key", "params")} for a in st["accepted"]]}
    return runs


# ------------------------------------------------------------------------------------------- export
def _export_csv(path: Path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    os.replace(tmp, path)


def export(seq, lgbm):
    files = {}
    for o, run in seq.items():
        if run.get("status") == "MISSING":
            continue
        rows = []
        for s in run["stages"]:
            for i, r in enumerate(s["records"]):
                rows.append({"stage": s["stage"], "family": s["family"], "plan_order": i, "phase": r["phase"],
                             "parent": r.get("parent") or "", "key": r["key"], "status": r["status"],
                             "n_columns": len(r.get("columns", [])),
                             "columns_ok": sum(1 for c in r.get("columns", []) if c["status"] == "OK"),
                             "score": _fmt(r.get("score")), "confirm_score": _fmt(r.get("confirm_score")),
                             "best_output": r.get("best_output") or "",
                             "selected": int(s["best"] is not None and s["best"]["key"] == r["key"]
                                             and s["status"] == "ACCEPTED"),
                             "gen_s": _fmt(r.get("gen_s")),
                             "params": json.dumps(r["params"], sort_keys=True)})
        p = OUT_DIR / f"seq_trial_{o}.csv"
        _export_csv(p, rows, list(rows[0]))
        files[p.name] = {"rows": len(rows), "sha256_16": _sha(p)}
    for o, run in lgbm.items():
        if run.get("status") == "MISSING":
            continue
        rows = []
        for rd in run["rounds"]:
            fk = {x["key"]: x["role"] for x in rd["finalists"]}
            for i, r in enumerate(rd["records"]):
                sc = [c.get("score") for c in r.get("columns", []) if c.get("status") == "OK"]
                rows.append({"round": rd["round"], "family": r["family"], "plan_order": i, "key": r["key"],
                             "status": r["status"], "n_columns": len(r.get("columns", [])),
                             "best_column_proxy": _fmt(max(sc) if sc else None),
                             "finalist_role": fk.get(r["key"], ""),
                             "accepted": int(rd["accepted"] is not None and rd["accepted"]["key"] == r["key"]),
                             "params": json.dumps(r["params"], sort_keys=True)})
        p = OUT_DIR / f"lgbm_pilot_{o}.csv"
        _export_csv(p, rows, list(rows[0]))
        files[p.name] = {"rows": len(rows), "sha256_16": _sha(p)}
    strip = lambda runs, key: {o: {k: (v if k != key else [{kk: vv for kk, vv in s.items() if kk != "records"}
                                                            for s in v]) for k, v in r.items()}
                               for o, r in runs.items()}
    man = {"generated": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
           "code_hash_now": common.code_hash(), "config_hash_now": common.config_hash(registry.config()),
           "seq_trial_20261109": strip(seq, "stages"), "lgbm_pilot_20261108": strip(lgbm, "rounds"),
           "files": files}
    p = OUT_DIR / "manifest.json"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(man, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    os.replace(tmp, p)
    return man


# ------------------------------------------------------------------------------------------- report
def _counts_str(s):
    pr = s["plan_replay"]
    draws = sum(v["draws"] for v in pr.values()) if pr else None
    dup = sum(v["rejected_duplicate_key"] for v in pr.values()) if pr else None
    cs = s["column_status"]
    sc = s["status_counts"] or {}
    return (f"zaproponowane {s['proposed']} (losowań {_fmt(draws)}, odrzucone duplikaty klucza {_fmt(dup)}); "
            f"unikalne {s['unique_keys']}; ocenione {s['evaluated']}; poprawne {sc.get('OK', 0)}; "
            f"błędy generatora {sc.get('FAILED_GENERATOR', 0)}; bez kolumny {sc.get('NO_SCORABLE_COLUMN', 0)}; "
            f"kolumny {s['columns_total']} (OK {cs.get('OK', 0)}, duplikat wyjścia {cs.get('DUPLICATE_OUTPUT', 0)}, "
            f"zdegenerowane {cs.get('DEGENERATE', 0)}); cache 0")


def report(cfg, seq, lgbm, man):
    pg = cfg["search"]["per_generator"]
    ac = cfg["search"]["acceptance"]
    L = []
    a = L.append
    a("# Generatory cech — faktyczna konfiguracja przebiegów (pilot LGBM 2026-11-08 i próba sekwencyjna 2026-11-09)")
    a("")
    a(f"Wygenerowano {man['generated']} przez `src/trilevel_v1/featgen/pilot_inventory.py` wyłącznie z zapisanych "
      "checkpointów (bez nowego przebiegu, bez odczytu targetów i holdoutu). Eksport: "
      "[`reports/featgen_pilot_export/`](featgen_pilot_export/) (`manifest.json`, CSV z jednym wierszem na ocenioną "
      "konfigurację). Duże dane (npz referencji, magazyn cech, pełne rekordy JSON) zostają poza git w "
      "`data/results/featgen/`.")
    a("")
    a("## Najpierw prosto")
    a("")
    a("- **Kandydat = jeden konkretny zestaw parametrów jednego generatora.** Jego kolumny wyjściowe (np. 3 dla MACD, "
      "7–9 dla VP) to wyjścia tej samej konfiguracji, a nie osobni kandydaci. Każda konfiguracja jest oceniana "
      "osobno względem każdego Oracle'a i aktualnego BASE+ tego Oracle'a.")
    a(f"- **Próba sekwencyjna 2026-11-09 (obecny kod):** dla każdego generatora 1 etap = {pg['n_random']} konfiguracji "
      f"losowanych + {pg['refine_rounds']} rundy × {pg['refine_top']} najlepszych × {pg['refine_per_top']} "
      f"perturbacji = {pg['n_random'] + pg['refine_rounds'] * pg['refine_top'] * pg['refine_per_top']} konfiguracji "
      f"na generator na Oracle. 9 generatorów × 296 = 2664 ocen na Oracle; 2 Oracle'e = 5328 ocen. To **losowanie "
      "plus prosta lokalna perturbacja najlepszych (własna metoda)**, a nie biblioteczny ani adaptacyjny optymalizator "
      "(bez modelu zastępczego, bez populacji ewolucyjnej).")
    a("- **Pilot LGBM 2026-11-08 (historyczny):** 3 rundy, w każdej rundzie wszystkie 9 rodzin naraz, czysta lista "
      "losowa (równy budżet 48 kolumn na rodzinę i rundę), arbiter LightGBM. 261 konfiguracji na rundę, 783 na Oracle. "
      "Jego walidacja czytała 2026-08-01 … 2026-09-15 (holdout), więc jego wybór **nie może być obowiązującym "
      "zestawem**.")
    a("- **Holdout = 2026-08-01 … teraz.** Próba sekwencyjna czytała tylko development (< 2026-08-01, tabela "
      "`calibration`). Pilot LGBM wymaga powtórzenia fitów/selekcji wyłącznie na development. W tym zadaniu takich "
      "refitów nie uruchamiano.")
    a("- **Metryka, referencja BASE+, reguła akceptacji, kolejność i budżety są tymczasowe** (decyzja użytkownika). "
      "Wyniki to zapis techniczny przebiegu, a nie wybór cech dla Studenta ani poprawa tradingowa.")
    a("")

    # ---------------------------------------------------------------- per generator static
    a("## 1. Generatory — implementacja, domena, proponowanie (próba sekwencyjna 2026-11-09)")
    a("")
    a("Wspólne dla wszystkich generatorów i obu Oracle'i (`configs/feature_generators.json` v2.0, hash "
      f"`{man['config_hash_now']}`, kod featgen `{man['code_hash_now']}` — identyczne z hashami zapisanymi w "
      "checkpointach próby):")
    a("")
    a("- **Proponowanie kandydatów (własna metoda, `featgen/seqsearch.py` `plan_random` / `plan_refine`, "
      "`featgen/registry.py` `sample` / `mutate`):**")
    a(f"  1. faza `random`: {pg['n_random']} różnych konfiguracji. Okresy i half-life są losowane log-jednostajnie, "
      "liczby rzeczywiste jednostajnie, kategorie jednostajnie. VP/RP: `half_life = all` z prawdopodobieństwem 0,15. "
      "Reguły domeny: minimalny okres rodzaju średniej, MACD fast ≠ slow, STOCH slowK = 1 → surowe K;")
    a(f"  2. fazy `refine1`, `refine2`: {pg['refine_top']} najlepszych dotąd konfiguracji (score malejąco, remis po "
      f"kluczu) × {pg['refine_per_top']} perturbacji. Okresy są mnożone przez exp(N(0; 0,35)), liczby przesuwane o "
      "N(0; 0,35·zakres/4), kategorie losowane ponownie z p = 0,15. Plan fazy zależy wyłącznie od wyników faz "
      "wcześniejszych;")
    a("  3. duplikat klucza (ta sama konfiguracja albo już zaakceptowana) jest odrzucany przy planowaniu. Duplikat "
      "wyjścia (identyczne bajty kolumny jak kolumna zaakceptowana lub wcześniejsza w planie) traci score.")
    a(f"- **Biblioteki:** NumPy {np.__version__} `default_rng` (PCG64), ziarno `[seed={cfg['search']['seed']}, etap, "
      "etap, faza(, ranga)]`. Ziarno nie zależy od Oracle'a, więc fazy `random` obu Oracle'i proponują identyczne "
      "konfiguracje, a fazy refine różnią się, bo zależą od wyników danego Oracle'a. To cecha tej próby, nie wymóg: "
      "niezależne adaptacyjne wyszukiwania nie muszą mieć wspólnych zestawów.")
    a(f"- **Ocena:** batch {max(16, 2 * int(cfg['search']['workers']))} konfiguracji, {cfg['search']['workers']} "
      "wątków. Zatrzymanie po wykonaniu planu (bez reguły zbieżności); limity globalne "
      f"{cfg['search']['max_candidates_total']} kandydatów / {cfg['search']['max_seconds']} s nie zadziałały.")
    a(f"- **Wybór (tymczasowy):** najlepsza konfiguracja etapu (max score, remis po kluczu) → jej najlepsza kolumna "
      f"jest przyjęta, gdy confirm_score na bloku 5 > 0 i score > maks. z {ac['null_shifts']} przesunięć "
      "kołowych tej samej kolumny. W przeciwnym razie generator jest pominięty. Jednostka wyboru: **jedna kolumna** "
      "(generator liczy się w całości, bo stan jest wspólny dla wyjść).")
    a("")
    a("| Generator | Plik / funkcja | Status | Pełna domena i ograniczenia | Wyjścia na konfigurację |")
    a("| --- | --- | --- | --- | --- |")
    for fam, (name, impl) in GEN_IMPL.items():
        outs = registry.outputs(fam, registry.sample(fam, np.random.default_rng(0), cfg)) if fam not in ("VP",) else None
        nout = "2·neighbor_bins + 3 (5–9)" if fam == "VP" else str(len(outs))
        used = all(any(s["family"] == fam for s in r.get("stages", [])) for r in seq.values())
        a(f"| **{fam}** — {name} | {impl} | zaimplementowany; użyty w próbie (oba Oracle'e) i w pilocie LGBM"
          f"{'' if used else ' (BRAK w próbie)'} | {_domain_str(fam, cfg)} | {nout}: "
          f"{', '.join(outs) if outs else 'ldr_m*, ldr_p*, above_below_lr, share_local, share_peak'} |")
    for nm, kind, why in UNAVAILABLE:
        a(f"| {nm} | {kind} | niedostępny | {why} | — |")
    a("")
    a("Typy średnich: `ma_kinds_price` (25), `ma_kinds_signed` (22), `ma_kinds_nonneg` (17), "
      "`ma_kinds_shift_equivariant` (22) — listy w `configs/feature_generators.json` `domains`. Karty wszystkich 37 "
      "funkcji średnich źródła: [`feature_generators_ma_changes.md`](feature_generators_ma_changes.md).")
    a("")

    # ---------------------------------------------------------------- per oracle runs
    a("## 2. Próba sekwencyjna 2026-11-09 — przebieg per Oracle i generator")
    a("")
    a("Kolejność etapów pochodzi z `search.order` w konfiguracji i z numerów etapów zapisanych w `state.json` "
      "(`stages.<i>.family`, czas z mtime `stage<i>_<rodzina>.json`). Nie wynika z kolejności list przyjętych i "
      "pominiętych. Logi konsoli tej próby nie zostały zachowane (brak dowodu w tej formie). Plany każdej fazy "
      "odtworzono kodem i porównano z hashami planów w checkpoincie (kolumna „Plan = zapis”).")
    a("")
    tot = {}
    for o, run in seq.items():
        a(f"### {o}")
        a("")
        if run.get("status") == "MISSING":
            a("Brak checkpointu (brak dowodu).")
            a("")
            continue
        a(f"Katalog `{run['dir']}`; status **{run['status']}** (technicznie ukończony, nie ocena metryki); start "
          f"{run['created']}, koniec {run['updated']}; czas sesji {run['wall_s_session']:.0f} s; szczyt RSS "
          f"{run['peak_rss_gb']} GB; odczyt danych {json.dumps(run['data_ranges_read'])}; maska "
          f"`{run['mask']['mask_hash']}` (bloki {run['mask']['block_edges']}).")
        a("")
        a("| Etap | Generator | Plan = zapis | Liczności | Zakres parametrów w próbie | Wyjścia | BASE+ przed → po | "
          "Wynik | Czas |")
        a("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for s in run["stages"]:
            b = s["best"] or {}
            if s["status"] == "ACCEPTED":
                res = (f"PRZYJĘTA kolumna `{b.get('best_output')}` konfiguracji {json.dumps(b.get('params'))} "
                       f"(faza {b.get('phase')}; score {_fmt(b.get('score'))}, confirm {_fmt(b.get('confirm_score'))},"
                       f" maks. null {_fmt(s['null_max'])})")
            else:
                res = (f"POMINIĘTY (powód z checkpointu): {s['reason']}. Najlepsza: {json.dumps(b.get('params'))} `{b.get('best_output')}` "
                       f"(faza {b.get('phase')})")
            bp0 = len(s["base_plus_before"])
            a(f"| {s['stage']} | {s['family']} | {'tak' if s['plan_replay_match'] else ('NIE' if s['plan_replay_match'] is False else 'nie sprawdzono')}"
              f" ({', '.join(f'{k} {v['planned']}' for k, v in s['plans'].items())}) | {_counts_str(s)} | "
              f"{s['param_range']} | kolumn na konfigurację: {'/'.join(map(str, s['outputs_per_config']))}; wybór: 1 kolumna | "
              f"BASE + stan + kolumny zaakceptowane: {bp0} → {len(s['base_plus_after'])} "
              f"({', '.join('`' + c + '`' for c in s['base_plus_after']) or '—'}) | {res} | "
              f"≈{s['wall_s_approx']:.0f} s ściany (referencja {s['reference_seconds']:.0f} s; generacja Σ "
              f"{s['gen_s_sum']:.0f} s, probe Σ {s['probe_s_sum']:.0f} s wątkowo); koniec {s['t_end']} |")
        a("")
        tot[o] = sum(s["evaluated"] for s in run["stages"])
    # reconciliation
    a("### Uzgodnienie liczby ocen")
    a("")
    a("| Oracle | Generator × etapy | Konfiguracje na generator | Suma ocen | `candidates_evaluated` w state.json |")
    a("| --- | --- | --- | --- | --- |")
    for o, run in seq.items():
        if run.get("status") == "MISSING":
            continue
        per = sorted({s["evaluated"] for s in run["stages"]})
        a(f"| {o} | {len(run['stages'])} | {'/'.join(map(str, per))} | {tot[o]} | {run['candidates_evaluated']} |")
    keys = {o: {(s["family"], r["key"]) for s in run["stages"] for r in s["records"]}
            for o, run in seq.items() if run.get("status") != "MISSING"}
    if len(keys) == 2:
        k0, k1 = keys.values()
        a(f"| razem | | | {sum(tot.values())} | unikalnych konfiguracji w obu: {len(k0 | k1)}, wspólnych {len(k0 & k1)} "
          f"(faza random identyczna w obu: 9 × 200 = 1800; reszta to przypadkowe zbieżności faz refine) |")
    a("")
    a("Poprzedni raport ([`feature_generators_correction_20261109.md`](feature_generators_correction_20261109.md)) "
      "podawał „2664 kandydatów na Oracle”. To 9 generatorów × 296 konfiguracji, oceniane osobno dla każdego Oracle'a.")
    a("")

    # ---------------------------------------------------------------- lgbm pilot
    a("## 3. Pilot LGBM 2026-11-08 (historyczny, korzystał z holdoutu)")
    a("")
    a("Kod: `src/trilevel_v1/featgen/experiments/lgbm_pilot_search.py` (wtedy `featgen/search.py`, commit 537b0b6), "
      "config z tamtego commitu (`search.rounds` 3, `column_budget_per_family` 48, `finalists_per_round` 8, "
      "`min_rel_improvement` 0,002, `min_blocks_improved` 3, seed 37).")
    a("")
    a("- **Proponowanie:** czysta lista losowa (`registry.sample`, NumPy `default_rng([37, runda, rodzina])`). "
      "W każdej rundzie i rodzinie ⌊48 / liczba wyjść⌋ konfiguracji: MA, BB, KC, STOCH po 48; MACD i CHAIKIN po 24; "
      "ADX 9; VP i RP po 6. Bez adaptacji, bez refine. Każda runda losuje od nowa.")
    a("- **Kolejność:** brak sekwencji generatorów. Wszystkie rodziny w każdej rundzie, wybór jednej grupy wyjść na "
      "rundę (finaliści po score proxy → OOF LightGBM).")
    a("- **Wymóg rozgrzewki:** konfiguracje z rozgrzewką > burn-in były odrzucane (`REJECTED_WARMUP`). Reguła "
      "zastąpiona 2026-11-09.")
    a("- **Holdout:** walidacja zaakceptowanego zestawu na wierszach 2026-08-01 … 2026-09-15 tabeli `full`, "
      "opublikowana. Selekcja rund używała tylko development, ale pilot jako całość czytał holdout, a VP/RP miały "
      "`half_life ≤ 2160` i semantykę `ma-2.0`. **Do powtórzenia wyłącznie na development** (nie uruchomiono).")
    a("")
    for o, run in lgbm.items():
        if run.get("status") == "MISSING":
            a(f"### {o}: brak checkpointu")
            continue
        a(f"### {o} — `{run['dir']}`, status {run['status']}, {run['candidates_evaluated']} ocen "
          f"({len(run['rounds'])} rundy × {run['rounds'][0]['planned']}), {run['created']} … {run['updated']}")
        a("")
        a("| Generator | " + " | ".join(f"Runda {rd['round']}: zapl. / OK / odrzucone rozgrzewka / kolumny (zdegen.)"
                                          f" / finaliści+kontrole" for rd in run["rounds"]) + " |")
        a("| --- |" + " --- |" * len(run["rounds"]))
        for fam in GEN_IMPL:
            cells = []
            for rd in run["rounds"]:
                p = rd["per_family"][fam]
                cells.append(f"{p['planned']} / {p['status'].get('OK', 0)} / {p['status'].get('REJECTED_WARMUP', 0)}"
                             f" / {p['columns']} ({p['column_status'].get('DEGENERATE', 0)}) / "
                             f"{p['finalists']}+{p['controls']}")
            a(f"| {fam} | " + " | ".join(cells) + " |")
        a("")
        a("| Runda | Przyjęta grupa (LightGBM OOF) |")
        a("| --- | --- |")
        for rd in run["rounds"]:
            acc = rd["accepted"]
            a(f"| {rd['round']} | " + (f"{acc['family']} {json.dumps(acc['params'])} (OOF {_fmt(acc['rel_improvement_oof'])}, "
                                       f"proxy {_fmt(acc['proxy_score'])})" if acc else "brak") + " |")
        a("")
    a("Wcześniejszy, przerwany przebieg pilota z mieszanym hashem kodu (`data/results/featgen/"
      "search_superseded_pilot0_mixed_code_hash/`) był unieważniony już 2026-11-08 i nie jest tu liczony.")
    a("")
    a("## 4. Status wyników")
    a("")
    a("- Próba sekwencyjna: development, metryka tymczasowa, 2 z 25 Oracle'i. Nie jest obowiązującym zestawem cech.")
    a("- Pilot LGBM: korzystał z holdoutu, więc nieobowiązujący. Potrzebne powtórzenie fitów/selekcji wyłącznie na "
      "development, po decyzjach o metryce. Nie uruchamiano go w tym zadaniu.")
    a("- Holdout (2026-08-01 … teraz) nie był ponownie otwierany. Granica nie została przesunięta.")
    a("")
    OUT_MD.write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    cfg = registry.config()
    seq = seq_inventory(cfg)
    lgbm = lgbm_inventory()
    man = export(seq, lgbm)
    report(cfg, seq, lgbm, man)
    for o, r in seq.items():
        for s in r.get("stages", []):
            print(o, s["stage"], s["family"], s["status"], "plan match", s["plan_replay_match"])
    print("wrote", OUT_MD, "and", OUT_DIR)


if __name__ == "__main__":
    main()
