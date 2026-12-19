"""Summary report for stage1_selector_pairs_1 CPU ablations (Experiments 1-3) and GPU Student evaluations."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
PAIRS_DIR = ROOT / "data/results/trilevel/stage1_selector_pairs_1"

FAMILY_LABELS = {
    "RP": "Profil reakcji ceny",
    "VP": "Profil wolumenu",
    "ADX": "ADX",
    "MACD": "MACD",
    "CHAIKIN": "Chaikin",
    "KC": "Kanały Keltnera",
    "BB": "Wstęgi Bollingera",
    "STOCH": "Stochastic",
    "MA": "Średnie ruchome",
}


def read_json(path: Path):
    return json.loads(path.read_bytes()) if path.exists() else None


def validation_ce(record: dict | None):
    if not record:
        return None
    folds = record.get("folds") or []
    if len(folds) != 3 or any("validation_ce" not in f for f in folds):
        return None
    return float(np.average([f["validation_ce"] for f in folds], weights=[f["validation_rows"] for f in folds]))


def best_es_ce(record: dict | None):
    if not record:
        return None
    folds = record.get("folds") or []
    if len(folds) != 3:
        return None
    vals = []
    for f in folds:
        hist = f.get("history") or []
        if not hist or "early_stopping_ce" not in hist[0]:
            return None
        vals.append(min(h["early_stopping_ce"] for h in hist))
    return float(np.mean(vals))


def first_divergence_round(new2_rounds: list[dict], exp2_rounds: list[dict]) -> int | None:
    """First round index (1-based) where full-pool chose a different candidate or stop than two-stage."""
    n = min(len(new2_rounds), len(exp2_rounds))
    for i in range(n):
        if new2_rounds[i]["best"] != exp2_rounds[i]["best"]:
            return i + 1
    if len(new2_rounds) != len(exp2_rounds):
        return n + 1
    return None


def summarize_cpu(ab_dir: Path, plan: dict) -> dict:
    exp = plan["experiment"]
    trials, seeds = exp["trials"], exp["seeds"]
    rows = []
    for name in trials:
        for seed in seeds:
            p = ab_dir / f"{name}_s{seed}.json"
            rec = read_json(p)
            if not rec:
                continue
            old_res = read_json(ROOT / rec["old_result"])
            new_res = read_json(ROOT / rec["new_result"])
            old_r = read_json((ROOT / rec["old_result"]).parent / "selection/rounds.json")
            new_r = read_json((ROOT / rec["new_result"]).parent / "selection/rounds.json")
            rows.append(dict(name=name, seed=seed, ab=rec, old_res=old_res, new_res=new_res,
                             old_r=old_r, new_r=new_r))
    print(f"=== CPU ABLATIONS: {len(rows)}/24 pairs loaded from {ab_dir} ===")
    if not rows:
        return {}

    # 0. Bit-identity checks
    max_r1 = max(r["ab"]["exp2_new_full"]["r1_max_abs_diff"] for r in rows)
    max_stop = max(r["ab"]["exp1_stop_audit"]["max_finalist_abs_diff"] for r in rows)
    print(f"Bit-identity check: max_r1_diff={max_r1:.3e}, max_stop_finalist_diff={max_stop:.3e}")

    # 1. Experiment 1: Missed candidates at stopping round
    e1 = [r["ab"]["exp1_stop_audit"] for r in rows]
    n_premature = sum(1 for x in e1 if x["n_missed_above_threshold"] > 0)
    missed_counts = [x["n_missed_above_threshold"] for x in e1]
    best_missed_pos = [x["best_missed_score"] for x in e1 if x["n_missed_above_threshold"] > 0]
    ranks_pos = [x["best_missed_initial_rank"] for x in e1 if x["n_missed_above_threshold"] > 0 and x["best_missed_initial_rank"] is not None]
    print(f"\n--- Experiment 1: Missed candidates at stopping round of `new` (24 runs) ---")
    print(f"Premature stops (non-finalist > 0.0002 on large): {n_premature}/{len(rows)}")
    print(f"Total missed > thr per run: median={np.median(missed_counts):.1f}, mean={np.mean(missed_counts):.2f}, max={max(missed_counts)}")
    if best_missed_pos:
        print(f"Among premature stops: best_missed median={np.median(best_missed_pos):+.5f}, max={max(best_missed_pos):+.5f}")
    if ranks_pos:
        print(f"Initial (small-sample) rank of best missed winner: median={np.median(ranks_pos):.1f}, min={min(ranks_pos)}, max={max(ranks_pos)}")

    # 2. Experiment 2 & 3: Rounds, sets, columns, divergence
    div_rounds = [first_divergence_round(r["new_r"]["rounds"], r["ab"]["exp2_new_full"]["rounds"]) for r in rows]
    same_exp2 = sum(1 for r in rows if r["ab"]["exp2_same_as_new2"])
    print(f"\n--- Experiments 2 & 3: Accepted sets and columns (24 runs) ---")
    print(f"Exp 2 identical to new_2stage: {same_exp2}/{len(rows)} | first divergence round: {Counter(div_rounds)}")
    for label, sets_arr, cols_arr in [
        ("Stara (old pool + bloki)",
         [len(r["old_r"]["accepted"]) for r in rows],
         [r["old_res"]["selection"]["columns"] for r in rows]),
        ("Nowa dwuetapowa (new pool + 2-stage)",
         [len(r["new_r"]["accepted"]) for r in rows],
         [r["new_res"]["selection"]["columns"] for r in rows]),
        ("Eksp. 2 (new pool + pełna rozpr. 24k)",
         [len(r["ab"]["exp2_new_full"]["accepted"]) for r in rows],
         [r["ab"]["exp2_new_full"]["columns"] for r in rows]),
        ("Eksp. 3 (old pool + pełna rozpr. 24k)",
         [len(r["ab"]["exp3_old_pool_new_phase2"]["accepted"]) for r in rows],
         [r["ab"]["exp3_old_pool_new_phase2"]["columns"] for r in rows]),
    ]:
        print(f"  {label:<38}: sets mean={np.mean(sets_arr):5.2f} med={np.median(sets_arr):4.1f} [{min(sets_arr):2d}..{max(sets_arr):2d}] | "
              f"cols mean={np.mean(cols_arr):5.1f} med={np.median(cols_arr):5.1f}")

    # 3. Independent full-validation probe (seed 46)
    with_probe = [r for r in rows if r["ab"].get("probe")]
    if with_probe:
        print(f"\n--- Independent full-validation probe (seed 46, n={len(with_probe)}) ---")
        base_ce = np.array([r["ab"]["probe"]["base_mean_ce_control"] for r in with_probe])
        ce_map = {}
        for k, label in [
            ("old", "Stara (old pool + bloki)"),
            ("new_2stage", "Nowa dwuetapowa"),
            ("exp2_new_full", "Eksp. 2 (new pool + pełna 24k)"),
            ("exp3_old_pool", "Eksp. 3 (old pool + pełna 24k)"),
        ]:
            arr = np.array([r["ab"]["probe"]["final_bp"][k]["mean_ce_control"] for r in with_probe])
            ce_map[k] = arr
            rel = (base_ce - arr) / base_ce * 100.0
            print(f"  {label:<34}: mean CE={arr.mean():.5f} med={np.median(arr):.5f} | rel gain vs BASE25 mean={rel.mean():+.2f}% med={np.median(rel):+.2f}%")

        for a, b, desc in [
            ("new_2stage", "old", "Nowa dwuetapowa vs Stara"),
            ("exp2_new_full", "new_2stage", "Eksp. 2 (pełna) vs Nowa dwuetapowa"),
            ("exp2_new_full", "exp3_old_pool", "Eksp. 2 (nowa pula) vs Eksp. 3 (stara pula)"),
            ("exp3_old_pool", "old", "Eksp. 3 (rozpr. Faza 2) vs Stara (bloki Faza 2)"),
        ]:
            diff = ce_map[a] - ce_map[b]  # negative = a is better (lower CE)
            wins = int((diff < 0).sum())
            p = wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0
            print(f"  Pairwise probe CE {desc:<48}: wins={wins:2d}/{len(diff)}, mean_diff={diff.mean():+.5f}, med_diff={np.median(diff):+.5f}, Wilcoxon p={p:.4f}")

        # Phase 1 pool quality comparison on independent probe
        print(f"\n--- Phase 1 pool quality on independent full-val probe (seed 46, n={len(with_probe)}) ---")
        for metric, label in [("max_score", "Najlepszy kandydat w puli"),
                              ("top5_mean", "Średnia top-5 puli"),
                              ("top10_mean", "Średnia top-10 puli"),
                              ("n_above_thr", "Liczba kandydatów > 0.0002")]:
            o = np.array([r["ab"]["probe"]["pool_old"][metric] for r in with_probe])
            n = np.array([r["ab"]["probe"]["pool_new"][metric] for r in with_probe])
            wins = int((n > o).sum())
            print(f"  {label:<28}: old={o.mean():.5f} (med {np.median(o):.5f}) | new={n.mean():.5f} (med {np.median(n):.5f}) | new>old={wins}/{len(o)}")

        print("\n  Per-family max score on independent probe (old pool vs new pool):")
        fams = list(FAMILY_LABELS)
        for f in fams:
            o = np.array([r["ab"]["probe"]["pool_old"]["family_max"][f] for r in with_probe])
            n = np.array([r["ab"]["probe"]["pool_new"]["family_max"][f] for r in with_probe])
            wins = int((n > o).sum())
            print(f"    {FAMILY_LABELS[f]:<22} ({f:<7}): old={o.mean():+.5f} new={n.mean():+.5f} diff={(n-o).mean():+.5f} | new>old={wins:2d}/{len(o)}")

    # Accepted families breakdown across all 4 variants
    print("\n--- Families accepted across 24 runs ---")
    for label, getter in [
        ("Stara", lambda r: r["old_r"]["accepted"]),
        ("Nowa 2-etap", lambda r: r["new_r"]["accepted"]),
        ("Eksp. 2", lambda r: r["ab"]["exp2_new_full"]["accepted"]),
        ("Eksp. 3", lambda r: r["ab"]["exp3_old_pool_new_phase2"]["accepted"]),
    ]:
        c = Counter(a["family"] for r in rows for a in getter(r))
        print(f"  {label:<12}: total={sum(c.values()):3d} | " + ", ".join(f"{f}:{c[f]}" for f in FAMILY_LABELS))

    return {"rows": rows}


def summarize_students(student_dir: Path, plan: dict):
    if not student_dir.exists():
        print(f"\n(Student results directory not found yet: {student_dir})")
        return
    exp = plan["experiment"]
    trials, seeds = exp["trials"], exp["seeds"]
    variants = ["old", "new_2stage", "exp2_new_full", "exp3_old_pool_new_phase2"]
    vlabels = {
        "old": "Stara (stara pula + bloki)",
        "new_2stage": "Nowa dwuetapowa",
        "exp2_new_full": "Eksp. 2 (nowa pula + pełna 24k)",
        "exp3_old_pool_new_phase2": "Eksp. 3 (stara pula + pełna 24k)",
    }
    records = {v: {} for v in variants}
    for name in trials:
        for seed in seeds:
            key = f"{name}_{seed}"
            old_p = ROOT / plan["controls"][key] if key in plan["controls"] else PAIRS_DIR / "control" / name / f"s{seed}/result.json"
            new_p = PAIRS_DIR / "new" / name / f"s{seed}/result.json"
            records["old"][key] = read_json(old_p)
            records["new_2stage"][key] = read_json(new_p)
            for v in ("exp2_new_full", "exp3_old_pool_new_phase2"):
                records[v][key] = read_json(student_dir / v / name / f"s{seed}/result.json")

    counts = {v: sum(1 for r in records[v].values() if r and r.get("complete")) for v in variants}
    print(f"\n=== GPU STUDENT RESULTS ({counts}) ===")
    if counts["exp2_new_full"] == 0 and counts["exp3_old_pool_new_phase2"] == 0:
        return

    for v in variants:
        done = [r for r in records[v].values() if r and r.get("complete")]
        adm = [r for r in done if r["admissible"]]
        sqns = [r["value"] for r in adm]
        es_ces = [c for r in done if (c := best_es_ce(r)) is not None]
        val_ces = [c for r in done if (c := validation_ce(r)) is not None]
        s42 = [records[v][f"{t}_42"]["value"] for t in trials if records[v].get(f"{t}_42") and records[v][f"{t}_42"]["admissible"]]
        s43 = [records[v][f"{t}_43"]["value"] for t in trials if records[v].get(f"{t}_43") and records[v][f"{t}_43"]["admissible"]]
        both = [(records[v][f"{t}_42"]["value"], records[v][f"{t}_43"]["value"])
                for t in trials
                if records[v].get(f"{t}_42") and records[v][f"{t}_42"]["admissible"]
                and records[v].get(f"{t}_43") and records[v][f"{t}_43"]["admissible"]]
        spread = [abs(a - b) for a, b in both]
        rho = spearmanr([a for a, _ in both], [b for _, b in both]).statistic if len(both) >= 3 else float("nan")
        print(f"\n  {vlabels[v]}:")
        print(f"    done={len(done)}/24, adm={len(adm)}/{len(done)}, pos_SQN={sum(x>0 for x in sqns)}/{len(sqns)}")
        if sqns:
            print(f"    SQN all: mean={np.mean(sqns):+.3f}, med={np.median(sqns):+.3f} | s42 mean={np.mean(s42):+.3f} (n={len(s42)}), s43 mean={np.mean(s43):+.3f} (n={len(s43)})")
        if both:
            print(f"    Seed stability (n={len(both)}): abs_diff med={np.median(spread):.3f} mean={np.mean(spread):.3f}, Spearman={rho:+.3f}")
        if es_ces:
            print(f"    Best ES CE (n={len(es_ces)}): mean={np.mean(es_ces):.5f}, med={np.median(es_ces):.5f}")
        if val_ces:
            print(f"    Val CE (n={len(val_ces)}):     mean={np.mean(val_ces):.5f}, med={np.median(val_ces):.5f}")

    # Pairwise SQN comparisons on common admissible pairs
    print("\n--- Pairwise Student SQN comparisons ---")
    for a, b in [
        ("new_2stage", "old"),
        ("exp2_new_full", "new_2stage"),
        ("exp2_new_full", "old"),
        ("exp3_old_pool_new_phase2", "old"),
        ("exp2_new_full", "exp3_old_pool_new_phase2"),
    ]:
        pairs = []
        for t in trials:
            for s in seeds:
                k = f"{t}_{s}"
                ra, rb = records[a].get(k), records[b].get(k)
                if ra and rb and ra.get("admissible") and rb.get("admissible"):
                    pairs.append((k, ra["value"], rb["value"]))
        if not pairs:
            continue
        va = np.array([x[1] for x in pairs])
        vb = np.array([x[2] for x in pairs])
        d = va - vb
        p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
        print(f"  {a:<24} vs {b:<24} (n={len(pairs):2d}): "
              f"mean {va.mean():+.3f} vs {vb.mean():+.3f} (diff={d.mean():+.3f}, med={np.median(d):+.3f}), "
              f"wins={(d>0).sum():2d}/{len(d)}, Wilcoxon p={p:.4f}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ablation-dir", default="stage1_ablation_1")
    p.add_argument("--student-dir", default="stage1_selector_ablation_1")
    args = p.parse_args()
    plan = read_json(PAIRS_DIR / "plan.json")
    summarize_cpu(ROOT / ".cache/selector_replay" / args.ablation_dir, plan)
    summarize_students(ROOT / "data/results/trilevel" / args.student_dir, plan)


if __name__ == "__main__":
    main()
