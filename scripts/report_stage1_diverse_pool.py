"""Report comparing diverse Phase-1 pools (D1 diverse_top, D2 random_start) against Old, New2, Exp2, Exp3."""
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


def summarize(div_dir: Path, ref_dir: Path, stu_ref_dir: Path, stu_div_dir: Path):
    plan = read_json(PAIRS_DIR / "plan.json")
    trials, seeds = plan["experiment"]["trials"], plan["experiment"]["seeds"]

    rows = []
    for t in trials:
        for s in seeds:
            d = read_json(div_dir / f"{t}_s{s}.json")
            r = read_json(ref_dir / f"{t}_s{s}.json")
            if d and r:
                rows.append((t, s, r, d))
    print(f"=== DIVERSE POOL CPU ABLATION: {len(rows)}/24 pairs ===")
    if not rows:
        return

    # 1. Bit-identity of shared base stages
    max_probe_diff = max(abs(d["probe"]["base_mean_ce_control"] - r["probe"]["base_mean_ce_control"]) for _, _, r, d in rows)
    max_large_diff = max(abs(d["base_large_mean_ce_control"] - r["base_large_mean_ce_control"]) for _, _, r, d in rows)
    print(f"Bit-identity check: base_probe_diff={max_probe_diff:.3e}, base_large_diff={max_large_diff:.3e}")

    # 2. Accepted sets & columns
    print("\n--- Sets, columns, and Phase 2 wall time (24 pairs) ---")
    for label, get_sets, get_cols, get_time in [
        ("Stara (stara pula + bloki)",
         lambda r, d: r["archived_counts"]["old_sets"],
         lambda r, d: r["probe"]["final_bp"]["old"]["columns"],
         lambda r, d: None),
        ("Nowa 2-etap (nowa pula + 16 fin.)",
         lambda r, d: r["archived_counts"]["new_2stage_sets"],
         lambda r, d: r["probe"]["final_bp"]["new_2stage"]["columns"],
         lambda r, d: None),
        ("Eksp. 2 (nowa pula klony + pełna 24k)",
         lambda r, d: len(r["exp2_new_full"]["accepted"]),
         lambda r, d: r["exp2_new_full"]["columns"],
         lambda r, d: r["exp2_new_full"]["wall_s"]),
        ("Eksp. 3 (stara pula + pełna 24k)",
         lambda r, d: len(r["exp3_old_pool_new_phase2"]["accepted"]),
         lambda r, d: r["exp3_old_pool_new_phase2"]["columns"],
         lambda r, d: r["exp3_old_pool_new_phase2"]["wall_s"]),
        ("D1 (nowa pula diverse_top + pełna 24k)",
         lambda r, d: len(d["d1_diverse_mult"]["accepted"]),
         lambda r, d: d["d1_diverse_mult"]["columns"],
         lambda r, d: d["d1_diverse_mult"]["wall_s"]),
        ("D2 (tylko 32 losowe + pełna 24k)",
         lambda r, d: len(d["d2_rand_start"]["accepted"]),
         lambda r, d: d["d2_rand_start"]["columns"],
         lambda r, d: d["d2_rand_start"]["wall_s"]),
    ]:
        sa = [get_sets(r, d) for _, _, r, d in rows]
        ca = [get_cols(r, d) for _, _, r, d in rows]
        ta = [get_time(r, d) for _, _, r, d in rows if get_time(r, d) is not None]
        tstr = f" | rounds mean={np.mean(ta):5.1f}s med={np.median(ta):5.1f}s" if ta else ""
        print(f"  {label:<40}: sets {np.mean(sa):5.2f} (med {np.median(sa):4.1f}) | cols {np.mean(ca):5.1f} (med {np.median(ca):5.1f}){tstr}")

    # 3. Independent full-validation GBDT probe (seed 46)
    base_ce = np.array([d["probe"]["base_mean_ce_control"] for _, _, _, d in rows])
    ce_map = {
        "old": np.array([r["probe"]["final_bp"]["old"]["mean_ce_control"] for _, _, r, _ in rows]),
        "new2": np.array([r["probe"]["final_bp"]["new_2stage"]["mean_ce_control"] for _, _, r, _ in rows]),
        "exp2": np.array([r["probe"]["final_bp"]["exp2_new_full"]["mean_ce_control"] for _, _, r, _ in rows]),
        "exp3": np.array([r["probe"]["final_bp"]["exp3_old_pool"]["mean_ce_control"] for _, _, r, _ in rows]),
        "d1": np.array([d["probe"]["final_bp"]["d1_diverse_mult"]["mean_ce_control"] for _, _, _, d in rows]),
        "d2": np.array([d["probe"]["final_bp"]["d2_rand_start"]["mean_ce_control"] for _, _, _, d in rows]),
    }
    print("\n--- Independent full-validation GBDT CE (seed 46, n=24) ---")
    for k, lbl in [
        ("old", "Stara (old pool + bloki)"),
        ("new2", "Nowa 2-etap"),
        ("exp2", "Eksp. 2 (nowa pula klony + 24k)"),
        ("exp3", "Eksp. 3 (stara pula + 24k)"),
        ("d1", "D1 (nowa pula diverse_top + 24k)"),
        ("d2", "D2 (tylko 32 losowe + 24k)"),
    ]:
        arr = ce_map[k]
        rel = (base_ce - arr) / base_ce * 100.0
        n_worse_base = int((arr > base_ce).sum())
        print(f"  {lbl:<36}: mean={arr.mean():.5f} med={np.median(arr):.5f} | vs BASE25 {rel.mean():+.2f}% (med {np.median(rel):+.2f}%) | >base={n_worse_base}")

    print("\n--- Pairwise probe CE ---")
    for a, b, desc in [
        ("d1", "exp2", "D1 (diverse) vs Eksp. 2 (klony)"),
        ("d1", "exp3", "D1 (diverse) vs Eksp. 3 (stara pula)"),
        ("d1", "old", "D1 (diverse) vs Stara"),
        ("d1", "d2", "D1 (diverse TPE) vs D2 (tylko losowe)"),
        ("d2", "exp3", "D2 (tylko losowe) vs Eksp. 3 (stara pula)"),
    ]:
        diff = ce_map[a] - ce_map[b]
        wins = int((diff < 0).sum())
        p = wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0
        print(f"  {desc:<44}: wins={wins:2d}/{len(diff)}, mean_diff={diff.mean():+.5f}, med={np.median(diff):+.5f}, p={p:.4f}")

    # 4. Pool quality on probe (Round 1)
    print("\n--- Phase 1 pool quality on independent probe (seed 46, Round 1) ---")
    for lbl, getter in [
        ("Stara pula (bloki + stary budżet)", lambda r, d: r["probe"]["pool_old"]),
        ("Nowa pula (klony top-8)", lambda r, d: r["probe"]["pool_new"]),
        ("D1 (nowa pula diverse_top)", lambda r, d: d["probe"]["pool_d1"]),
        ("D2 (tylko 32 losowe)", lambda r, d: d["probe"]["pool_d2"]),
    ]:
        mx = np.mean([getter(r, d)["max_score"] for _, _, r, d in rows])
        t5 = np.mean([getter(r, d)["top5_mean"] for _, _, r, d in rows])
        t10 = np.mean([getter(r, d)["top10_mean"] for _, _, r, d in rows])
        print(f"  {lbl:<36}: max={mx:.5f} | top5={t5:.5f} | top10={t10:.5f}")

    # 5. Accepted families
    print("\n--- Families accepted across 24 runs ---")
    for lbl, getter in [
        ("Eksp. 2", lambda r, d: r["exp2_new_full"]["accepted"]),
        ("Eksp. 3", lambda r, d: r["exp3_old_pool_new_phase2"]["accepted"]),
        ("D1", lambda r, d: d["d1_diverse_mult"]["accepted"]),
        ("D2", lambda r, d: d["d2_rand_start"]["accepted"]),
    ]:
        c = Counter(a["family"] for _, _, r, d in rows for a in getter(r, d))
        print(f"  {lbl:<8}: total={sum(c.values()):3d} | " + ", ".join(f"{f}:{c[f]}" for f in FAMILY_LABELS))

    # 6. GPU Students comparison (all 6 variants if present)
    variants = [
        ("old", "Stara", lambda t, s: ROOT / plan["controls"][f"{t}_{s}"] if f"{t}_{s}" in plan["controls"] else PAIRS_DIR / "control" / t / f"s{s}/result.json"),
        ("new2", "Nowa 2-etap", lambda t, s: PAIRS_DIR / "new" / t / f"s{s}/result.json"),
        ("exp2", "Eksp. 2 (klony)", lambda t, s: stu_ref_dir / "exp2_new_full" / t / f"s{s}/result.json"),
        ("exp3", "Eksp. 3 (stara pula)", lambda t, s: stu_ref_dir / "exp3_old_pool_new_phase2" / t / f"s{s}/result.json"),
        ("d1", "D1 (diverse_top)", lambda t, s: stu_div_dir / "d1_diverse_mult" / t / f"s{s}/result.json"),
        ("d2", "D2 (losowe 32)", lambda t, s: stu_div_dir / "d2_rand_start" / t / f"s{s}/result.json"),
    ]
    stu = {k: {f"{t}_{s}": read_json(fn(t, s)) for t in trials for s in seeds} for k, _, fn in variants}
    d1_done = sum(1 for r in stu["d1"].values() if r and r.get("complete"))
    d2_done = sum(1 for r in stu["d2"].values() if r and r.get("complete"))
    if d1_done == 0 and d2_done == 0:
        print(f"\n(No GPU Student results yet in {stu_div_dir})")
        return

    print(f"\n=== GPU STUDENT RESULTS (D1={d1_done}/24, D2={d2_done}/24) ===")
    for k, lbl, _ in variants:
        done = [r for r in stu[k].values() if r and r.get("complete")]
        if not done:
            continue
        adm = [r for r in done if r["admissible"]]
        sqns = [r["value"] for r in adm]
        vces = [c for r in done if (c := validation_ce(r)) is not None]
        es_ces = [c for r in done if (c := best_es_ce(r)) is not None]
        blowups = sum(1 for r in done for f in r.get("folds", []) if f.get("validation_ce", 0) > 1.10)
        val_pnls = [f["val"]["pnl_usd"] for r in adm for f in r["folds"]]
        both = [(stu[k][f"{t}_42"]["value"], stu[k][f"{t}_43"]["value"])
                for t in trials
                if stu[k][f"{t}_42"] and stu[k][f"{t}_42"]["admissible"]
                and stu[k][f"{t}_43"] and stu[k][f"{t}_43"]["admissible"]]
        spread = [abs(a - b) for a, b in both]
        rho = spearmanr([a for a, _ in both], [b for _, b in both]).statistic if len(both) >= 3 else float("nan")
        print(f"\n  {lbl} (done={len(done)}/24, adm={len(adm)}/{len(done)}, pos={sum(x>0 for x in sqns)}/{len(sqns)}):")
        if sqns:
            print(f"    SQN: mean={np.mean(sqns):+.3f} med={np.median(sqns):+.3f} min={min(sqns):+.3f} max={max(sqns):+.3f} | ValPnL/fold={np.mean(val_pnls):+.1f} USDC")
        if both:
            print(f"    Stability (n={len(both)}): spread mean={np.mean(spread):.3f} med={np.median(spread):.3f} | Spearman={rho:+.3f}")
        if es_ces or vces:
            vc_s = f"{np.mean(vces):.4f} (med {np.median(vces):.4f}, n={len(vces)}, blowups>1.10={blowups})" if vces else "N/A"
            print(f"    Best ES CE={np.mean(es_ces):.4f} | Val CE={vc_s}")

    # Common Oracles across active variants (at least old, new2, exp2, exp3, d1)
    active_keys = [k for k, _, _ in variants if sum(1 for r in stu[k].values() if r and r.get("complete")) == 24]
    common_oracles = [t for t in trials if all(stu[k][f"{t}_{s}"]["admissible"] for k in active_keys for s in seeds)]
    if len(common_oracles) >= 3:
        print(f"\n--- Seed stability on common Oracles across {active_keys} (n={len(common_oracles)}: {common_oracles}) ---")
        for k in active_keys:
            s42 = np.array([stu[k][f"{t}_42"]["value"] for t in common_oracles])
            s43 = np.array([stu[k][f"{t}_43"]["value"] for t in common_oracles])
            sp = np.abs(s42 - s43)
            print(f"  {k:<6}: mean={(s42.mean()+s43.mean())/2:+.3f}, spread mean={sp.mean():.3f} med={np.median(sp):.3f}, Spearman={spearmanr(s42, s43).statistic:+.3f}")

    # Pairwise SQN & Val CE comparisons for D1 (and D2 if present)
    print("\n--- Pairwise Student comparisons ---")
    for a, b in [("d1", "exp2"), ("d1", "new2"), ("d1", "exp3"), ("d1", "old"), ("d1", "d2"), ("d2", "exp3"), ("d2", "old")]:
        pairs_sqn, pairs_vce = [], []
        for t in trials:
            for s in seeds:
                ra, rb = stu[a].get(f"{t}_{s}"), stu[b].get(f"{t}_{s}")
                if not ra or not rb:
                    continue
                if ra.get("admissible") and rb.get("admissible"):
                    pairs_sqn.append((ra["value"], rb["value"]))
                va, vb = validation_ce(ra), validation_ce(rb)
                if va is not None and vb is not None:
                    pairs_vce.append((va, vb))
        if not pairs_sqn:
            continue
        xa, xb = np.array(pairs_sqn).T
        d = xa - xb
        p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
        vstr = ""
        if pairs_vce:
            ca, cb = np.array(pairs_vce).T
            cd = ca - cb
            vp = wilcoxon(cd).pvalue if np.any(cd != 0) else 1.0
            vstr = f" | ValCE {ca.mean():.4f} vs {cb.mean():.4f} (wins={(cd<0).sum()}/{len(cd)}, p={vp:.4f})"
        print(f"  {a:<4} vs {b:<4} (n={len(d):2d}): SQN {xa.mean():+.3f} vs {xb.mean():+.3f} (diff={d.mean():+.3f}, med={np.median(d):+.3f}, wins={(d>0).sum()}/{len(d)}, p={p:.4f}){vstr}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--diverse-dir", default="stage1_diverse_pool_1")
    p.add_argument("--ref-dir", default="stage1_ablation_1")
    p.add_argument("--student-ref-dir", default="stage1_selector_ablation_1")
    p.add_argument("--student-diverse-dir", default="stage1_diverse_pool_students_1")
    args = p.parse_args()
    summarize(
        ROOT / ".cache/selector_replay" / args.diverse_dir,
        ROOT / ".cache/selector_replay" / args.ref_dir,
        ROOT / "data/results/trilevel" / args.student_ref_dir,
        ROOT / "data/results/trilevel" / args.student_diverse_dir,
    )


if __name__ == "__main__":
    main()
