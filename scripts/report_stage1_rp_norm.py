"""Summary comparison of normalized RP `all` horizon (`global_plus_local_imb`) and `no_all` against D1, Exp3, Old."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
PAIRS_DIR = ROOT / "data/results/trilevel/stage1_selector_pairs_1"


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


def summarize(rp_dir: Path, d1_dir: Path, ab_dir: Path):
    plan = read_json(PAIRS_DIR / "plan.json")
    trials, seeds = plan["experiment"]["trials"], plan["experiment"]["seeds"]

    variants = [
        ("old", "Stara (old + bloki)", lambda t, s: ROOT / plan["controls"][f"{t}_{s}"] if f"{t}_{s}" in plan["controls"] else PAIRS_DIR / "control" / t / f"s{s}/result.json"),
        ("exp3", "Eksp. 3 (stara pula + 24k)", lambda t, s: ab_dir / "exp3_old_pool_new_phase2" / t / f"s{s}/result.json"),
        ("d1", "D1 (diverse_top, RP surowy)", lambda t, s: d1_dir / "d1_diverse_mult" / t / f"s{s}/result.json"),
        ("rp_norm", "D1 + RP znormalizowany (global+local_imb)", lambda t, s: rp_dir / "global_plus_local_imb" / t / f"s{s}/result.json"),
        ("no_all", "D1 + RP bez horyzontu all (21 kol.)", lambda t, s: rp_dir / "no_all" / t / f"s{s}/result.json"),
    ]
    stu = {k: {f"{t}_{s}": read_json(fn(t, s)) for t in trials for s in seeds} for k, _, fn in variants}

    # Load BASE25 CE per trial from stage1_ablation_1 to distinguish true blowups (> max(1.10, base))
    ref_cpu = ROOT / ".cache/selector_replay/stage1_ablation_1"
    base_ce = {}
    for t in trials:
        rec = read_json(ref_cpu / f"{t}_s42.json")
        if rec and rec.get("probe"):
            base_ce[t] = float(rec["probe"]["base_mean_ce_control"])

    print("=== RP NORMALIZATION GPU STUDENT SUMMARY ===")
    for k, lbl, _ in variants:
        done = [r for r in stu[k].values() if r and r.get("complete")]
        if not done:
            continue
        adm = [r for r in done if r["admissible"]]
        sqns = [r["value"] for r in adm]
        vces = [c for r in done if (c := validation_ce(r)) is not None]
        es_ces = [c for r in done if (c := best_es_ce(r)) is not None]
        blow110 = sum(1 for r in done for f in r.get("folds", []) if f.get("validation_ce", 0) > 1.10)
        blow_rel = sum(1 for t in trials for s in seeds
                       if (r := stu[k].get(f"{t}_{s}")) and r.get("complete")
                       for f in r.get("folds", [])
                       if f.get("validation_ce", 0) > max(1.10, base_ce.get(t, 1.10) + 0.05))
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
        if vces:
            print(f"    Best ES CE={np.mean(es_ces):.4f} | Val CE={np.mean(vces):.4f} (med {np.median(vces):.4f}, n={len(vces)}) | blowups>1.10={blow110} (true>{'base+0.05'}={blow_rel})")

    # Pairwise comparisons
    print("\n--- Pairwise comparisons (all 24 & RP-only 19) ---")
    div_cpu = ROOT / ".cache/selector_replay/stage1_diverse_pool_1"
    rp_keys = {f"{t}_{s}" for t in trials for s in seeds
               if any(a["family"] == "RP" for a in read_json(div_cpu / f"{t}_s{s}.json")["d1_diverse_mult"]["accepted"])}
    for subset_lbl, keys in [("ALL 24", [f"{t}_{s}" for t in trials for s in seeds]), ("RP-ONLY 19", sorted(rp_keys))]:
        print(f"\n  [{subset_lbl}]")
        for a, b in [("rp_norm", "d1"), ("no_all", "d1"), ("rp_norm", "no_all"), ("rp_norm", "exp3"), ("rp_norm", "old"), ("no_all", "exp3"), ("no_all", "old")]:
            ps, pc = [], []
            for key in keys:
                ra, rb = stu[a].get(key), stu[b].get(key)
                if not ra or not rb or not ra.get("complete") or not rb.get("complete"):
                    continue
                if ra.get("admissible") and rb.get("admissible"):
                    ps.append((ra["value"], rb["value"]))
                va, vb = validation_ce(ra), validation_ce(rb)
                if va is not None and vb is not None:
                    pc.append((va, vb))
            if not ps:
                continue
            xa, xb = np.array(ps).T
            d = xa - xb
            p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
            vstr = ""
            if pc:
                ca, cb = np.array(pc).T
                cd = ca - cb
                vp = wilcoxon(cd).pvalue if np.any(cd != 0) else 1.0
                vstr = f" | ValCE {ca.mean():.4f} vs {cb.mean():.4f} (wins={(cd<0).sum()}/{len(cd)}, p={vp:.4f})"
            print(f"    {a:<8} vs {b:<8} (n={len(d):2d}): SQN {xa.mean():+.3f} vs {xb.mean():+.3f} (diff={d.mean():+.3f}, med={np.median(d):+.3f}, wins={(d>0).sum()}/{len(d)}, p={p:.4f}){vstr}")

    # Common Oracles across all completed 24-run variants
    active = [k for k, _, _ in variants if sum(1 for r in stu[k].values() if r and r.get("complete")) == 24]
    common = [t for t in trials if all(stu[k][f"{t}_{s}"]["admissible"] for k in active for s in seeds)]
    if len(common) >= 3:
        print(f"\n--- Seed stability on common Oracles across {active} (n={len(common)}: {common}) ---")
        for k in active:
            s42 = np.array([stu[k][f"{t}_42"]["value"] for t in common])
            s43 = np.array([stu[k][f"{t}_43"]["value"] for t in common])
            sp = np.abs(s42 - s43)
            print(f"  {k:<8}: mean={(s42.mean()+s43.mean())/2:+.3f}, spread mean={sp.mean():.3f} med={np.median(sp):.3f}, Spearman={spearmanr(s42, s43).statistic:+.3f}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rp-dir", default="stage1_rp_norm_students_1")
    p.add_argument("--d1-dir", default="stage1_diverse_pool_students_1")
    p.add_argument("--ab-dir", default="stage1_selector_ablation_1")
    args = p.parse_args()
    summarize(
        ROOT / "data/results/trilevel" / args.rp_dir,
        ROOT / "data/results/trilevel" / args.d1_dir,
        ROOT / "data/results/trilevel" / args.ab_dir,
    )


if __name__ == "__main__":
    main()
