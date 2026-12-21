"""Progress and final comparison report for integrated Stage-1 v2 (`stage1_v2_rp22_1`) against prior variants."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
PAIRS_DIR = ROOT / "data/results/trilevel/stage1_selector_pairs_1"
V2_DIR = ROOT / "data/results/trilevel/stage1_v2_rp22_1"


def rj(path: Path):
    return json.loads(path.read_bytes()) if path.exists() else None


def val_ce(rec: dict | None):
    if not rec:
        return None
    folds = rec.get("folds") or []
    if len(folds) != 3 or any("validation_ce" not in f for f in folds):
        return None
    return float(np.average([f["validation_ce"] for f in folds], weights=[f["validation_rows"] for f in folds]))


def best_es_ce(rec: dict | None):
    if not rec:
        return None
    folds = rec.get("folds") or []
    if len(folds) != 3:
        return None
    vals = []
    for f in folds:
        hist = f.get("history") or []
        if not hist or "early_stopping_ce" not in hist[0]:
            return None
        vals.append(min(h["early_stopping_ce"] for h in hist))
    return float(np.mean(vals))


def summarize(v2_dir: Path):
    plan = rj(PAIRS_DIR / "plan.json")
    trials, seeds = plan["experiment"]["trials"], plan["experiment"]["seeds"]
    ab_dir = ROOT / "data/results/trilevel/stage1_selector_ablation_1"
    d1_dir = ROOT / "data/results/trilevel/stage1_diverse_pool_students_1"
    rp_dir = ROOT / "data/results/trilevel/stage1_rp_norm_students_1"
    ref_cpu = ROOT / ".cache/selector_replay/stage1_ablation_1"
    base_ce = {t: float(rj(ref_cpu / f"{t}_s42.json")["probe"]["base_mean_ce_control"]) for t in trials}

    variants = [
        ("old", "Stara (bloki 128 min)", lambda t, s: ROOT / plan["controls"][f"{t}_{s}"] if f"{t}_{s}" in plan["controls"] else PAIRS_DIR / "control" / t / f"s{s}/result.json"),
        ("new2", "Nowa 2-etap (16 final., rp-2.1)", lambda t, s: PAIRS_DIR / "new" / t / f"s{s}/result.json"),
        ("exp3", "Eksp. 3 (stara pula + 24 576)", lambda t, s: ab_dir / "exp3_old_pool_new_phase2" / t / f"s{s}/result.json"),
        ("d1", "D1 surowy (rp-2.1)", lambda t, s: d1_dir / "d1_diverse_mult" / t / f"s{s}/result.json"),
        ("rp_post", "D1 + rp-2.2 (post-hoc)", lambda t, s: rp_dir / "global_plus_local_imb" / t / f"s{s}/result.json"),
        ("v2", "Stage-1 v2 (pełny od zera: rp-2.2 + D1 + split val)", lambda t, s: v2_dir / t / f"s{s}/result.json"),
    ]
    stu = {k: {f"{t}_{s}": rj(fn(t, s)) for t in trials for s in seeds} for k, _, fn in variants}

    st = rj(v2_dir / "status.json")
    if st:
        print(f"Status: done={len(st.get('done', []))}/24 running={st.get('running', [])} failed={st.get('failed', [])} updated={st.get('updated')}")

    print("\n=== STAGE-1 V2 (RP-2.2 INTEGRATED) GPU STUDENT SUMMARY ===")
    for k, lbl, _ in variants:
        done = [r for r in stu[k].values() if r and r.get("complete")]
        if not done:
            continue
        adm = [r for r in done if r["admissible"]]
        sqns = [r["value"] for r in adm]
        vces = [c for r in done if (c := val_ce(r)) is not None]
        es_ces = [c for r in done if (c := best_es_ce(r)) is not None]
        blow110 = sum(1 for r in done for f in r.get("folds", []) if f.get("validation_ce", 0) > 1.10)
        blow_rel = sum(
            1 for t in trials for s in seeds
            if (r := stu[k].get(f"{t}_{s}")) and r.get("complete")
            for f in r.get("folds", [])
            if f.get("validation_ce", 0) > max(1.10, base_ce[t] + 0.05)
        )
        val_pnls = [f["val"]["pnl_usd"] for r in adm for f in r["folds"]]
        both = [
            (stu[k][f"{t}_42"]["value"], stu[k][f"{t}_43"]["value"])
            for t in trials
            if stu[k][f"{t}_42"] and stu[k][f"{t}_42"].get("admissible")
            and stu[k][f"{t}_43"] and stu[k][f"{t}_43"].get("admissible")
        ]
        spread = [abs(a - b) for a, b in both]
        rho = spearmanr([a for a, _ in both], [b for _, b in both]).statistic if len(both) >= 3 else float("nan")
        sel_sets = [r["selection"]["accepted"] for r in done if "selection" in r and "accepted" in r["selection"]]
        sel_cols = [r["selection"]["columns"] for r in done if "selection" in r and "columns" in r["selection"]]
        sel_s = [r["timing"]["selection_s"] for r in done if "timing" in r and "selection_s" in r["timing"]]
        print(f"\n  {lbl} (done={len(done)}/24, adm={len(adm)}/{len(done)}, pos={sum(x>0 for x in sqns)}/{len(sqns)}):")
        if sqns:
            print(f"    SQN: mean={np.mean(sqns):+.3f} med={np.median(sqns):+.3f} min={min(sqns):+.3f} max={max(sqns):+.3f} | ValPnL/fold={np.mean(val_pnls):+.1f} USDC (sum {sum(val_pnls):+.1f})")
        if both:
            print(f"    Stability (n={len(both)}): spread mean={np.mean(spread):.3f} med={np.median(spread):.3f} | Spearman={rho:+.3f}")
        if vces:
            print(f"    Best ES CE={np.mean(es_ces):.4f} | Val CE={np.mean(vces):.4f} (med {np.median(vces):.4f}, n={len(vces)}) | blowups>1.10={blow110} (true>base+0.05={blow_rel})")
        if sel_sets:
            sstr = f" | sel_s mean={np.mean(sel_s):.1f}s med={np.median(sel_s):.1f}s" if sel_s else ""
            print(f"    Selection: sets mean={np.mean(sel_sets):.1f} med={np.median(sel_sets):.1f} | cols mean={np.mean(sel_cols):.1f} med={np.median(sel_cols):.1f}{sstr}")

    v2_done = [k for k, r in stu["v2"].items() if r and r.get("complete")]
    if v2_done:
        print(f"\n--- Pairwise vs Stage-1 v2 (on {len(v2_done)} completed pairs) ---")
        for other in ["old", "new2", "exp3", "d1", "rp_post"]:
            ps, pc = [], []
            for key in sorted(v2_done):
                ra, rb = stu["v2"][key], stu[other].get(key)
                if not rb or not rb.get("complete"):
                    continue
                if ra["admissible"] and rb["admissible"]:
                    ps.append((ra["value"], rb["value"]))
                va, vb = val_ce(ra), val_ce(rb)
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
            print(f"  v2 vs {other:<7} (n={len(d):2d}): SQN {xa.mean():+.3f} vs {xb.mean():+.3f} (diff={d.mean():+.3f}, med={np.median(d):+.3f}, wins={(d>0).sum()}/{len(d)}, p={p:.4f}){vstr}")

        # Common Oracles stability when all 24 are done
        if len(v2_done) == 24:
            active = ["old", "new2", "exp3", "d1", "rp_post", "v2"]
            common = [t for t in trials if all(stu[k][f"{t}_{s}"]["admissible"] for k in active for s in seeds)]
            if len(common) >= 3:
                print(f"\n--- Seed stability on common Oracles across {active} (n={len(common)}: {common}) ---")
                for k in active:
                    s42 = np.array([stu[k][f"{t}_42"]["value"] for t in common])
                    s43 = np.array([stu[k][f"{t}_43"]["value"] for t in common])
                    sp = np.abs(s42 - s43)
                    print(f"  {k:<8}: mean={(s42.mean()+s43.mean())/2:+.3f}, spread mean={sp.mean():.3f} med={np.median(sp):.3f}, Spearman={spearmanr(s42, s43).statistic:+.3f}")

        # Selection timing breakdown & RP share in v2
        p1, setup, rds, rp_cnts, rss, vram = [], [], [], [], [], []
        for t in trials:
            for s in seeds:
                r = stu["v2"].get(f"{t}_{s}")
                if not r or not r.get("complete"):
                    continue
                sr = rj(v2_dir / t / f"s{s}/selection/rounds.json")
                rs = rj(v2_dir / t / f"s{s}/resources.json")
                if sr and sr.get("timing"):
                    p1.append(sr["timing"]["phase1_s"])
                    setup.append(sr["timing"]["setup_s"])
                    rds.append(sr["timing"]["rounds_s"])
                    rp_cnts.append(sum(1 for a in sr["accepted"] if a["family"] == "RP"))
                if rs:
                    rss.append(rs["peak_rss"] / 1e9)
                    vram.append(rs["cuda_reserved"] / 1e9)
        if p1:
            print(f"\n--- Stage-1 v2 Timing & Resources (n={len(p1)}) ---")
            print(f"  Phase 1: mean={np.mean(p1):.1f}s med={np.median(p1):.1f}s | Setup: mean={np.mean(setup):.1f}s | Phase 2 rounds: mean={np.mean(rds):.1f}s med={np.median(rds):.1f}s")
            print(f"  RP accepted: {sum(c>0 for c in rp_cnts)}/{len(rp_cnts)} runs (mean {np.mean(rp_cnts):.2f} RP sets/run)")
            if rss:
                print(f"  Peak RSS: med={np.median(rss):.2f} GB max={max(rss):.2f} GB | Peak CUDA: med={np.median(vram):.2f} GB max={max(vram):.2f} GB")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--v2-dir", default="stage1_v2_rp22_1")
    args = p.parse_args()
    summarize(ROOT / "data/results/trilevel" / args.v2_dir)


if __name__ == "__main__":
    main()
