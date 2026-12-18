"""Audit paired Student benchmarks against the original per-seed results, without a new search."""
import argparse
from statistics import median

import numpy as np
from scipy.stats import spearmanr

from trilevel_v1.extopt import common as C


def summarize(rows, penalty):
    """Keep infeasible runs explicit. Also show the study's two-seed outcome with its penalty."""
    if not rows or any(len(pair) != 2 for pair in rows):
        raise ValueError("expected one pair per Oracle")
    feasible, outcomes, times, es_ce, val_ce, pairs = [], [], [], [], [], []
    for pair in rows:
        a, b = pair
        if a["teacher_id"] != b["teacher_id"] or a["seed"] == b["seed"]:
            raise ValueError("not a matched pair")
        good = all(r["admissible"] for r in pair)
        if good:
            feasible.append([a["value"], b["value"]])
        outcomes.append((a["value"] + b["value"]) / 2 if good else penalty)
        for r in pair:
            times.append(r["timing"]["total_s"] if "timing" in r else r["elapsed_s"])
            for fold in r["folds"]:
                es_ce.append(min(c["early_stopping_ce"] for c in fold["history"]))
                if "validation_ce" in fold:
                    val_ce.append(fold["validation_ce"])
        pairs.append(dict(trial=a["name"], values=[r["value"] for r in pair],
                          admissible=good, outcome=outcomes[-1],
                          failures=[(r["seed"], f["fold"], f["reason"]) for r in pair for f in r["folds"]
                                    if f.get("reason")]))
    a = np.array(feasible, dtype=float).reshape(-1, 2)
    stats = dict(pairs=pairs, admissible=len(a), study_mean=float(np.mean(outcomes)),
                 study_median=median(outcomes), median_s=median(times), seconds=sum(times),
                 min_s=min(times), max_s=max(times), median_best_es_ce=median(es_ce),
                 median_validation_ce=median(val_ce) if val_ce else None)
    if len(a):
        gaps = np.abs(a[:, 0] - a[:, 1])
        stats.update(median_gap=float(np.median(gaps)), mean_gap=float(gaps.mean()),
                     seed_means=a.mean(axis=0).tolist(), positive_pairs=int(np.all(a > 0, axis=1).sum()))
        if len(a) > 2 and np.all(np.ptp(a, axis=0) > 0):
            stats["rank_correlation"] = float(spearmanr(a[:, 0], a[:, 1]).statistic)
    return stats


def compare(reference, candidate):
    """Compare gaps on identical Oracles. Never mistake the infeasible penalty for measured SQN."""
    old, new = reference["pairs"], candidate["pairs"]
    if [p["trial"] for p in old] != [p["trial"] for p in new]:
        raise ValueError("different trials")
    matched = [(a, b) for a, b in zip(old, new) if a["admissible"] and b["admissible"]]
    if not matched:
        return {"matched": 0}
    values = np.array([[a["values"], b["values"]] for a, b in matched])
    gaps = np.abs(values[:, :, 0] - values[:, :, 1])
    means = values.mean(axis=2)

    def ranking(pairs):
        return [p["trial"] for p in sorted(pairs, key=lambda p: -p["outcome"]) if p["admissible"]]

    before, after = ranking(old), ranking(new)
    return dict(matched=len(matched), median_gaps=np.median(gaps, axis=0).tolist(),
                mean_sqn=means.mean(axis=0).tolist(), median_sqn=np.median(means, axis=0).tolist(),
                rankings=[before, after],
                smaller_gap=int((gaps[:, 1] < gaps[:, 0]).sum()),
                higher_sqn=int((means[:, 1] > means[:, 0]).sum()))


def fold_comparison(original, candidate):
    """Use only the very same seed and month for predictive comparisons."""
    earlier, later = [], []
    for pair, other in zip(original, candidate, strict=True):
        for r, s in zip(pair, other, strict=True):
            if (r["teacher_id"], r["seed"]) != (s["teacher_id"], s["seed"]):
                raise ValueError("unmatched runs")
            for f, g in zip(r["folds"], s["folds"]):  # either run can stop early
                if f["fold"] != g["fold"] or f["segments"] != g["segments"]:
                    raise ValueError("calendar mismatch")
                if f["admissible"] and g["admissible"]:
                    earlier.append(f)
                    later.append(g)
    if not earlier:
        return {"matched_folds": 0}
    out = {"matched_folds": len(earlier)}
    for key, measure in [
        ("best_es_ce", lambda f: min(h["early_stopping_ce"] for h in f["history"])),
        ("pnl_usd", lambda f: f["val"]["pnl_usd"]),
        ("closes", lambda f: f["val"]["closes"]),
        ("validation_ce", lambda f: f.get("validation_ce")),
    ]:
        values = [[measure(f) for f in rows] for rows in (earlier, later)]
        if all(None not in v for v in values):
            out[key] = dict(means=np.mean(values, axis=1).tolist(),
                            median_change=float(np.median(np.subtract(values[1], values[0]))))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("configs", nargs="+")
    args = parser.parse_args()
    configs = [C.jread(C.ROOT / name) for name in args.configs]
    spec = configs[0]
    source = C.jread(C.ROOT / spec["source"])
    penalty = source["objective"]["inadmissible_value"]
    root = C.ROOT / source["run"]["root"]
    original = root / source["run"]["run_label"]
    trials = C.jread(original / "trials.json")["trials"]

    def results(folder, trial):
        pair = [C.jread(folder / f"s{s}/result.json") for s in spec["seeds"]]
        for s, r in zip(spec["seeds"], pair, strict=True):
            if r and (not r["complete"] or r["teacher_id"] != trial["teacher_id"] or r["seed"] != s
                      or r["name"] != trial["name"] or r["params"] != trial["params"]):
                raise ValueError(f"unmatched source: {folder}")
        return pair

    archived = {}
    for trial in trials:
        pair = results(original / "runs" / trial["teacher_id"], trial)
        if all(pair):
            archived[trial["name"]] = pair
    if spec["seeds"] == [42, 43]:
        eligible = [t for t in trials if t["origin"] == "random"]
    elif spec["seeds"] == [44, 45]:
        eligible = trials
    else:
        raise ValueError("unknown cohort")
    chosen = [t for t in eligible if t["name"] in archived][:len(spec["trials"])]
    if not chosen or [t["name"] for t in chosen] != spec["trials"]:
        raise ValueError("unexpected archived sample")
    ref = [archived[t["name"]] for t in chosen]
    archive = summarize(list(archived.values()), penalty)
    feasible = [pair for pair in archived.values() if all(r["admissible"] for r in pair)]
    es_losses = [[np.mean([min(h["early_stopping_ce"] for h in f["history"]) for f in r["folds"]])
                  for r in pair] for pair in feasible]
    same = [a["chosen"]["checkpoint"] == b["chosen"]["checkpoint"]
            and a["chosen"]["theta"] == b["chosen"]["theta"] for x, y in feasible
            for a, b in zip(x["folds"], y["folds"], strict=True)]
    print("equal checkpoint and threshold", sum(same), "/", len(same),
          "ES loss rank rho", spearmanr(*np.array(es_losses).T).statistic)
    print("available pairs", len(archived), "feasible", archive["admissible"],
          "median gap", archive["median_gap"], "rank rho", archive.get("rank_correlation"))
    stats = {"reference": summarize(ref, penalty)}
    stats["reference"]["median_selection_s"] = median(r["timing"]["selection_s"] for pair in ref for r in pair)
    first = None
    for fc in configs:
        path = root / fc["name"]
        if C.jread(path / "experiment.json") != fc or any(fc[k] != spec[k] for k in ("trials", "seeds", "source")):
            raise ValueError("experiment mismatch")
        pairs = [results(path / t["name"], t) for t in chosen]
        if not all(all(pair) for pair in pairs):
            raise ValueError("incomplete benchmark")
        for i in range(max(len(r["folds"]) for pair in pairs for r in pair)):
            if len({r["folds"][i]["scaler_sha"] for pair in pairs for r in pair if len(r["folds"]) > i}) > 1:
                raise ValueError("preprocessing varied across runs")
        s = summarize(pairs, penalty)
        s["build_seconds"] = sum(r["shared_build_s"] for r in pairs[0])
        s["speed_ratio"] = stats["reference"]["seconds"] / (s["seconds"] + s["build_seconds"])
        s["vs_reference"] = compare(stats["reference"], s)
        s["folds_vs_reference"] = fold_comparison(ref, pairs)
        if first is None:
            first = pairs
        else:
            s["folds_vs_first"] = fold_comparison(first, pairs)
        s["peak_rss_per_worker"] = max(r["peak_rss"] for pair in pairs for r in pair)
        s["max_reserved_gpu_per_worker"] = max(r["peak_gpu"] for pair in pairs for r in pair)
        stats[fc["name"]] = s
        if fc.get("diagnostic") == "mean_logits":
            alt = [[dict(r, **r["mean_logits"]) for r in pair] for pair in pairs]
            alt_stats = summarize(alt, penalty)
            for key in ("median_s", "seconds", "min_s", "max_s"):
                del alt_stats[key]
            alt_stats["diagnostic_s"] = sum(r["extra_s"] for pair in alt for r in pair)
            alt_stats["vs_reference"] = compare(stats["reference"], alt_stats)
            alt_stats["vs_single"] = compare(s, alt_stats)
            alt_stats["folds_vs_single"] = fold_comparison(pairs, alt)
            stats[fc["name"] + "_mean_logits"] = alt_stats
    for name, result in stats.items():
        print(name, {k: v for k, v in result.items() if k != "pairs"})
        for pair in result["pairs"]:
            print(pair["trial"], pair["values"])
    C.jwrite(stats, root / spec["name"] / "paired_summary.json")


if __name__ == "__main__":
    main()
