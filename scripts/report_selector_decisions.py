"""Summarise pointwise selector interventions, archive budget replay and paired Student ablations."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache/selector_replay"


def read(file):
    return json.loads(file.read_bytes())


def block_weights(n_days, size, draws, rng):
    """Circular moving blocks inside each validation month. All candidates share the draws."""
    if size < 1 or draws < 1 or not n_days or min(n_days) < 1:
        raise ValueError("invalid block specification")
    counts = []
    for n in n_days:
        start = rng.integers(n, size=(draws, (n+size-1)//size, 1))
        indices = ((start + np.arange(size)) % n).reshape(draws, -1)[:, :n]
        offset = n*np.arange(draws)[:, None]
        counts.append(np.bincount((indices+offset).ravel(), minlength=n*draws).reshape(draws, n))
    return np.column_stack(counts)


def rescore(daily, weights):
    loss = daily @ weights.T
    ratio = 1 - loss[:, 1:] / loss[:, :1]
    return ratio[:, 0] - np.maximum(0, ratio[:, 1:].max(1))


def choose(pilot, repeat, large, r2, resampled, threshold, limit):
    """Return candidate indices, or -1 for no addition. No audit scores available here."""
    if limit < 2 or len(pilot) < 2:
        raise ValueError("need a runner-up")
    top = np.argsort(-pilot, kind="stable")[:limit]
    best, second = top[:2]
    ok = pilot[best] > threshold
    bounds = np.quantile(resampled[best], [0.05, 0.95])
    ambiguous = (np.quantile(resampled[best] - resampled[second], 0.05) <= 0 or
                 bounds[0] <= threshold <= bounds[1])

    def pick(values, indices):
        j = indices[values.argmax()]
        return int(j) if values.max() > threshold else -1

    all_ids = np.arange(len(pilot))
    short = (pilot[top]+repeat[top])/2
    discounted = pilot * (1-np.clip(r2, 0, 1))
    ids = np.where(pilot > threshold)[0]
    result = dict(pilot=pick(pilot, all_ids), large=pick(large, all_ids), shortlist=pick(large[top], top),
                  adaptive=pick(large[top], top) if ambiguous else pick(pilot, all_ids),
                  repeat_top=pick(short, top), mean=pick((pilot+repeat)/2, all_ids),
                  confirm=int(best) if ok and repeat[best] > threshold else -1,
                  novelty=int(ids[discounted[ids].argmax()]) if len(ids) else -1,
                  stop=int(best) if ok and bounds[0] > threshold else -1)
    return result, bool(ambiguous)


def check_one(arrays, i, threshold, limit, weights, sizes):
    pilot, repeat, large, a, b = [arrays[f"{k}_{i}"] for k in ("pilot", "repeat", "large", "check1", "check2")]
    daily = arrays[f"daily_{i}"]
    np.testing.assert_allclose(rescore(daily, np.ones((1, sum(sizes))))[:, 0], pilot, atol=1e-12, rtol=0)
    r2, pairs = arrays[f"r2_{i}"], arrays[f"pairs_{i}"]
    selected, escalate = choose(pilot, repeat, large, r2, rescore(daily, weights), threshold, limit)
    j, k = pilot.argmax(), repeat.argmax()
    audit = (a+b)/2
    summary = dict(phase=i, count=len(a), corr=float(spearmanr(a, b).statistic),
                   agree=int(a.argmax() == b.argmax()), winner_r2=float(r2[j]),
                   different=bool(j != k), competing_similarity=float(pairs[j, k]) if j != k else None,
                   typical_similarity=float(np.median(pairs[np.triu_indices(len(pairs), 1)])),
                   average_best=float(audit.max()), repeated=int(((a > threshold) & (b > threshold)).sum()),
                   best_pilot=float(pilot[j]), adaptive=escalate,
                   control_ce=float(np.mean([arrays[f"{k}_folds_{i}"][0, :, 0].sum()
                                             for k in ("check1", "check2")])))
    summary["methods"] = {}
    for method, idx in selected.items():
        summary["methods"][method] = dict(
            added=idx >= 0, stable=bool(idx >= 0 and min(a[idx], b[idx]) > threshold),
            negative=bool(idx >= 0 and audit[idx] <= 0),
            score=float(audit[idx]) if idx >= 0 else 0., selected=idx,
            missed=bool(idx < 0 and summary["repeated"] > 0))
    return summary


def decisions(folders, threshold, limit, weights, sizes):
    results = []
    seen = set()
    expected = set()
    settings = read(folders[0] / "config.json")
    for folder in folders:
        config = read(folder / "config.json")
        if any(config[key] != settings[key] for key in ["config", "seeds"]):
            raise ValueError("incompatible experiments")
        expected.update(config["trials"])
        for name in config["trials"]:
            file = folder / f"{name}.npz"
            if not file.exists() or not file.with_suffix(".json").exists():
                continue
            if name in seen:
                raise ValueError("duplicate trial")
            seen.add(name)
            meta = read(file.with_suffix(".json"))
            if meta["name"] != name or len({r["sample"] for r in meta["runs"]}) != 5:
                raise ValueError("expected five samples")
            with np.load(file, allow_pickle=False) as arrays:
                for i in range(3):
                    row = check_one(arrays, i, threshold, limit, weights, sizes)
                    row["name"] = name
                    results.append(row)
    if missing := expected - seen:
        print("not available", sorted(missing))
    if not results:
        raise ValueError("no finished cases")
    return results


def report(rows):
    controls = np.array([[r["control_ce"] for r in rows if r["phase"] == i] for i in range(3)])
    for pair in (0, 1):
        gain = 1 - controls[pair+1] / controls[pair]
        print("control CE reduction", pair, "median", np.median(gain), "positive", (gain > 0).sum())
    for i in (0, 1, 2):
        cases = [r for r in rows if r["phase"] == i]
        print("phase", i, len(cases), "medians", {k: round(float(np.median([r[k] for r in cases])), 6)
              for k in ("corr", "average_best", "repeated", "winner_r2", "best_pilot", "control_ce")},
              "same leader", sum(r["agree"] for r in cases), "no repeated", sum(r["repeated"] == 0 for r in cases))
    for subset in ([r for r in rows if r["phase"]], [r for r in rows if not r["phase"]]):
        rivals = [r for r in subset if r["different"]]
        print("cases", len(subset), "escalations", sum(r["adaptive"] for r in subset), "different", len(rivals))
        if rivals:
            print("similarity rivals/typical", np.median([r["competing_similarity"] for r in rivals]),
                  np.median([r["typical_similarity"] for r in rivals]))
        print("method added confirmed nonpositive stopped_despite_opportunity")
        for method in rows[0]["methods"]:
            sample = [r["methods"][method] for r in subset]
            print(method, *(sum(x[k] for x in sample) for k in ("added", "stable", "negative", "missed")),
                  "mean", round(float(np.mean([x["score"] for x in sample])), 7),
                  "median", round(float(np.median([x["score"] for x in sample])), 7))


def paired_choices(blocks, pilot, repeat, large, other_large, threshold, limit):
    """Keep the two draws separate within each policy. Cross the large draws to also change validation."""
    ids = np.argsort(-pilot, kind="stable")[:limit]
    ids_all = np.arange(len(pilot))

    def pick(values, indices):
        j = indices[values[indices].argmax()]
        return int(j) if values[j] > threshold else -1

    return dict(blocks=pick(blocks, ids_all), pilot=pick(pilot, ids_all), large=pick(large, ids_all),
                shortlist=pick(large, ids), fresh=pick(other_large, ids), repeat_top=pick((pilot+repeat)/2, ids),
                mean=pick((pilot+repeat)/2, ids_all))


def replication(folders, extra, threshold, limit):
    cfg = read(folders[0] / "config.json")
    replica = read(extra / "config.json")
    if (cfg["config"] != replica["config"] or cfg["seeds"][:2] != replica["seeds"][:2]
            or len(set(cfg["seeds"] + replica["seeds"])) != 6 or not replica["replicate"]
            or {k for d in folders for k in read(d / "config.json")["trials"]} != set(replica["trials"])):
        raise ValueError("unexpected replication configuration")
    rows = []
    for name in replica["trials"]:
        files = [d / f"{name}.npz" for d in folders if (d / f"{name}.npz").exists()]
        if len(files) != 1:
            raise ValueError("expected one initial replay")
        meta = read(files[0].with_suffix(".json"))
        other = read(extra / f"{name}.json")
        if any(other[k] != meta[k] for k in ("teacher", "checks", "seed")):
            raise ValueError("inconsistent decision contexts")
        with np.load(files[0], allow_pickle=False) as a, np.load(extra / f"{name}.npz", allow_pickle=False) as b:
            for i in range(3):
                np.testing.assert_array_equal(a[f"keys_{i}"], b[f"keys_{i}"])
                x = paired_choices(b[f"original_{i}"], a[f"pilot_{i}"], b[f"third_a_{i}"], a[f"large_{i}"],
                                   b[f"large_{i}"], threshold, limit)
                y = paired_choices(b[f"blocks_{i}"], a[f"repeat_{i}"], b[f"third_b_{i}"], b[f"large_{i}"],
                                   a[f"large_{i}"], threshold, limit)
                checks = np.stack([a[f"check1_{i}"], a[f"check2_{i}"]])
                for method, first in x.items():
                    second = y[method]
                    picks = [k for k in (first, second) if k >= 0]
                    scores = checks[:, picks]
                    rows.append(dict(method=method, phase=i, name=name, added=len(picks),
                                     same=int(first == second and first >= 0), stopped=int(first == second == -1),
                                     split=int(len(picks) == 1), confirmed=int((scores.min(0) > threshold).sum()),
                                     negative=int((scores.mean(0) <= 0).sum()), gain=float(scores.sum()/4),
                                     missed=(2-len(picks)) if (checks.min(0) > threshold).any() else 0))
    for late in (False, True):
        print("late", late, "same stopped split added confirmed nonpositive missed mean")
        for method in dict.fromkeys(r["method"] for r in rows):
            part = [r for r in rows if r["method"] == method and bool(r["phase"]) == late]
            print(method, *(sum(r[k] for r in part) for k in
                            ("same", "stopped", "split", "added", "confirmed", "negative", "missed")),
                  round(float(np.mean([r["gain"] for r in part])), 7))
    return rows


def budgets(folders):
    groups = [{f.stem: read(f) for f in folder.glob("t*.json")} for folder in folders]
    configs = [read(folder / "config.json") for folder in folders]
    if len({c["check"] for c in configs}) != len(folders):
        raise ValueError("repeated check seed")
    if not groups[0] or any(g.keys() != groups[0].keys() for g in groups):
        raise ValueError("inconsistent archive coverage")
    cases = []
    for key in sorted(groups[0]):
        case = groups[0][key]
        for policy, plan in case["policies"].items():
            plans = [group[key]["policies"][policy] for group in groups]
            if any(group[key]["families"] != case["families"] or group[key]["teacher"] != case["teacher"] or
                   any(other[k] != plan[k] for k in ("leaders", "counts", "retained"))
                   for group, other in zip(groups, plans, strict=True)):
                raise ValueError("different allocations across controls")
            plan["check"] = np.mean([p["check"] for p in plans], axis=0)
        cases.append(case)
    for n in (7, 9):
        group = [c for c in cases if len(c["families"]) == n]
        if not group:
            continue
        print("families", n, "cases", len(group), "historical selections", sum(c["available"] for c in group))
        for f in group[0]["summary"]:
            summaries = [c["summary"][f] for c in group]
            print(f, summaries[0]["n"], "TPE", sum(x["tpe"] for x in summaries),
                  "accepted", sum(len(x["accepted"]) for x in summaries),
                  "leader position median", np.median([x["leader"] for x in summaries]))
        base = np.array([c["policies"]["time"]["check"] for c in group])
        equal = np.array([c["policies"]["equal"]["check"] for c in group])
        for policy in group[0]["policies"]:
            selected = [c["policies"][policy] for c in group]
            scores = np.array([x["check"] for x in selected])
            print(policy, "retained", sum(x["retained"] for x in selected),
                  "check mean", round(float(scores.mean()), 7),
                  "better/equal/worse", (scores > base).sum(), (scores == base).sum(), (scores < base).sum(),
                  "per trial", (scores.mean(1) > base.mean(1)).sum(), (scores.mean(1) < base.mean(1)).sum(),
                  "vs equal", (scores.mean(1) > equal.mean(1)).sum(), (scores.mean(1) < equal.mean(1)).sum(),
                  "median gain vs equal", np.median((scores-equal).mean(1)))


def midpoint(folders):
    pairs = [read(f) for folder in folders for f in sorted(folder.glob("t*/result.json"))]
    if not pairs or len(set(p["teacher_id"] for p in pairs)) != len(pairs):
        raise ValueError("missing or duplicate Student results")
    print("admissible midpoint/full", sum(p["value"] is not None for p in pairs),
          sum(p["old_admissible"] for p in pairs), "of", len(pairs))
    values = []
    for p in pairs:
        print(p["name"], p["columns"], p["old_columns"], p["value"], p["old"], p["params"])
        if p["old_admissible"] and p["value"] is not None:
            values.append([p["value"], p["old"]])
    if values:
        x = np.array(values)
        print("means", x.mean(0), "medians", np.median(x, axis=0), "midpoint wins", (x[:, 0] > x[:, 1]).sum())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--decisions", nargs="+")
    p.add_argument("--replication")
    p.add_argument("--budgets", nargs="+")
    p.add_argument("--midpoint", nargs="+")
    p.add_argument("--seed", type=int)
    p.add_argument("--days", type=int)
    p.add_argument("--draws", type=int)
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    if args.decisions:
        if not all([args.seed is not None, args.days, args.draws, args.limit and args.limit >= 2]):
            p.error("specify seed, days, draws and shortlist limit")
        dirs = [CACHE / k for k in args.decisions]
        cfg = read(ROOT / read(dirs[0] / "config.json")["config"])
        sizes = (31, 30, 31)  # August, September and October 2026
        weights = block_weights(sizes, args.days, args.draws, np.random.default_rng(args.seed))
        threshold = cfg["selector"]["threshold"]
        report(decisions(dirs, threshold, args.limit, weights, sizes))
        if args.replication:
            replication(dirs, CACHE / args.replication, threshold, args.limit)
    if args.budgets:
        budgets([CACHE / k for k in args.budgets])
    if args.midpoint:
        midpoint([ROOT / "data/results/trilevel" / k for k in args.midpoint])


if __name__ == "__main__":
    main()
