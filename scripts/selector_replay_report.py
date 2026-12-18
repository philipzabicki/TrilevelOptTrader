"""Audit the local replay cache against the immutable per-round reference scores."""
import argparse
from itertools import combinations
from statistics import mean

from trilevel_v1.extopt import common as C


def evaluate(ref, scores, threshold, limit=None):
    """Fixed reference prefix; stable ties follow the original pool, not completion order."""
    keys = list(ref["scores"])
    if not keys or set(keys) != set(scores):
        raise ValueError("candidate mismatch")
    if limit is not None and limit <= 0:
        raise ValueError("nonpositive shortlist")
    order = sorted(keys, key=scores.get, reverse=True)
    reference = ref["scores"]
    if max(keys, key=reference.get) != ref["best"]:
        raise ValueError("bad reference")
    if limit is None:
        chosen = order[0] if scores[order[0]] > threshold else None
    else:
        take = set(order[:limit])
        best = max((k for k in keys if k in take), key=reference.get)
        chosen = best if reference[best] > threshold else None
    target = ref["best"] if reference[ref["best"]] > threshold else None
    return dict(target=target, chosen=chosen, hit=chosen == target,
                below=chosen is not None and reference[chosen] <= threshold,
                rank=order.index(ref["best"]) + 1,
                loss=max(threshold, reference[ref["best"]]) -
                     (threshold if chosen is None else reference[chosen]))


def report(rec, run, limit):
    if C.sha_obj(rec) != run["reference"]:
        raise ValueError("stale benchmark")
    results = [evaluate(ref, row["scores"], run["threshold"], limit)
               for ref, row in zip(rec["rounds"], run["rows"], strict=True)]
    accepted = [r for r in results if r["target"] is not None]
    if not accepted:
        raise ValueError("no accepted reference candidates")
    print(run["mode"], run["method"], run["sample_seed"], "limit", limit,
          "wins", sum(r["hit"] for r in accepted), "/", len(accepted),
          "early stops", [i for i, r in enumerate(results, 1) if r["target"] and r["chosen"] is None],
          "false accepts", [i for i, r in enumerate(results, 1) if not r["target"] and r["chosen"]],
          "chosen below reference threshold", sum(r["below"] for r in results),
          "worst winner rank", max(r["rank"] for r in accepted),
          "mean score loss", round(mean(r["loss"] for r in results), 7),
          "s", round(run["seconds"], 2), "prep", round(sum(r["prep_s"] for r in run["rows"]), 2),
          "score", round(sum(r["score_s"] for r in run["rows"]), 2),
          "rss GB", round(run["rss"] / 1e9, 2))
    return results


def check_stop(rec, results, limit):
    """If the shortlist would stop, evaluate every remaining candidate before deciding."""
    counts = [len(ref["scores"]) for ref in rec["rounds"]]
    chosen = [r["chosen"] or r["target"] for r in results]
    workload = sum(n if r["chosen"] is None else min(n, limit)
                   for n, r in zip(counts, results, strict=True))
    wins = sum(r["target"] is not None and r["target"] == k
               for r, k in zip(results, chosen, strict=True))
    return chosen, wins, workload, sum(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--limit", type=int, required=True)
    args = parser.parse_args()
    saved = C.ROOT / "data/results/trilevel" / args.experiment
    bench = C.ROOT / ".cache/selector_replay" / args.experiment
    fc = C.jread(saved / "experiment.json")
    for mode in fc["tpe_training"]:
        rec = C.jread(saved / mode / f"s{fc['seed']}/selection/rounds.json")
        runs = [C.jread(path) for path in sorted(bench.glob(f"{mode}-*.json"))]
        screens = {}
        for run in runs:
            if run["method"] == "screen":
                res = report(rec, run, args.limit)
                screens[run["sample_seed"]] = res
                _, wins, cost, total = check_stop(rec, res, args.limit)
                print("full check before stop: wins", wins, "evaluations", cost, "/", total)
            else:
                report(rec, run, None)
        for a, b in combinations(screens, 2):
            pairs = zip(screens[a], screens[b], strict=True)
            print(mode, "seeds", a, b, "different decisions",
                  [i for i, (x, y) in enumerate(pairs, 1) if x["chosen"] != y["chosen"]])
            guarded = [check_stop(rec, screens[s], args.limit)[0] for s in (a, b)]
            print("full check before stop: different decisions",
                  sum(x != y for x, y in zip(*guarded, strict=True)))
        for run in runs:
            if run["method"] != "incremental":
                continue
            for screen in (s for s in runs if s["method"] == "screen"):
                if screen["threshold"] != run["threshold"]:
                    raise ValueError("threshold mismatch")
                joint = []
                for ref, inc, proxy in zip(rec["rounds"], run["rows"], screen["rows"], strict=True):
                    keys = sorted(ref["scores"], key=proxy["scores"].get, reverse=True)[:args.limit]
                    scores = {k: v if k in keys else float("-inf") for k, v in inc["scores"].items()}
                    joint.append(evaluate(ref, scores, run["threshold"]))
                print(mode, "combined", screen["sample_seed"], "wins",
                      sum(r["hit"] and r["target"] is not None for r in joint),
                      "early stops", sum(r["target"] is not None and r["chosen"] is None for r in joint),
                      "below", sum(r["below"] for r in joint))


if __name__ == "__main__":
    main()
