"""Reproduce the sampling comparisons and verify the shared batch against independent fits."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import rankdata


ROOT = Path(__file__).resolve().parents[1] / ".cache/selector_replay"


def read(path):
    return json.loads(path.read_bytes())


def audit(config, seed):
    base = ROOT.parents[1] / config["run"]["root"] / config["run"]["run_label"]
    seen, repeats, timings = set(), Counter(), []
    generation = duplicate = 0.0
    for trial in read(base / "trials.json")["trials"]:
        if trial["origin"] != "random":
            continue
        folder = base / "runs" / trial["teacher_id"] / f"s{seed}" / "selection"
        r = read(folder / "rounds.json")
        timings.append([r["timing"][k] for k in ("phase1_s", "pool_codes_s", "rounds_s")])
        for fam in r["phase1"]:
            for key, e in read(folder / "studies" / f"{fam}.json")["evals"].items():
                generation += e["gen_s"]
                if (fam, key) in seen:
                    repeats[fam] += 1
                    duplicate += e["gen_s"]
                seen.add((fam, key))
    print("archive", len(timings), "median times", np.median(timings, axis=0), "unique", len(seen),
          "repeats", repeats, "share of generation time", duplicate/generation)


def rho(a, b):
    if not np.ptp(a) or not np.ptp(b):
        return np.nan
    return np.corrcoef(rankdata(a), rankdata(b))[0, 1]


def family_wins(a, b, groups):
    # A fully flat reference carries no preference. An unresolved tie isn't a unique choice.
    wins = eligible = 0
    for cols in groups:
        x, y = a[cols], b[cols]
        if np.count_nonzero(x == x.max()) == 1:
            eligible += 1
            wins += int(np.count_nonzero(y == y.max()) == 1 and x.argmax() == y.argmax())
    return wins, eligible


def first(data):
    runs = {(r["mode"], r["seed"]): r for r in data["runs"]}
    a, b = data["args"]["seeds"]
    families = np.array([c["family"] for c in data["candidates"]])
    groups = [np.flatnonzero(families == f) for f in np.unique(families)]
    for mode in dict.fromkeys(k for k, s in runs if k != "full"):
        stability, reference, wins, shifts, agrees, losses = [], [], [], [], [], []
        for name in data["args"]["trials"]:
            def vector(kind, seed):
                return np.array(runs[kind, seed]["targets"][name]["scores"])

            full = vector("full", a)
            x, y = vector(mode, a), vector(mode, b)
            stability.append(rho(x, y))
            agrees.append(x.argmax() == y.argmax())
            for v in x, y:
                reference.append(rho(v, full))
                wins.append(family_wins(full, v, groups))
                shifts.append(v.argmax() == full.argmax())
                losses.append(full.max() - full[v.argmax()])
        times = [r["bin_s"] + sum(z["prep"]["prepare_s"] + z["score_s"] for z in r["targets"].values())
                 for (kind, _), r in runs.items() if kind == mode]
        print(mode, "sampling", np.median(stability), "same best", sum(agrees), "full",
              np.median(reference), "best vs full", sum(shifts), "within family", np.sum(wins, axis=0),
              "mean loss", np.mean(losses), "seconds", np.round(times, 2))
    full = runs["full", a]
    print("full seconds", full["bin_s"] + sum(z["prep"]["prepare_s"] + z["score_s"]
                                             for z in full["targets"].values()))


def merge_replicas(data, extra):
    if data["teacher"] != extra["teacher"] or data["args"]["seeds"] != extra["args"]["seeds"]:
        raise ValueError("unmatched teacher or shifts")
    original = [r for r in data["runs"] if r["mode"] == "third"]
    if len({r["sample"] for r in original + extra["runs"]}) != 4:
        raise ValueError("expected four different samples")
    for x, y in zip(original, extra["runs"], strict=True):
        merged = []
        for r, s in zip(x["rounds"], y["rounds"], strict=True):
            if r["k"] != s["k"] or r["scores"].keys() != s["scores"].keys():
                raise ValueError("incompatible rounds")
            scores = {k: (v+s["scores"][k])/2 for k, v in r["scores"].items()}
            merged.append(dict(k=r["k"], scores=scores, score_s=r["score_s"]+s["score_s"],
                               prep=dict(prepare_s=r["prep"]["prepare_s"]+s["prep"]["prepare_s"])))
        data["runs"].append(dict(mode="mean_two", rounds=merged))


def rounds(files, threshold):
    for mode in dict.fromkeys(r["mode"] for r in files[0]["runs"]):
        all_rows, seconds = [], []
        stops = chosen = survives = 0
        for d in files:
            x, y = [r for r in d["runs"] if r["mode"] == mode]
            if len(x["rounds"]) != 3 or len(y["rounds"]) != 3:
                raise ValueError("incomplete")
            for r, s in zip(x["rounds"], y["rounds"], strict=True):
                a, b = r["scores"], s["scores"]
                if list(a) != list(b) or r["k"] != s["k"]:
                    raise ValueError("different candidates")
                u, v = (np.array(list(z.values())) for z in (a, b))
                best = [int(z.argmax()) if z.max() > threshold else -1 for z in (u, v)]
                stops += int(best == [-1, -1])
                for index, other in zip(best, (v, u)):
                    if index >= 0:
                        chosen += 1
                        survives += int(other[index] > threshold)
                all_rows.append((rho(u, v), best[0] == best[1], (best[0] < 0) != (best[1] < 0)))
                seconds.extend([z["prep"]["prepare_s"] + z["score_s"] for z in (r, s)])
        corr, same, stop = np.array(all_rows).T
        print(mode, "rank", corr.round(3), "median", np.nanmedian(corr),
              "same decisions", sum(same), "both stop", stops, "passes other sample", (survives, chosen),
              "stop disagreement", sum(stop), "seconds", sum(seconds),
              "range", np.percentile(seconds, [0, 50, 100]))


def batch_results(data, folders):
    seed = data["args"]["seeds"][0]
    ref = next(r["targets"] for r in data["runs"] if r["mode"] == "spread" and r["seed"] == seed)
    fp = None
    for folder in folders:
        report = read(ROOT / folder / "batch.json")
        rows = report["runs"]
        if [r["name"] for r in rows] != data["args"]["trials"]:
            raise ValueError("different targets")
        for r in rows:
            if r["scores"] != ref[r["name"]]["scores"]:
                raise ValueError("score mismatch")
            if "fingerprints" in r:
                if fp is not None and r["fingerprints"] != fp:
                    raise ValueError("code mismatch")
                fp = r["fingerprints"]
        print(folder, "build", sum(r.get("build_s", 0) for r in rows), "score", sum(r["score_s"] for r in rows),
              "total", report["seconds"], "peak", report["peak_rss"], "code bytes", rows[0]["bytes"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial", required=True)
    parser.add_argument("--isolate")
    parser.add_argument("--rounds")
    parser.add_argument("--replicas")
    parser.add_argument("--batches", nargs="+")
    parser.add_argument("--phases", nargs=2)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    data = read(ROOT / args.initial / "scores.json")
    config = read(ROOT.parents[1] / data["args"]["config"])
    if args.audit:
        audit(config, data["args"]["seeds"][0])
    if args.isolate:
        extra = read(ROOT / args.isolate / "scores.json")
        if any(data[k] != extra[k] for k in ("targets", "candidates")):
            raise ValueError("different inputs")
        data["runs"].extend(extra["runs"])
    first(data)
    if args.rounds:
        files = [read(ROOT / args.rounds / f"{n}.json") for n in data["args"]["trials"]]
        if args.replicas:
            for d, name in zip(files, data["args"]["trials"], strict=True):
                merge_replicas(d, read(ROOT / args.replicas / f"{name}.json"))
        rounds(files, config["selector"]["threshold"])
    if args.batches:
        batch_results(data, args.batches)
    if args.phases:
        old, new = [read(ROOT / name / "search.json") for name in args.phases]
        if any(old["args"][k] != new["args"][k] for k in ("config", "trials", "seeds", "workers")):
            raise ValueError("unmatched phase measurements")
        for r in old, new:
            print(r["args"]["phase"], "evaluations", sum(f["count"] for f in r["runs"]),
                  "seconds", r["seconds"], "peak", r["peak_rss"])


if __name__ == "__main__":
    main()
