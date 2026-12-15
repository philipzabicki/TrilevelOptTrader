"""Ladder simulation (1 -> 2 -> 4 seeds) on the stored meta v7 results (docs/meta_ladder_plan.md). Read-only."""
import json, statistics as st, sys
R = "data/results/trilevel/trilevel_meta_v7/"
L = json.load(open(R + "trials.json"))["trials"]
F = {t["name"]: t for t in json.load(open(R + "final.json"))["trials"]}
L = sorted([t for t in L if t["state"] == "COMPLETE"], key=lambda t: t["number"])
def sv(t, s):  # (value or None if inadmissible), known?
    if s in ("37", "38"):
        if t.get("labels_refused"): return None, True
        v = (t.get("seeds") or {}).get(s); return v, True
    f = F.get(t["name"])
    if f and s in f["seeds"]: return f["seeds"][s], True
    return None, False
noise2 = 0.487
for delta_sd in [0.0, 0.5, 1.0, 1.5, 2.0]:
    delta = delta_sd * noise2
    vals = {}; nseeds = 0; rung3 = []; out = []
    for t in L:
        v37, _ = sv(t, "37"); nseeds += 1
        if v37 is None: vals[t["name"]] = None; continue
        prev = [v for v in vals.values() if v is not None]
        med = st.median([v if v is not None else -9 for v in vals.values()]) if vals else -9
        if v37 < med: vals[t["name"]] = v37; continue
        v38, _ = sv(t, "38"); nseeds += 1
        if v38 is None: vals[t["name"]] = None; continue
        m2 = (v37 + v38) / 2
        full = {n: v for n, v in vals.items() if v is not None}
        lead = max(full.values()) if full else -9
        if m2 < lead - delta: vals[t["name"]] = m2; continue
        nseeds += 2; rung3.append(t["name"])
        v39, k39 = sv(t, "39"); v40, k40 = sv(t, "40")
        if k39 and k40:
            vals[t["name"]] = None if (v39 is None or v40 is None) else (v37 + v38 + v39 + v40) / 4
        else:
            vals[t["name"]] = m2  # unknown extra seeds: keep 2-seed mean (simulation limit)
    one = sum(1 for t in L)
    print(f"delta {delta_sd} x0.49: seed runs {nseeds} vs 250 (v7) = {nseeds/250:.0%}; rung3 {len(rung3)}: {rung3[:20]}")
    best = sorted([(v, n) for n, v in vals.items() if v is not None], reverse=True)[:5]
    print("   top:", [(n, round(v, 3)) for v, n in best])
