"""Stage-1 Hall of Fame v2: all leaders from stage1_hall_of_fame + trilevel_meta_v8 leader t187.

Leaves reports/stage1_hall_of_fame.json untouched (hashed in trilevel_meta_v8/plan.json).
Writes reports/stage1_hall_of_fame_v2.json (10 unique parameter sets).
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "data" / "results"
CURRENT = ("f_mode", "f", "h_min", "tau", "W")


def key(p: dict) -> tuple:
    return (p["f_mode"], p.get("f_hex"), p["h_min"], p.get("tau_hex"), p["W"])


def build_v2() -> dict:
    v1 = json.loads((ROOT / "reports" / "stage1_hall_of_fame.json").read_text(encoding="utf-8"))
    rows = list(v1["hall_of_fame"])
    seen = {key(r["params"]): f"{r['study']}/{r['leader']}" for r in rows}

    led8 = json.loads((RES / "trilevel/trilevel_meta_v8/trials.json").read_text(encoding="utf-8"))
    fc1 = json.loads((RES / "trilevel/stage1_final_check_1/result.json").read_text(encoding="utf-8"))
    t187 = next(x for x in led8["trials"] if x["name"] == "t187")
    fc_t187 = next(x for x in fc1["trials"] if x["name"] == "t187")
    p = t187["params"]
    full = all(k in p for k in CURRENT if not (k == "f" and p.get("f_mode") != "finite"))
    if not full:
        raise RuntimeError("t187 missing current parameter keys")
    k = key(p)
    how = (
        "highest raw 4-seed SQN (+0.576) in meta v8 and winner of stage1_final_check_1 "
        "(+0.531 across 7/7 positive seeds 42-48; user 2026-12-17 21:58 / 2026-12-21)"
    )
    rows.append({
        "study": "trilevel_meta_v8",
        "objective": led8.get("objective"),
        "leader": "t187",
        "value": float(fc_t187["final_value"]),
        "raw_Y": float(t187["Y"]),
        "how_chosen": how,
        "complete_trials": sum(1 for x in led8["trials"] if x["state"] == "COMPLETE"),
        "full_current_params": True,
        "params": p,
        "same_params_as": seen.get(k),
        "how": how,
    })
    return {
        "rule": "user 2026-12-15 / 2026-12-21: one leader per stage-1 study by that study's own metric "
                "(incl. trilevel_meta_v8 leader t187); full current parameter set (f_mode, f, h_min, tau, W)",
        "hall_of_fame": rows,
        "unique_param_sets": len({key(r["params"]) for r in rows}),
        "excluded": v1["excluded"],
    }


def main() -> None:
    out = build_v2()
    dest = ROOT / "reports" / "stage1_hall_of_fame_v2.json"
    dest.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {dest} ({len(out['hall_of_fame'])} entries, {out['unique_param_sets']} unique parameter sets)")
    for r in out["hall_of_fame"]:
        p = r["params"]
        fstr = "unlimited" if p.get("f") is None else f"{p['f']:.4g}"
        dup = f"  = {r['same_params_as']}" if r["same_params_as"] else ""
        print(f"  {r['study']:30} {r['leader']:5} {r['value']:+.4f}  f={fstr} h_min={p['h_min']} tau={p['tau']:.3g} W={p['W']}{dup}")


if __name__ == "__main__":
    main()
