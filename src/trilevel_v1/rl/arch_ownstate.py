"""Own-position imitation replay (diagnostic before PPO, configs/rl_arch_study_v1.json, step 3.4).

The S2 model of an architecture is replayed over the S2 validation minutes with the state each head would have from
its OWN decisions instead of the teacher's: side = the side the head chose at the previous decision (argmax of the
uncorrected distribution, the fixed decision rule), entry price = close of the decision minute at which it changed
side (fill at the next open ~ that close), entry_bps / 100 as in the teacher state. Minutes left out by the common
mask (repaired minute in the window) carry the position without a decision. Both heads run independently (one per
teacher). Reported next to the teacher-state numbers of the same model: position agreement with the teacher, number
of changes per type, hits / misses / false signals (same type within +-15 minutes).
"""
from __future__ import annotations

import json
import time

import numpy as np
import torch

from . import arch_imit as A


def _side_of(c: int) -> int:
    return 0 if c == 0 else (1 if c == 1 else -1)


def replay(model: A.ImitModel, X: torch.Tensor, rec: dict, k: int, chunk: int = 4096) -> dict:
    dev = X.device
    g = A.Gather(X, model.enc.W)
    rows = rec["rows"]
    close = rec["close"]
    side, entry = 0, np.nan
    pre_c, post_c = np.zeros(len(rows), np.int64), np.zeros(len(rows), np.int64)
    model.eval()
    with torch.no_grad():
        for i0 in range(0, len(rows), chunk):
            r = torch.from_numpy(rows[i0:i0 + chunk]).to(dev)
            m = model.enc.market(g(r))
            for j in range(len(r)):
                i = i0 + j
                eb = 0.0 if side == 0 else (entry / close[i] - 1.0) * 100.0
                s = torch.tensor([[float(side), eb]], dtype=torch.float32, device=dev)
                mj = tuple(x[j:j + 1] for x in m) if isinstance(m, tuple) else m[j:j + 1]
                e = model.enc.read(mj, s)
                c = int(model.heads[k](torch.cat([e, s], -1)).argmax(-1))
                pre_c[i] = A.cls(np.array([side]))[0]
                post_c[i] = c
                ns_ = _side_of(c)
                if ns_ != side:
                    side = ns_
                    entry = close[i] if ns_ != 0 else np.nan
    return {"pre": pre_c, "post": post_c}


def compare(own: dict, rec: dict, t: str) -> dict:
    tp, tq = rec[t]["pre"], rec[t]["post"]
    out = {"position_agreement": float((own["pre"] == tp).mean()), "types": {}}
    for ty, (a, b) in A.TYPE_CELL.items():
        o = (own["pre"] == a) & (own["post"] == b)
        tr = (tp == a) & (tq == b)
        hits, miss, false = A.match_events(rec["rows"], o, tr)
        out["types"][ty] = {"own_changes": int(o.sum()), "teacher_changes": int(tr.sum()), "hits": hits,
                            "misses": miss, "false_signals": false}
    out["own_changes_total"] = int((own["pre"] != own["post"]).sum())
    out["teacher_changes_total"] = int((tp != tq).sum())
    return out


def run(names: list[str], log=print) -> dict:
    plan = A._J(A.STUDY / "imitation_plan.json")
    by = {s["name"]: s for s in plan["specs"]}
    feat, d = A.prepared("S2", int(A.rp()["window_minutes"]))
    X, sc = A.table_on_device("S2", d)
    rec = d["valid"]
    rec["close"] = A.AO.load_part("t221", "S2", "valid")["close"][rec["rows"] - A.AO.load_part("t221", "S2",
                                                                                               "valid")["row"][0]]
    out = {}
    for nm in names:
        p = A.IMIT / "S2" / f"{nm}_s{plan['seed']}"
        dst = p / "ownstate.json"
        if dst.exists():
            out[nm] = A._J(dst)
            continue
        st = torch.load(p / "best.pt", map_location="cpu", weights_only=False)
        model = A.ImitModel(by[nm]["spec"], X.shape[1]).to(X.device)
        model.load_state_dict(st["state"])
        res = A._J(p / "result.json")
        r = {"name": nm, "teachers": {}}
        t0 = time.perf_counter()
        for k, t in enumerate(A.TEACHERS):
            own = replay(model, X, rec, k)
            c = compare(own, rec, t)
            tv = res["valid"][t]
            c["teacher_state"] = {ty: {f: tv["types"][ty][f] for f in ("predicted", "hits", "misses", "false_signals")}
                                  for ty in A.TYPES}
            c["teacher_state_changes_total"] = int(sum(tv["types"][ty]["predicted"] for ty in A.TYPES))
            r["teachers"][t] = c
        r["seconds"] = round(time.perf_counter() - t0, 1)
        A._JW(r, dst)
        log(json.dumps({"ownstate": nm, **{t: {k2: r["teachers"][t][k2] for k2 in ("position_agreement",
                                                                                  "own_changes_total",
                                                                                  "teacher_changes_total")}
                                          for t in A.TEACHERS}}))
        out[nm] = r
    return out
