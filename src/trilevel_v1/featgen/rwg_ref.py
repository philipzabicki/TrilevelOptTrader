"""Reproduction of the delivered prototype before any market evaluation (instruction section 2).

The reference scripts are kept verbatim in tests/data/rwg_prototype (file hashes checked). They are executed from
their source with two textual additions that do not change any computed value: the driver loop at the end of the
file is cut off, and the line that stores a case result also records the chosen rule index, the tempered amplitude,
the three shifted values and the h source; the arrays (x, the cases, the a / b / c rows) are captured right before
the case loop. The port (featgen/rwg.py) then runs on exactly those captured arrays, seeds and splits."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np

from . import rwg

ROOT = Path(__file__).resolve().parents[3]
REF_DIR = ROOT / "tests" / "data" / "rwg_prototype"
ARCHIVE_SHA256 = "1e70759cdf2b31012ee9d384e94fb40b8751235835cffeb49953706124cb9391"
FILE_SHA256 = {
    "proba_repo.py": "c4bb6425673a5d1946dd5cba51405f722368291eb40e1c7573e0becb27001611",
    "proba_graniczna.py": "c39655dfaade46f94cf641d6a2ff9a70797d184925c796fcc0ed69d91302eb1d",
    "feature_info_control.py": "15493307dd88bed223803e57a285342f42704edef1a019674e4818a3bff345ef",
    "pierwsza_wersja.py": "d5b0a90463e62369e1b750551a84d595e1a4f22ccc4e82126e98d02698bb8ff0",
    "README.md": "be0d027f50c9be9a6a0360892ceef92dcebe92861f2e2bf2a778d3fd2bdd7129",
}
STORE = "ans[name]=(raw,raw-max(0,*extra),perf_counter()-start)"
LOOP = "    for name,Z,Q in cases:"
SUITES = {"repo": {"file": "proba_repo.py", "cut": "for regime in", "seeds": (37, 38, 39),
                   "regimes": ("iid", "persistent")},
          "graniczna": {"file": "proba_graniczna.py", "cut": "for enriched in", "seeds": (137, 138, 139),
                        "regimes": (None,)}}


def check_files() -> dict:
    out = {}
    for name, want in FILE_SHA256.items():
        got = hashlib.sha256((REF_DIR / name).read_bytes()).hexdigest()
        if got != want:
            raise RuntimeError(f"reference file {name} differs from the delivered archive")
        out[name] = got
    return out


def _reference_run(suite: str):
    """The reference `run` function with the capture hooks (see the module docstring)."""
    s = SUITES[suite]
    src = (REF_DIR / s["file"]).read_text(encoding="utf-8")
    src = src[:src.index("\n" + s["cut"])]
    if src.count(STORE) != 1 or src.count(LOOP) != 1:
        raise RuntimeError("reference source does not have the expected structure")
    src = src.replace(STORE, STORE + "; TRACE[name]=dict(raw=raw,extra=list(extra),ix=int(ix),amp=amp.copy(),"
                                     "h_bin=bool(losses[i]<lossr),h_col=int(i))")
    src = src.replace(LOOP, "    CAP.update(x=x,a=a,b=b,c=c,cases=cases)\n" + LOOP)
    ns = {"TRACE": {}, "CAP": {}}
    if "feature_info_control" not in sys.modules:  # the reference imports its own generator module inside run()
        import importlib.util
        spec = importlib.util.spec_from_file_location("feature_info_control", REF_DIR / "feature_info_control.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        sys.modules["feature_info_control"] = mod
    exec(compile(src, str(REF_DIR / s["file"]), "exec"), ns)
    return ns


def shift_rows(suite: str, c: np.ndarray) -> list[np.ndarray]:
    """Rows whose Z value replaces the Z of the validation rows c, as in the reference."""
    n = len(c)
    shifts = [n // 5, n // 2, 4 * n // 5]
    if suite == "repo":
        return [18432 + (c - 18432 - 3 * s) % 6144 for s in shifts]
    return [np.roll(c, s) for s in shifts]


def port_run(suite: str, cap: dict) -> dict:
    """The port on the captured reference arrays (no adapter, no other split)."""
    x, a, b, c = cap["x"], cap["a"], cap["b"], cap["c"]
    xp = rwg.XPrep(x[a], x[b], x[c])
    rows = shift_rows(suite, c)
    qps, out = {}, {}
    for name, Z, Q in cap["cases"]:
        if id(Q) not in qps:
            qps[id(Q)] = rwg.QPrep(xp, Q[a], Q[b], Q[c], enriched=True)
        r = rwg.evaluate(qps[id(Q)], Z[a], Z[b], Z[c], [Z[rw] for rw in rows])
        out[name] = r
    return out


def compare(log=print) -> dict:
    """Reference vs port for every suite / regime / seed / case: rule index, amplitude, raw and shifted values."""
    files = check_files()
    rows = []
    worst = {"raw": 0.0, "shift": 0.0, "amp": 0.0, "score": 0.0}
    mismatch = []
    for suite, s in SUITES.items():
        ns = _reference_run(suite)
        for regime in s["regimes"]:
            if regime is not None:
                ns["regime"] = regime
            for seed in s["seeds"]:
                ns["TRACE"].clear()
                ns["CAP"].clear()
                ans = ns["run"](seed, 150, True)
                port = port_run(suite, ns["CAP"])
                for name, ref in ns["TRACE"].items():
                    pr = port[name]
                    ref_score = ans[name][1]
                    p_score = pr["g_mean"][0] - max(0, *pr["g_mean"][1:])
                    d = {"raw": abs(pr["g_mean"][0] - ref["raw"]),
                         "shift": float(np.max(np.abs(np.array(pr["g_mean"][1:]) - np.array(ref["extra"])))),
                         "amp": float(np.max(np.abs(np.array(pr["amp"]) - ref["amp"]))),
                         "score": abs(p_score - ref_score)}
                    same_rule = pr["rule"]["index"] == ref["ix"]
                    same_h = (pr["h_source"] != "ridge") == ref["h_bin"] and \
                        (not ref["h_bin"] or pr["h_source"] == f"bin:{ref['h_col']}")
                    for k_ in worst:
                        worst[k_] = max(worst[k_], d[k_])
                    if not (same_rule and same_h):
                        mismatch.append((suite, regime, seed, name))
                    rows.append({"suite": suite, "regime": regime or "", "seed": seed, "case": name,
                                 "ref_raw": float(ref["raw"]), "ref_score": float(ref_score),
                                 "ref_shift": [float(v) for v in ref["extra"]], "ref_rule": ref["ix"],
                                 "ref_amp": [float(v) for v in ref["amp"]],
                                 "port_raw": pr["g_mean"][0], "port_score": float(p_score),
                                 "port_shift": pr["g_mean"][1:], "port_rule": pr["rule"], "port_amp": pr["amp"],
                                 "h_source": pr["h_source"], "temper": pr["temper"], "rules": pr["rules"],
                                 "same_rule": bool(same_rule), "same_h": bool(same_h), "abs_diff": d})
        log(f"reference suite {suite}: {sum(1 for r in rows if r['suite'] == suite)} cases compared")
    return {"files": files, "archive_sha256": ARCHIVE_SHA256, "cases": rows, "n_cases": len(rows),
            "max_abs_diff": worst, "rule_or_h_mismatches": mismatch, "tolerance": 1e-12,
            "ok": not mismatch and max(worst.values()) <= 1e-12}
