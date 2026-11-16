"""Read-only display and optional proposal replay for the trilevel meta-study."""
from __future__ import annotations

import argparse
import math

from . import common as C
from . import meta
from . import run as R
from . import space as S
from . import student_objective as SO


def return_pct(log_ratio):
    if log_ratio is None:
        return "—"
    return f"{100 * math.expm1(log_ratio):+.2f}%"


def status_lines(ledger, equity0):
    trials = ledger.get("trials", [])
    if not trials:
        return ["Brak zapisanych prób."]
    lines = [f"Budżet: {R.n_evaluated(ledger)}/{R.authorised(ledger)} pełnych ocen ukończonych."]
    if ledger.get("objective") == SO.OBJECTIVE:
        lines.append("Cel TPE: wynik studenta po kosztach. Oracle w tabeli służy do porównania.")
    header = ("Próba", "Stan", "Źródło", "f", "h_min", "τ", "W", "Oracle", "Student", "PnL studenta USDC")
    rows = []
    for t in trials:
        p = t["params"]
        f = "bez limitu" if p["f_mode"] == "unlimited" else f"{p['f']:.5g}"
        y = t.get("Y")
        pnl = "—" if y is None else f"{equity0 * math.expm1(y):+,.2f}".replace(",", " ")
        source = t["origin"].upper()
        if source == "TPE":
            source = "TPE Student" if t.get("sampler", {}).get("objective") == SO.OBJECTIVE else "TPE Oracle+Student"
        rows.append((t["name"], t["state"], source, f, str(p["h_min"]), f"{p['tau']:.6g}",
                     str(p["W"]), return_pct(t.get("X")), return_pct(y), pnl))
    widths = [max(len(s) for s in column) for column in zip(header, *rows)]
    for row in [header, *rows]:
        lines.append("  ".join(s.ljust(w) if i < 3 else s.rjust(w)
                               for i, (s, w) in enumerate(zip(row, widths))))
    lines.append(f"Oracle i Student: zwrot po kosztach. Kapitał początkowy studenta: {equity0:g} USDC.")
    if ledger.get("objective") == SO.OBJECTIVE:
        best = max((t for t in trials if t["state"] == R.COMPLETE), key=lambda t: t["Y"], default=None)
        if best is not None:
            lines.append(f"Lider: {best['name']}, Student {return_pct(best['Y'])}, "
                         f"PnL {equity0 * math.expm1(best['Y']):+.2f} USDC (największe Y).")
    last = trials[-1]
    info = last.get("sampler", {})
    if last["origin"] == "tpe" and "n_told" in info:
        lines.append(f"{last['name']}: zapis samplera obejmuje {info['n_told']} wcześniejszych wyników.")
    return lines


def verify_sampler(cfg, ledger):
    """Regenerate proposals from strictly earlier results in memory; never fit a model or write a trial."""
    import optuna

    startup = S.lhs_plan(cfg)
    history = []
    verified = 0
    for i, t in enumerate(ledger.get("trials", [])):
        if i != t["number"]:
            raise ValueError(f"{t['name']}: nieciągła numeracja prób")
        if t["origin"] == "lhs":
            proposal = startup[i]
        elif t["origin"] == "tpe":
            saved_version = t.get("sampler", {}).get("optuna")
            if saved_version and saved_version != optuna.__version__:
                raise ValueError(f"{t['name']}: zapisana Optuna {saved_version}, zainstalowana {optuna.__version__}")
            if t.get("sampler", {}).get("objective") == SO.OBJECTIVE:
                observations = [{"params": row["params"], "Y": row["Y"]} for row in history]
                proposal = SO.propose(cfg, observations, i)
            else:
                trace = {}
                proposal = S.propose(cfg, history, i, trace)
                if not trace["model_based"] or trace["n_told"] != i:
                    raise ValueError(f"{t['name']}: TPE nie użył pełnej historii")
            verified += 1
        else:
            raise ValueError(f"{t['name']}: nieznane źródło {t['origin']}")
        if S.record(proposal) != t["params"]:
            raise ValueError(f"{t['name']}: odtworzone parametry różnią się od zapisanych")
        if t["state"] == R.COMPLETE:
            history.append({"params": proposal, "X": t["X"], "Y": t["Y"]})
    return verified


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-sampler", action="store_true")
    args = parser.parse_args()
    cfg = meta.config()
    ledger = R.load_ledger(cfg) or {}
    for line in status_lines(ledger, cfg["replay"]["equity0"]):
        print(line)
    if args.verify_sampler and ledger:
        print(f"Odtworzono dokładnie {verify_sampler(cfg, ledger)} propozycji TPE z wcześniejszych wyników.")


if __name__ == "__main__":
    main()
