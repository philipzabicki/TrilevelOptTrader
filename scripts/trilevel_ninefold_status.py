"""Readable, read-only view of the frozen v3 ledger and current checkpoints."""
from __future__ import annotations

import argparse
from trilevel_v1.extopt import common as C, ninefold as N, run as R, student as ST
from trilevel_v1.extopt.generator_budget import allocate

ORIGINS = {"pilot_recomputed": "pilot", "random": "losowa", "TPE": "TPE"}


def number(x, digits=3):
    return format(x, f".{digits}g").replace(".", ",")


def percent(x):
    return f"{x:+.2%}".replace(".", ",")


def params(p):
    f = "bez limitu" if p["f_mode"] == "unlimited" else number(p["f"], 6)
    return f"f={f}  h={p['h_min']}  tau={number(p['tau'], 6)}  W={p['W']}"


def duration(seconds):
    minutes = round(seconds / 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours} h {minutes:02d} min" if hours else f"{minutes} min"


def progress(cfg, trial):
    tid = trial["teacher_id"]
    od = C.trial_dir(cfg, tid)
    es = C.jread(od / "early_stopping.json")
    cp = C.jread(od / "calibration_progress.json")
    folds = sum(bool(ST.load_result(cfg, tid, k)) for k in range(9))
    if es:
        return [f"  Replay i kontrola: {folds}/9 foldów | wybrana wspólna epoka {es['selected_epochs']}"]
    if cp:
        stop = cp["stopping"]
        return [f"  Trening: wspólna epoka {stop['epochs_common']}/15 | najlepsza {stop['best_epoch']}"
                f" | średnie J={number(stop['best'], 6)}"]
    budgets = allocate(cfg["features"]["generator_budget_per_generation"])
    total = 0
    current = None
    any_study = False
    for generation in (1, 2):
        for name, limit in budgets.items():
            rec = C.jread(C.fold_dir(cfg, tid, 9) / "features/studies" / f"g{generation}_{name}.json")
            any_study = any_study or rec is not None
            count = sum(e.get("score") is not None for e in rec.get("evals", {}).values()) if rec else 0
            total += count
            if current is None and (rec is None or rec.get("status") != "COMPLETE"):
                current = (generation, name, count, limit)
    limit = 2 * sum(budgets.values())
    if not any_study:
        return ["  Przygotowanie ścieżek Oracle’a i miękkich targetów do selekcji cech."]
    if current:
        generation, name, count, share = current
        return [f"  Cechy: {total}/{limit} ({total / limit:.0%}) | generacja {generation}/2"
                f" | {name} {count}/{share}"]
    return [f"  Cechy: {total}/{limit} | przygotowanie danych do treningu dziewięciu modeli"]


def detail(cfg, trial):
    out = [f"Szczegóły {trial['name']} ({ORIGINS.get(trial['origin'], trial['origin'])})"]
    p = trial["params"]
    f = "bez limitu" if p["f_mode"] == "unlimited" else repr(p["f"])
    out += [f"  f: {f}   h_min: {p['h_min']}   tau: {p['tau']!r}   W: {p['W']}"]
    s = trial.get("summary")
    if s:
        out += [f"  Y: {trial['Y']:.12g}   zwrot geometryczny: {percent(s['geometric_return'])}"
                f"   epoka: {s['selected_epochs']}", "",
                "  Fold  Walidacja UTC              Kapitał USDC     Zwrot",
                "  " + "-" * 60]
        for k, (end, ret) in enumerate(zip(s["fold_equity_final"], s["fold_returns"])):
            result = ST.load_result(cfg, trial["teacher_id"], k)
            period = " - ".join(x[:10] for x in result["valid_utc"]) if result else "brak dat w artefakcie"
            out.append(f"  {k:>4}  {period:<25} {end:>12,.2f} {percent(ret):>10}")
        out += ["", f"  Suma PnL dziewięciu osobnych rachunków: "
                f"{s['sum_pnl_nine_separate_accounts_usdc']:,.2f} USDC."]
    else:
        out += progress(cfg, trial)
    return out


def render(cfg, ledger=None, trial_name=None):
    ledger = ledger if ledger is not None else R.load_ledger(cfg)
    if ledger is None:
        return ["Brak zapisanego study v3."]
    if trial_name is not None:
        wanted = f"t{int(trial_name.removeprefix('t')):02d}"
        trial = next((t for t in ledger["trials"] if t["name"] == wanted), None)
        if trial is None:
            raise ValueError(f"Brak próby {wanted} w ledgerze.")
        return detail(cfg, trial)
    complete, budget = R.n_evaluated(ledger), R.authorised(ledger)
    remaining = max(0, budget - complete)
    out = [f"TRILEVEL v3 | ukończone {complete}/{budget} | pozostało {remaining}", ""]
    waiting = next((t for t in ledger["trials"] if t["state"] != R.COMPLETE), None)
    if waiting:
        if remaining:
            label = "W TRAKCIE" if waiting["state"] == R.RUNNING else "DO WYKONANIA"
            out += [f"{label}: {waiting['name']} ({ORIGINS.get(waiting['origin'], waiting['origin'])})",
                    f"  {params(waiting['params'])}", *progress(cfg, waiting)]
        else:
            out += [f"BUDŻET WYKONANY | następna {waiting['name']} czeka bez oceny."]
    times = [t["wall_s_this_session"] for t in ledger["trials"]
             if t["state"] == R.COMPLETE and t.get("wall_s_this_session", 0) > 0]
    if remaining and times:
        estimate = remaining * sum(times) / len(times)
        out += [f"  Orientacyjnie pozostało: {duration(estimate)} (średni czas ukończonych ocen)."]
    out += ["", "WYNIKI — najlepszy zwrot na górze", "",
            f"{'Poz.':>4} {'Próba':<5} {'Źródło':<6} {'f':>8} {'h':>4} {'tau':>8} {'W':>3}"
            f" {'Ep.':>3} {'Zwrot geom.':>12} {'Min. fold':>10} {'+/9':>4}", "-" * 77]
    for rank, trial in enumerate(N.ranking(ledger["trials"]), 1):
        s, p = trial["summary"], trial["params"]
        f = "bez lim." if p["f_mode"] == "unlimited" else number(p["f"], 4)
        worst = min(s["fold_returns"])
        out.append(f"{rank:>4} {trial['name']:<5} {ORIGINS.get(trial['origin'], trial['origin']):<6}"
                   f" {f:>8} {p['h_min']:>4} {number(p['tau']):>8} {p['W']:>3}"
                   f" {s['selected_epochs']:>3} {percent(s['geometric_return']):>12}"
                   f" {percent(worst):>10} {s['positive_folds']:>2}/9")
    if not complete:
        out.append("Brak ukończonych ocen.")
    out += ["", "Poz. = miejsce w rankingu; Próba = stały identyfikator tXX.",
            "Zwrot geom. = średni geometryczny zwrot 9 osobnych rachunków po 10 000 USDC.",
            "Ep. = wspólna epoka po J | Min. fold = najgorszy zwrot | +/9 = dodatnie foldy.",
            "Parametry w tabeli są skrócone. Pełne wartości i foldy: -Status -Trial t05."]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", help="np. t05 albo 5: pełne parametry i dziewięć foldów")
    args = parser.parse_args()
    try:
        lines = render(N.config(), trial_name=args.trial)
    except ValueError as exc:
        parser.error(str(exc))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
