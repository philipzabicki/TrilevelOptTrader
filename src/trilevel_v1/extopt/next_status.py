"""Read-only v4 status and small progress records for the coordinator and worker."""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timedelta
from statistics import median
from zoneinfo import ZoneInfo

from . import common as C, run as R
from .student_objective import objective_value
from .study_status import return_pct

TIME_WINDOW_FILE = "time_window.json"
LOCAL_ZONE = ZoneInfo("Europe/Warsaw")
REFRESH_SECONDS = 5

STAGES = {
    "market": "Wczytywanie developmentu",
    "oracle": "Oracle na całym developmencie",
    "labels": "Wyliczanie miękkich etykiet",
    "features": "Selekcja cech v5",
    "student_inputs": "Przygotowanie wejść Studenta",
    "calibration": "Wybór liczby epok GRU",
    "refit": "Końcowy trening GRU",
    "prediction": "Predykcje dla lipcowego replayu",
    "replay": "Lipcowy replay Studenta",
}


@contextmanager
def session(directory):
    import psutil

    path = directory / "session.json"
    rec = {"pid": os.getpid(), "process_created": psutil.Process().create_time(), "started_at": C.now()}
    C.jwrite(rec, path)
    try:
        yield
    except BaseException as e:
        C.jwrite(dict(rec, ended_at=C.now(), error=f"{type(e).__name__}: {e}"[:500]), path)
        raise
    else:
        C.jwrite(dict(rec, ended_at=C.now()), path)


def running(record):
    import psutil

    if not record or "ended_at" in record:
        return False
    try:
        return psutil.Process(record["pid"]).create_time() == record["process_created"]
    except psutil.Error:
        return False


def progress(out, stage, **details):
    path = out / "progress.json"
    old = C.jread(path) or {}
    now = C.now()
    since = old["since"] if old.get("stage") == stage else now
    C.jwrite({"stage": stage, "since": since, "updated_at": now, **details}, path)


def feature_progress(out, plan):
    sequence = C.jread(out / "sequence.json") or {}
    done = {s["step"]: s["n_valid"] for s in sequence.get("steps", []) if s["status"] == R.COMPLETE}
    order, budget = plan["feature_order"], plan["feature_budget_per_generator"]
    detail = {"steps_done": len(done), "steps_total": len(order) * plan["generations"],
              "configs_done": sum(done.values()), "configs_total": sum(budget.values()) * plan["generations"]}
    for g in range(1, plan["generations"] + 1):
        for family in order:
            step = f"g{g}_{family}"
            if step not in done:
                study = C.jread(out / "studies" / f"{step}.json") or {}
                count = sum(e.get("score") is not None for e in study.get("evals", {}).values())
                return dict(detail, generation=g, generations=plan["generations"], generator=family,
                            generator_done=count, generator_total=budget[family],
                            configs_done=detail["configs_done"] + count)
    return detail


def snapshot(directory, protocol, equity0):
    record = C.jread(directory / "session.json")
    ledger = C.jread(directory / "trials.json")
    live = running(record)
    if ledger is None:
        state = "STARTING" if live else "INTERRUPTED" if record else "NOT_STARTED"
        return {"protocol_version": protocol, "status": state, "authorised": 0, "complete": 0, "session": record}
    complete, authorised = R.n_evaluated(ledger), R.authorised(ledger)
    state = "RUNNING" if live else "BUDGET_COMPLETE" if complete == authorised else "INTERRUPTED"
    window = C.jread(directory / TIME_WINDOW_FILE)
    window_active = running(window)
    if not live and window_active:
        state = "BETWEEN_TRIALS"
    trials = ledger["trials"]
    current = next((t for t in trials if t["state"] == R.RUNNING), None)
    queued = [t for t in trials if t["state"] == R.PENDING]
    waiting = min(len(queued), authorised - complete - int(current is not None))
    leader = max((t for t in trials if t["state"] == R.COMPLETE),
                 key=lambda t: (objective_value(t), -t["number"]), default=None)
    if leader:
        saved = C.jread(directory / "teachers" / leader["teacher_id"] / "result.json") or {}
        reference = saved.get("oracle", {}).get("reference", {})
        leader = dict(leader, equity_final=saved.get("student", {}).get("equity_final"),
                      oracle_K=reference.get("requested_K"))
    active = None
    if current is not None:
        out = directory / "teachers" / current["teacher_id"]
        p = C.jread(out / "progress.json") or {}
        if p.get("stage") == "features":
            plan = C.jread(directory / "plan.json")
            if plan is not None:
                p.update(feature_progress(out / "fold0" / "features", plan))
        active = dict(current, progress=p)
    return {"protocol_version": protocol, "status": state, "authorised": authorised, "complete": complete,
            "waiting": waiting, "next_unfunded": queued[-1]["name"] if len(queued) > waiting else None,
            "equity0": equity0, "session": record, "active": active, "leader": leader, "trials": trials,
            "time_window": window, "time_window_active": window_active,
            "latest_grant": ledger["budget"]["grants"][-1] if ledger["budget"]["grants"] else None,
            "objective_policy": ledger.get("objective_policy")}


def elapsed(start):
    return duration((datetime.fromisoformat(C.now()) - datetime.fromisoformat(start)).total_seconds())


def duration(seconds):
    seconds = max(0, int(seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, seconds = divmod(rest, 60)
    return f"{hours:d} h {minutes:02d} min {seconds:02d} s" if hours else f"{minutes:d} min {seconds:02d} s"


def source(trial):
    origin = trial["origin"]
    if origin == "source_oracle":
        return f"{trial['source_trial']} z v3"
    return {"lhs": "losowanie LHS", "tpe": "TPE"}.get(origin, origin)


def trial_table(status):
    header = ("Próba", "Stan", "Źródło", "f", "h_min (min)", "τ", "W (min)", "Oracle", "Student", "Y Studenta")
    show_objective = status.get("objective_policy") is not None
    if show_objective:
        header += ("Y TPE",)
    rows = [header]
    states = {R.COMPLETE: "ukończona", R.RUNNING: "w toku" if status["status"] == "RUNNING" else "przerwana",
              R.PENDING: "w kolejce"}
    for t in status["trials"]:
        p, y = t["params"], t["Y"]
        state = "poza budżetem" if t["name"] == status["next_unfunded"] else states[t["state"]]
        f = "bez limitu" if p["f_mode"] == "unlimited" else f"{p['f']:.8g}"
        student = "≤−100%" if y == -math.inf else return_pct(y)
        objective = "—" if y is None else f"{y:.6f}"
        row = (t["name"], state, source(t), f, str(p["h_min"]), f"{p['tau']:.8g}", str(p["W"]),
               return_pct(t["X"]), student, objective)
        if show_objective:
            value = objective_value(t)
            row += ("—" if value is None else f"{value:.6f}",)
        rows.append(row)
    widths = [max(map(len, column)) for column in zip(*rows)]
    return ["  ".join(s.ljust(w) if i < 3 else s.rjust(w) for i, (s, w) in enumerate(zip(row, widths)))
            for row in rows]


def batch_lines(status, now, completed):
    complete, authorised = status["complete"], status["authorised"]
    remaining = authorised - complete
    if status.get("time_window_active"):
        window = status["time_window"]
        return [f"W tym oknie ukończono {complete - window['start_completed']} prób"]
    grant = status.get("latest_grant")
    if not grant or grant["n"] <= 0:
        return []
    budget = grant["n"]
    done = max(0, min(budget, budget - remaining))
    result = [f"Seria: {done}/{budget} ({done / budget:.0%})  |  pozostało {remaining}"]
    if not remaining or status["status"] != "RUNNING":
        return result

    started = datetime.fromisoformat(status["session"]["started_at"])
    if grant.get("t"):
        started = max(started, datetime.fromisoformat(grant["t"]))
    samples = []
    for trial in completed[-10:]:
        if trial.get("reused_from") or not trial.get("told_at") or not trial.get("proposed_at"):
            continue
        end = datetime.fromisoformat(trial["told_at"])
        begin = max(started, datetime.fromisoformat(trial["proposed_at"]))
        if end > begin:
            samples.append((end - begin).total_seconds())
    if not samples:
        return result + ["Szacowany koniec pojawi się po pierwszej ukończonej próbie tej sesji."]
    per_trial = median(samples)
    seconds_left = remaining * per_trial
    active = status.get("active")
    if active and active.get("proposed_at"):
        begin = max(started, datetime.fromisoformat(active["proposed_at"]))
        seconds_left -= min(per_trial, max(0, (now - begin).total_seconds()))
    end = (now + timedelta(seconds=seconds_left)).astimezone(LOCAL_ZONE)
    result.append(f"Szacowany koniec: {end:%d.%m %H:%M %Z}  |  około {duration(seconds_left)}")
    result.append(f"Tempo: {duration(per_trial)}/próbę (mediana z {len(samples)})")
    return result


def lines(status, *, compact=False):
    state = status["status"]
    title = {"RUNNING": "w toku", "STARTING": "uruchamianie", "NOT_STARTED": "przed startem",
             "INTERRUPTED": "przerwane", "BUDGET_COMPLETE": "budżet ukończony",
             "BETWEEN_TRIALS": "między próbami"}[state]
    result = [f"{status['protocol_version']}  |  {title}",
              f"Próby: {status['complete']} / {status['authorised']} ukończonych"]
    if status.get("waiting"):
        result[-1] += f"  |  {status['waiting']} w kolejce"
    if compact:
        now = datetime.fromisoformat(C.now())
        completed = [t for t in status.get("trials", []) if t["state"] == R.COMPLETE]
        result.extend(batch_lines(status, now, completed))
    rec = status["session"]
    if not compact and rec and state in ("RUNNING", "STARTING"):
        result.append(f"Proces: PID {rec['pid']}  |  czas sesji {elapsed(rec['started_at'])}")
    if rec and rec.get("error"):
        result.append(f"Ostatni błąd: {rec['error']}")
    window = status.get("time_window")
    if window:
        if status.get("time_window_active"):
            end = datetime.fromisoformat(window["deadline"]).astimezone(LOCAL_ZONE)
            result.append(f"Okno TPE  |  uruchamianie prób do {end:%d.%m %H:%M %Z}")
        elif state != "RUNNING" and window.get("stop_reason") == "user_requested_pause_after_current_trial":
            result.append("Okno TPE  |  wstrzymane na polecenie użytkownika po ukończeniu próby")
        if window.get("error") and (status.get("time_window_active") or state != "RUNNING"):
            result.append(f"Błąd kontynuacji: {window['error']}")
    t = status.get("active")
    if t:
        info = t["progress"]
        result.extend(["", f"Bieżąca próba {t['name']} ({source(t)})"])
        if info:
            result.append(f"Etap: {STAGES.get(info['stage'], info['stage'])}")
            if state == "RUNNING":
                result[-1] += f"  |  {elapsed(info['since'])}"
            if info["stage"] == "features" and "steps_total" in info:
                result.append(f"  Ukończone etapy: {info['steps_done']}/{info['steps_total']}"
                              f"  |  konfiguracje: {info['configs_done']}/{info['configs_total']}")
                if "generator" in info:
                    result.append(f"  Przejście {info['generation']}/{info['generations']}"
                                  f"  |  {info['generator']} {info['generator_done']}/{info['generator_total']}")
            if "epochs" in info:
                result.append(f"  Epoki: {info['epochs']}/{info['limit']}")
                if info.get("best_epoch"):
                    result[-1] += f"  |  najlepsza: {info['best_epoch']} (J={info['best_J']:.6f})"
    best = status.get("leader")
    if best:
        y, equity0 = best["Y"], status["equity0"]
        equity = best["equity_final"]
        if equity is None and math.isfinite(y):
            equity = equity0 * math.exp(y)
        leader = f"Lider: {best['name']}  |  Y TPE={objective_value(best):.5f}"
        if equity is not None:
            leader += f"  |  Student {equity / equity0 - 1:+.2%} po kosztach  |  kapitał {equity:,.2f} USDC"
        p = best["params"]
        f_value = "bez limitu" if p["f_mode"] == "unlimited" else f"{p['f']:.8g}"
        oracle = f"Oracle lidera: {return_pct(best['X'])} w lipcu"
        if best["X"] is not None:
            oracle += f"  |  X={best['X']:.5f}"
        params = f"  f={f_value}  |  h_min={p['h_min']} min  |  τ={p['tau']:.8g}  |  W={p['W']} min"
        if best.get("oracle_K") is not None:
            params += f"  |  K={best['oracle_K']}"
        result.extend(["", leader, oracle, params])
    if compact and completed:
        result.extend(["", "Ostatnie wyniki lipcowe",
                       *(f"  {t['name']}  |  Student {return_pct(t['Y'])} po kosztach"
                         f"  |  Oracle {return_pct(t['X'])}" for t in reversed(completed[-3:]))])
    elif not compact and status.get("trials"):
        result.extend(["", "Wszystkie próby. Zwroty Oracle’a i Studenta dotyczą lipca.", *trial_table(status)])
    if compact:
        result.extend(["", f"Odczyt {now.astimezone(LOCAL_ZONE):%H:%M:%S %Z}"])
    return result


def main(argv=None):
    from . import next_study as study

    parser = argparse.ArgumentParser(description="Bieżący postęp study v4")
    parser.add_argument("--watch", action="store_true", help="odświeżaj podgląd co 5 sekund")
    args = parser.parse_args(argv)
    cfg = study.config()
    try:
        while True:
            result = lines(study.status(cfg), compact=True)
            if args.watch:
                if sys.stdout.isatty():
                    if os.name == "nt":
                        os.system("cls")
                    else:
                        print("\033[2J\033[H", end="")
                result.append("Odświeżanie co 5 s  |  Ctrl+C zamyka podgląd")
            print("\n".join(result), flush=True)
            if not args.watch:
                break
            time.sleep(REFRESH_SECONDS)
    except KeyboardInterrupt:
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
