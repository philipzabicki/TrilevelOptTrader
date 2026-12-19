"""Read-only progress and paired results for stage1_selector_pairs_1."""
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "data/results/trilevel/stage1_selector_pairs_1"
# The two concurrent controls include the Windows sleep of 16 Dec 2026 (see PERFORMANCE.md).
SLEEP_CONTROLS = {"t42_43", "t43_42"}


def read(path):
    return json.loads(path.read_bytes()) if path.exists() else None


def stale(status, now):
    """The coordinator normally writes its heartbeat every five seconds."""
    return bool(status["running"]) and (now-datetime.fromisoformat(status["updated"])).total_seconds() > 60


def validation_ce(record):
    folds = record["folds"]
    if len(folds) != 3 or any("validation_ce" not in f for f in folds):
        return None
    return np.average([f["validation_ce"] for f in folds], weights=[f["validation_rows"] for f in folds])


def describe(record):
    if not record:
        return "oczekuje"
    sqn = f"{record['value']:+.3f}" if record["admissible"] else "odrzucony"
    return f"{sqn}, {record['selection']['columns']} kolumn, {record['timing']['selection_s']:.0f} s"


def main():
    plan, status = read(RUN / "plan.json"), read(RUN / "status.json")
    if not plan or not status:
        raise SystemExit("Brak wyników eksperymentu")
    updated = datetime.fromisoformat(status["updated"]).astimezone()
    print(f"Gotowe {len(status['done'])} z {len(plan['jobs'])}. Aktualizacja {updated:%Y-%m-%d %H:%M:%S %z}")
    delayed = stale(status, datetime.now(timezone.utc))
    if delayed:
        print("Brak aktualizacji od ponad minuty. Ostatni zapis może być nieaktualny.")
    for kind, name, seed in status["failed"] + status["running"]:
        directory = RUN / kind / name / f"s{seed}"
        rounds = read(directory / "selection/rounds.json")
        search = read(directory / "selection/search.json")
        method = "nowa" if kind == "new" else "dotychczasowa"
        state = "błąd" if [kind, name, seed] in status["failed"] else "w toku"
        if delayed and state == "w toku":
            state = "nie potwierdzono działania"
        print(name, "ziarno", seed, method, state)
        if search:
            print("  oceniono", sum(search["waves"][-1].values()), search["waves"][-1])
        if rounds:
            print("  rundy", len(rounds["rounds"]), "przyjęte zestawy", len(rounds["accepted"]))
            if rounds.get("complete"):
                print("  miesiące z zapisem transakcji i oceny", sum(
                    path.with_suffix(".json").exists() for path in directory.glob("fold*.npz")))

    exp = plan["experiment"]
    times, scores, losses, complete, accepted = [], [], [], [], []
    uninterrupted, columns, sets = [], [], []
    for name in exp["trials"]:
        both = []
        for seed in exp["seeds"]:
            key = f"{name}_{seed}"
            old_path = (ROOT / plan["controls"][key] if key in plan["controls"] else
                        RUN / "control" / name / f"s{seed}/result.json")
            old = read(old_path)
            new = read(RUN / "new" / name / f"s{seed}/result.json")
            if not new and (not old or key in plan["controls"]):
                continue
            print(f"{name}, ziarno {seed} | stara {describe(old)} | nowa {describe(new)}")
            if not old or not new:
                continue
            if any(old[k] != new[k] for k in ("name", "teacher_id", "params", "seed")):
                raise ValueError(f"{key} mismatched controls")
            pair = (old, new)
            accepted.append([r["admissible"] for r in pair])
            times.append([r["timing"]["selection_s"] for r in pair])
            if key not in SLEEP_CONTROLS or key not in plan["controls"]:
                uninterrupted.append(times[-1])
            columns.append([r["selection"]["columns"] for r in pair])
            sets.append([r["selection"]["accepted"] for r in pair])
            loss = [validation_ce(r) for r in pair]
            if None not in loss:
                losses.append(loss)
            if all(r["admissible"] for r in pair):
                values = [r["value"] for r in pair]
                scores.append(values)
                both.append(values)
        if len(both) == 2:
            complete.append((name, both, new["params"]))
    if not times:
        return
    print("Kolejność wyników w parach to stara i nowa metoda.")
    print("Liczba przebiegów z policzalnym SQN", np.sum(accepted, axis=0), "na", len(times))
    if scores:
        before, after = np.array(scores).T
        gain = after - before
        print("Nowa metoda wygrała", int((gain > 0).sum()), "z", len(gain),
              "par, mediana zmiany SQN", np.median(gain))
    print("Czas selekcji w sekundach, mediany wszystkich par", np.median(times, axis=0))
    if len(uninterrupted) != len(times):
        print("Pary z uśpieniem komputera pominięte tylko w dodatkowym pomiarze czasu",
              len(times)-len(uninterrupted))
    for label, rows in [("Czas bez par z uśpieniem w sekundach", uninterrupted), ("Liczba zestawów", sets),
                        ("Liczba kolumn", columns), ("SQN", scores), ("Błąd predykcji", losses)]:
        if rows:
            print(label, "par", len(rows), "średnie", np.mean(rows, axis=0), "mediany", np.median(rows, axis=0))
    if complete:
        x = np.array([pair for _, pair, _ in complete])
        print("Oracle z dwoma porównywalnymi ziarnami", len(x))
        spread = abs(x[:, 0]-x[:, 1])
        print("Różnica SQN między ziarnami, mediany", np.median(spread, axis=0), "średnie", spread.mean(0))
        print("Mniejsza różnica w nowej metodzie", int((spread[:, 1] < spread[:, 0]).sum()), "z", len(x))
        for i, method in enumerate(("stara", "nowa")):
            means = x[:, :, i].mean(1)
            best = int(means.argmax())
            print(method, "lider", complete[best][0], means[best], complete[best][2])
            if len(x) >= 3 and np.all(np.ptp(x[:, :, i], axis=0) > 0):
                print("Korelacja rankingów", spearmanr(x[:, 0, i], x[:, 1, i]).statistic)


if __name__ == "__main__":
    main()
