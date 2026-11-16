from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

from trilevel_v1.extopt import meta, run as R, space as S
from trilevel_v1.extopt import student_objective as SO

# Completed trials and the unstarted proposal supplied at the objective change.
ROWS = [
    (1.0603119698059187, 7, .004975227354419431, 38, .9431200851412739, -.2570874225851509),
    (13.342500812591203, 160, .00026737005129090713, 22, 1.8093399366221277, -1.6515642472734164),
    (None, 194, .00244262383575195, 31, 1.6649341595406077, -1.627666926062435),
    (5.29780740345196, 88, .00012580946933791958, 53, 1.895844928176465, -1.170346368496538),
    (48.06050930986156, 36, .000605783574376502, 1, 3.197057711347984, -4.2063617888894),
    (.39508204916524614, 131, .005625717783123274, 12, .5598556751187731, -.20349966027698152),
    (5.995542783779131, 103, .0013545232516754028, 57, 1.9558696754832126, -1.3046676238519785),
    (1.7064938070664886, 220, .0003794485380324447, 46, 1.138327408677454, -.8932442752647539),
    (None, 104, .0011477306994251864, 58, 2.188587307632531, -2.09937325257302),
    (None, 58, .009215406558568433, 23, 2.718365427162368, -2.064990282621479),
    (None, 239, .009692154270579486, 20, 1.508954472151485, -1.0493140719440368),
    (None, 59, .00010254742857384901, 45, 2.7055563813390355, -2.9416668511430304),
    (None, 84, .00010561339559830961, 31, 2.3666433225216825, -2.167868324286663),
    (None, 53, .00020797350459975876, 7, 2.805779067911551, -3.3003793650545954),
    (36.136514719658045, 22, .0022539970711481145, 48, 3.73459947721899, -3.353747638667067),
    (None, 81, .0007046785248797889, 20, 2.400098161963463, -2.107735394553797),
    (6.2545166908826655, 147, .002629012839392681, 33, None, None),
]


def ledger():
    trials = []
    for i, (f, h, tau, w, x, y) in enumerate(ROWS):
        p = {"f_mode": "unlimited" if f is None else "finite", "f": f, "h_min": h, "tau": tau, "W": w}
        trial = R.new_trial(i, p, "lhs" if i < 8 else "tpe")
        trial.update(X=x, Y=y, state=R.COMPLETE if y is not None else R.PENDING)
        trials.append(trial)
    return {"trials": trials, "budget": {"grants": [{"n": 8}, {"n": 8}]}}


class StudentObjectiveTests(TestCase):
    def test_migration_preserves_results_and_grants(self):
        cfg, led = meta.config(), ledger()
        before = deepcopy(led)
        pending = dict(led["trials"][-1], sampler={"objective": SO.OBJECTIVE})
        with mock.patch.object(SO, "next_trial", return_value=pending) as generate, mock.patch.object(R, "save_ledger"):
            SO.migrate(cfg, led)
            SO.migrate(cfg, led)
        self.assertEqual(generate.call_count, 1)
        self.assertEqual(led["trials"][:16], before["trials"][:16])
        self.assertEqual(led["objective_change"]["superseded_pending"], before["trials"][-1])
        self.assertEqual(led["budget"], before["budget"])
        self.assertEqual(R.n_evaluated(led), 16)
        self.assertEqual(led["trials"][16]["state"], R.PENDING)
        for t in before["trials"]:
            t["X"] = 900
        self.assertEqual(SO.history(before), SO.history(led))
        self.assertTrue(all(set(row) == {"params", "Y"} for row in SO.history(led)))

    def test_proposal_failure_keeps_old_ledger(self):
        cfg, led = meta.config(), ledger()
        before = deepcopy(led)
        with mock.patch.object(SO, "next_trial", side_effect=RuntimeError), self.assertRaises(RuntimeError):
            SO.migrate(cfg, led)
        self.assertEqual(led, before)

    def test_exhausted_budget_cannot_start_pending_training(self):
        led = ledger()
        led["objective"] = SO.OBJECTIVE
        with mock.patch.object(meta.C, "folds"), mock.patch.object(meta, "calendar", return_value=([], {})), \
                mock.patch.object(meta, "plan", return_value=led), mock.patch.object(SO, "evaluate") as train, \
                mock.patch.object(SO, "publish") as publish:
            SO.run(meta.config())
        train.assert_not_called()
        publish.assert_called_once()
        self.assertEqual(led["trials"][-1]["state"], R.PENDING)

    def test_real_scalar_sampler_and_mirror(self):
        import optuna

        cfg, led = meta.config(), ledger()
        changed = deepcopy(led)
        for i, t in enumerate(changed["trials"]):
            t["X"] = -i
        with TemporaryDirectory() as tmp, mock.patch.object(SO.C, "run_dir", return_value=Path(tmp)):
            SO.C.jwrite({"trials": [dict(t, features=["kept"]) for t in led["trials"]]}, Path(tmp)/"configurations.json")
            SO.migrate(cfg, led)
            self.assertEqual(led["trials"][-1]["params"], S.record(SO.propose(cfg, SO.history(changed), 16)))
            SO.publish(cfg, led)
            SO.publish(cfg, led)
            storage = optuna.storages.RDBStorage(f"sqlite:///{(Path(tmp)/'student_objective.db').as_posix()}")
            try:
                study = optuna.load_study(study_name=SO.OBJECTIVE, storage=storage)
                self.assertEqual([d.name for d in study.directions], ["MAXIMIZE"])
                self.assertEqual([t.values for t in study.trials], [[r[-1]] for r in ROWS[:16]])
            finally:
                storage.remove_session()
                storage.engine.dispose()
            self.assertEqual(SO.C.jread(Path(tmp)/"student_selection.json")["selected"], "t05")
            reg = SO.C.jread(Path(tmp)/"configurations.json")["trials"]
            self.assertTrue(all(r["features"] == ["kept"] for r in reg[:16]))
            self.assertEqual(reg[-1]["teacher_id"], led["trials"][-1]["teacher_id"])


    def test_total_budget_and_interrupted_continuation_resume_same_trial(self):
        led = ledger()
        led["objective"] = SO.OBJECTIVE
        original = deepcopy(led["trials"][:16])
        pending = deepcopy(led["trials"][16])
        attempts = []

        def evaluate(cfg, grid, data, ledger, trial, inner, outer):
            attempts.append(trial["number"])
            trial["state"] = R.RUNNING
            if len(attempts) == 1:
                raise RuntimeError("interrupted t16")
            trial.update(state=R.COMPLETE, X=1.0, Y=-0.2)

        next_proposal = R.new_trial(17, dict(S.from_record(pending["params"]), W=34), "tpe")
        from trilevel_v1.extopt import features, market
        with mock.patch.object(meta.C, "folds"), mock.patch.object(meta, "calendar", return_value=([], {})), \
                mock.patch.object(meta, "plan", return_value=led), mock.patch.object(R, "save_ledger"), \
                mock.patch.object(SO, "evaluate", side_effect=evaluate), mock.patch.object(SO, "publish"), \
                mock.patch.object(features, "ExtDev"), mock.patch.object(market, "DevGrid"), \
                mock.patch.object(SO, "next_trial", return_value=next_proposal) as propose:
            SO.run(meta.config(), total_evaluations=16)
            SO.run(meta.config(), total_evaluations=16)
            self.assertEqual(attempts, [])
            with self.assertRaisesRegex(RuntimeError, "interrupted t16"):
                SO.run(meta.config(), additional=1)
            self.assertEqual(R.authorised(led), 17)
            self.assertEqual(led["trials"][16]["params"], pending["params"])
            SO.run(meta.config())
            SO.run(meta.config())
        self.assertEqual(attempts, [16, 16])
        self.assertEqual(propose.call_count, 1)
        self.assertEqual(led["trials"][:16], original)
        self.assertEqual(led["trials"][16]["proposed_at"], pending["proposed_at"])
        self.assertEqual(R.n_evaluated(led), 17)
        self.assertEqual(R.authorised(led), 17)
        self.assertEqual(led["trials"][17]["state"], R.PENDING)
