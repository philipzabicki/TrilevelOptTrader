from contextlib import ExitStack
from copy import deepcopy
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest import TestCase, mock

from trilevel_v1 import extopt
from trilevel_v1.extopt import features, meta, student
from trilevel_v1.students.market_only.folds import NS_MIN, expanding_folds


class MetaStudyTest(TestCase):
    def test_reserved_replay(self):
        old = expanding_folds(0, 450 * 1440 * NS_MIN, "180d", "30d", "30d")
        folds, refit = meta.calendar(old)
        self.assertEqual(len(folds), 9)
        self.assertEqual(refit["valid"], old[-1]["valid"])
        self.assertEqual(folds[-1]["valid"][1], refit["train"][1])
        self.assertEqual(len({f["train"][0] for f in folds}), 1)
        self.assertTrue(all(f["train"][1] == f["valid"][0] for f in folds))
        self.assertTrue(all(a["valid"][1] == b["valid"][0] for a, b in zip(folds, folds[1:])))
        self.assertNotIn(refit["fold"], [f["fold"] for f in folds])

    def test_single_selection_student_and_resume(self):
        cfg = meta.config()
        trials = [meta.R.new_trial(i, p, "lhs") for i, p in enumerate(meta.S.lhs_plan(cfg))]
        led = {"trials": trials, "budget": {"grants": [{"n": 8}]}}
        cv = list(range(9))
        outer = {"fold": 9}
        result = {"student": {"log_equity_ratio": -0.1}, "oracle": {"log_equity_ratio": 0.3}}
        with ExitStack() as stack:
            def patch(obj, key, **kw):
                return stack.enter_context(mock.patch.object(obj, key, **kw))
            patch(meta, "plan", return_value=led)
            patch(meta, "write_registry")
            patch(extopt, "market", create=True)
            patch(features, "ExtDev")
            select = patch(meta, "prepare")
            calibration = patch(meta, "prepare_calibration")
            worker = patch(meta.subprocess, "run")
            patch(meta.R, "worker_env", return_value={})
            patch(meta.R, "save_ledger")
            patch(meta.R, "mirror_optuna")
            patch(meta.R, "selection")
            patch(meta.C, "jwrite")
            patch(meta.C, "run_dir", return_value=meta.C.ROOT)
            patch(meta.R, "propose_next", side_effect=lambda c, l: l["trials"].append(
                {"state": "PENDING", "name": "t08"}))
            patch(student, "load_result", return_value=result)
            patch(student, "recompute_accounts", return_value={"oracle_equal": True, "student_equal": True})
            meta.run_study(cfg, cv, outer)
            meta.run_study(cfg, cv, outer)
            self.assertEqual(select.call_count, 8)
            self.assertEqual(calibration.call_count, 8)
            self.assertEqual(worker.call_count, 8)
            self.assertTrue(all(c.args[-1] == outer for c in select.call_args_list))
            self.assertTrue(all(c.args[-1] == cv for c in calibration.call_args_list))
            self.assertTrue(all(t["state"] == meta.R.COMPLETE for t in trials[:8]))

    def test_extended_budget_resumes_and_samples_from_completed_results(self):
        cfg = meta.config()
        trials = [meta.R.new_trial(i, p, "lhs") for i, p in enumerate(meta.S.lhs_plan(cfg))]
        for t in trials[:5]:
            t.update(state=meta.R.COMPLETE, X=0.3, Y=-0.1)
        trials[5]["state"] = meta.R.RUNNING
        led = {"trials": trials, "budget": {"grants": [{"n": 8}]}}
        original = deepcopy(trials[:5])
        asked, evaluated, failed = [], [], False

        def sample(c, told, number, spy):
            asked.append((number, len(told)))
            spy.update(model_based=True, n_told=len(told))
            p = meta.S.lhs_plan(c)[0]
            return dict(p, W=number + 1)

        def worker(cmd, **kw):
            nonlocal failed
            n = int(cmd[-1])
            if n == 9 and not failed:
                failed = True
                raise RuntimeError("interrupted worker")
            evaluated.append(n)

        with ExitStack() as stack:
            def patch(obj, key, **kw):
                return stack.enter_context(mock.patch.object(obj, key, **kw))
            patch(meta, "plan", return_value=led)
            patch(meta, "write_registry")
            patch(extopt, "market", create=True)
            patch(features, "ExtDev")
            patch(meta, "prepare")
            patch(meta, "prepare_calibration")
            patch(meta.subprocess, "run", side_effect=worker)
            patch(meta.S, "propose", side_effect=sample)
            patch(meta.R, "worker_env", return_value={})
            patch(meta.R, "save_ledger")
            patch(meta.R, "mirror_optuna")
            patch(meta.R, "selection")
            patch(meta.C, "jwrite")
            patch(meta.C, "run_dir", return_value=meta.C.ROOT)
            patch(student, "load_result", return_value={
                "student": {"log_equity_ratio": -0.1}, "oracle": {"log_equity_ratio": 0.3}})
            patch(student, "recompute_accounts", return_value={"oracle_equal": True, "student_equal": True})
            with self.assertRaisesRegex(RuntimeError, "interrupted worker"):
                meta.run_study(cfg, [], {"fold": 9}, total_evaluations=16)
            pending = deepcopy(trials[9])
            meta.run_study(cfg, [], {"fold": 9}, total_evaluations=16)
            meta.run_study(cfg, [], {"fold": 9})
        self.assertEqual(trials[:5], original)
        self.assertEqual(evaluated, list(range(5, 16)))
        self.assertEqual(asked, [(i, i) for i in range(8, 17)])
        self.assertEqual(trials[9]["params"], pending["params"])
        self.assertEqual(trials[9]["proposed_at"], pending["proposed_at"])
        self.assertEqual(meta.R.authorised(led), 16)
        self.assertEqual([g["n"] for g in led["budget"]["grants"]], [8, 8])
        self.assertEqual(meta.R.n_evaluated(led), 16)
        self.assertEqual(trials[16]["state"], meta.R.PENDING)
        self.assertTrue(all(t["origin"] == "tpe" for t in trials[8:]))

    def test_budget_is_durable_idempotent_and_cannot_shrink(self):
        with TemporaryDirectory() as td, mock.patch.object(meta.C, "run_dir", return_value=Path(td)):
            cfg = meta.config()
            led = {"trials": [], "budget": {"grants": [{"n": 8}]}}
            meta.authorise_total(cfg, led, 16)
            saved = meta.R.load_ledger(cfg)
            meta.authorise_total(cfg, saved, 16)
            self.assertEqual(meta.R.authorised(meta.R.load_ledger(cfg)), 16)
            self.assertEqual(len(saved["budget"]["grants"]), 2)
            with self.assertRaises(ValueError):
                meta.authorise_total(cfg, saved, 8)

    def test_driver_amendment_preserves_all_other_plan_fields(self):
        with TemporaryDirectory() as td, mock.patch.object(meta.C, "run_dir", return_value=Path(td)):
            cfg = meta.config()
            meta.plan(cfg, [], {"fold": 9})
            path = Path(td) / "plan.json"
            spec = meta.C.jread(path)
            old = dict(spec, driver="previous driver")
            meta.C.jwrite(old, path)
            with self.assertRaisesRegex(RuntimeError, "study plan differs"):
                meta.plan(cfg, [], {"fold": 9})
            meta.C.jwrite({"original_driver_sha256": old["driver"],
                          "current_driver_sha256": spec["driver"]}, Path(td) / "driver_amendment.json")
            meta.plan(cfg, [], {"fold": 9})
            self.assertEqual(meta.C.jread(path), old)
            meta.C.jwrite(dict(old, equity0=9999), path)
            with self.assertRaisesRegex(RuntimeError, "study plan differs"):
                meta.plan(cfg, [], {"fold": 9})

    def test_registry_keeps_parameters_columns_and_pending_trials(self):
        cfg = meta.config()
        trials = [meta.R.new_trial(i, p, "lhs") for i, p in enumerate(meta.S.lhs_plan(cfg))]
        params = {"adx_period": 20, "atr_period": 5}
        block = {"generator": "ADX", "generation": 1, "key": "example", "params": params,
                 "columns": ["adx"], "score": 0.015}
        sel = {"unit_key": "frozen", "final_columns": ["return", "adx"], "accepted": [block],
               "steps": [{"decision": "CONFIG"}, {"decision": "EMPTY_ADD"}]}
        with mock.patch.object(features, "load_selected", side_effect=[sel] + [None] * 7), \
                mock.patch.object(student, "load_result", return_value=None), \
                mock.patch.object(meta.C, "jwrite") as write, \
                mock.patch.object(meta.C, "run_dir", return_value=meta.C.ROOT):
            meta.write_registry(cfg, {"trials": trials}, 9)
        entries = write.call_args.args[0]["trials"]
        self.assertEqual([r["params"] for r in entries], [t["params"] for t in trials])
        self.assertEqual(entries[0]["generators"][0]["params"], params)
        self.assertEqual(entries[0]["columns"], sel["final_columns"])
        self.assertEqual(entries[0]["steps"][-1]["decision"], "EMPTY_ADD")
        self.assertNotIn("feature_set", entries[-1])
