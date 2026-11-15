from contextlib import ExitStack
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
        led = {"trials": trials}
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
            patch(meta.R, "propose_next", side_effect=lambda c, l: l["trials"].append({"state": "PENDING"}))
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
