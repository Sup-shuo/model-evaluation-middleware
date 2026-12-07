import unittest

from model_evaluation.core.results import run_id_base
from model_evaluation.core.run_mode import execution_scope, plan_scope
from model_evaluation.summary_schema import formal_reason


class RunModeTests(unittest.TestCase):
    def test_modes(self):
        self.assertEqual(
            execution_scope({}), {"run_mode": "full", "sample_limit": None}
        )
        self.assertEqual(
            execution_scope({"evaluator": {"parameters": {"limit": 1}}})["run_mode"],
            "limited",
        )
        self.assertEqual(
            execution_scope(
                {"evaluator": {"execution": {"mode": "smoke", "sample_limit": 1}}}
            )["run_mode"],
            "smoke",
        )
        self.assertEqual(
            formal_reason({"run_mode": "limited"}, "ordinary"), "limited run"
        )

    def test_name_and_plan_scope(self):
        evaluation = {"execution": {"mode": "smoke", "sample_limit": 1}}
        plan = {"resolved": {"specs": {"evaluation": evaluation}}}
        self.assertEqual(plan_scope(plan)["sample_limit"], 1)
        self.assertIn("_smoke_", run_id_base(plan))
        plan["resolved"]["specs"]["evaluation"] = {"parameters": {"limit": 5}}
        self.assertIn("_limited_", run_id_base(plan))
        plan["resolved"]["specs"]["evaluation"] = {}
        self.assertNotIn("_limited_", run_id_base(plan))
        self.assertNotIn("_smoke_", run_id_base(plan))
