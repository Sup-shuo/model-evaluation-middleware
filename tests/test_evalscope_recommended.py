"""MMStar recommended sampling from bound task to serialized request."""

import io
import json
import runpy
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from jsonschema import Draft202012Validator

from model_evaluation.adapters.binding.evalscope.impl import build_task
from model_evaluation.adapters.evaluator.evalscope import (
    impl,
    mmstar_cli,
    request_audit,
)
from model_evaluation.adapters.evaluator.evalscope.mmstar_scores import projection
from model_evaluation.sdk.runtime import AdapterError

GENERATION = {
    "temperature": 1.0,
    "top_k": 20,
    "top_p": 0.95,
    "min_p": 0.0,
    "presence_penalty": 1.5,
    "repetition_penalty": 1.0,
    "seed": 42,
}
BENCHMARK = {
    "id": "mmstar",
    "metrics": ["accuracy"],
    "protocol": {
        "task": "mm_star",
        "evalscope_result_validation": {"require_images": True},
    },
}


def make_inputs(thinking=True):
    parameters = {
        "mmstar_standard": "recommended",
        "mmstar_answer_protocol": "thinking" if thinking else "direct",
        "thinking_mode": "enabled" if thinking else "disabled",
        "max_tokens": 32768 if thinking else 16384,
        "metric_maps": {"mmstar": {"mean_acc": "accuracy"}},
        "sampling_source": "example/model-card",
        **GENERATION,
    }
    evaluation = {"parameters": parameters}
    task = build_task(
        {
            "evaluation": evaluation,
            "benchmark": BENCHMARK,
            "dataset_artifact": {"materialization": {"kind": "virtual"}},
        },
        {},
    )
    return {
        "evaluation": evaluation,
        "task": task,
        "output_root": ".",
        "service": {
            "ownership": "managed",
            "context_length": parameters["max_tokens"] + 8192,
            "model": {"id": "example"},
            "protocols": {
                "openai_chat": {"url": "http://localhost/v1/chat/completions"}
            },
        },
    }


def chat_request(body):
    return SimpleNamespace(
        method="POST",
        url=SimpleNamespace(path="/v1/chat/completions"),
        content=json.dumps(body).encode(),
    )


class RecommendedSamplingTests(unittest.TestCase):
    def test_partial_user_and_bound_schema(self):
        schema = Path(impl.__file__).with_name("user_parameters.schema.json")
        validator = Draft202012Validator(json.loads(schema.read_text()))
        params = make_inputs()["evaluation"]["parameters"]
        validator.validate(params)
        partial = {
            k: v
            for k, v in params.items()
            if k not in GENERATION and k != "sampling_source"
        }
        validator.validate(partial)
        for name, bad in (
            ("max_retries", 0),
            ("min_p", -1),
            ("presence_penalty", 3),
            ("repetition_penalty", 0),
            ("sampling_source", " "),
        ):
            with self.subTest(name=name):
                self.assertFalse(validator.is_valid({**params, name: bad}))

    def test_zero_attempts_rejected_before_service_probe(self):
        inputs = make_inputs()
        inputs["evaluation"]["parameters"]["max_retries"] = 0
        with patch.object(impl, "require_chat_image") as probe:
            with self.assertRaisesRegex(AdapterError, "initial attempt"):
                impl.plan_evaluate(inputs, {})
            probe.assert_not_called()

    def test_bound_settings_reach_cli_and_audit_in_both_modes(self):
        for thinking in (False, True):
            with (
                self.subTest(thinking=thinking),
                patch.object(impl, "require_chat_image") as probe,
            ):
                inputs = make_inputs(thinking)
                task = inputs["task"]
                process = impl.plan_evaluate(inputs, {})["process"]
                self.assertIs(probe.call_args.kwargs["enable_thinking"], thinking)
                protocol, _ = projection(task, inputs["service"]["context_length"])
                self.assertEqual(protocol["version"], 3)
                self.assertEqual(protocol["generation"], GENERATION)
                argv = process["argv"]
                self.assertEqual("--native-prompt" in argv, thinking)
                self.assertEqual(argv[argv.index("--eval-batch-size") + 1], "1")
                expected = {**GENERATION, "max_tokens": 32768 if thinking else 16384}
                self.assertEqual(process["metadata"]["comparison_generation"], expected)
                generation = json.loads(argv[argv.index("--generation-config") + 1])
                self.assertEqual(generation["retries"], 1)
                self.assertEqual(
                    generation["extra_body"],
                    {
                        "min_p": 0.0,
                        "chat_template_kwargs": {"enable_thinking": thinking},
                    },
                )
                self.assertNotIn("sampling_source", generation)
                self.assertNotIn("min_p", generation)
                self.run_wrapper(argv, {**expected, "enable_thinking": thinking})

    def run_wrapper(self, argv, expected):
        class Client:
            def send(self, request):
                return 200

        def fake_evalscope():
            self.assertEqual(sys.argv[1], "eval")
            self.assertNotIn("--expected-generation", sys.argv)
            generation = json.loads(sys.argv[sys.argv.index("--generation-config") + 1])
            extra = generation.pop("extra_body")
            generation.pop("retries")
            generation.pop("timeout")
            self.assertEqual(Client().send(chat_request({**generation, **extra})), 200)
            return 0

        modules = {
            "request_audit": request_audit,
            "openai": SimpleNamespace(
                DefaultAsyncHttpxClient=type("Async", (Client,), {}),
                DefaultHttpxClient=Client,
            ),
            "evalscope.cli.cli": SimpleNamespace(run_cmd=fake_evalscope),
            "evalscope.benchmarks.mm_star.mm_star_adapter": SimpleNamespace(
                MULT_CHOICE_PROMPT=mmstar_cli.NATIVE_PROMPT
            ),
        }
        output = io.StringIO()
        with (
            patch.dict(sys.modules, modules),
            patch.object(sys, "argv", argv[1:]),
            patch("importlib.metadata.version", return_value=mmstar_cli.VERSION),
            redirect_stdout(output),
            self.assertRaises(SystemExit) as exit_call,
        ):
            runpy.run_path(argv[1], run_name="__main__")
        self.assertEqual(exit_call.exception.code, 0)
        report = json.loads(output.getvalue().split("MMSTAR_REQUEST_AUDIT ", 1)[1])
        self.assertEqual(report["profiles"], [{"parameters": expected, "attempts": 1}])

    def test_missing_or_changed_wire_parameters_fail_before_dispatch(self):
        expected = {**GENERATION, "max_tokens": 32768, "enable_thinking": True}
        body = {
            **GENERATION,
            "max_tokens": 32768,
            "chat_template_kwargs": {"enable_thinking": True},
        }
        audit = request_audit.RequestAudit(True, expected)
        for key in body:
            with self.subTest(key=key):
                incomplete = body.copy()
                del incomplete[key]
                with (
                    self.assertRaisesRegex(RuntimeError, "recommended"),
                    audit.observe(chat_request(incomplete)),
                ):
                    self.fail("unverified request escaped")
        for change in (
            {"temperature": 0.6},
            {"presence_penalty": 0},
            {"frequency_penalty": 0.5},
            {"min_p": False},
        ):
            with (
                self.subTest(change=change),
                self.assertRaisesRegex(RuntimeError, "recommended"),
                audit.observe(chat_request({**body, **change})),
            ):
                self.fail("changed request escaped")
        self.assertEqual(audit.active, 0)

    def test_reject_stale_binding_short_context_and_non_recommended_parameters(self):
        inputs = make_inputs()
        inputs["evaluation"]["parameters"]["presence_penalty"] = 0
        with self.assertRaisesRegex(AdapterError, "disagrees"):
            impl.plan_evaluate(inputs, {})
        inputs = make_inputs()
        inputs["service"]["context_length"] -= 1
        with self.assertRaisesRegex(AdapterError, "8192"):
            impl.plan_evaluate(inputs, {})
        with self.assertRaisesRegex(AdapterError, "context length"):
            projection(inputs["task"], inputs["service"]["context_length"])
        for standard in ("unified", "native"):
            inputs["evaluation"]["parameters"]["mmstar_standard"] = standard
            with self.assertRaisesRegex(AdapterError, "recommended"):
                impl.plan_preflight(inputs, {})
