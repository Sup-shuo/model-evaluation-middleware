from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model_evaluation.adapters.evaluator.evalscope import impl as evalscope
from model_evaluation.adapters.evaluator.lm_eval.impl import (
    requirements as lm_eval_requirements,
)
from model_evaluation.core.app import Application
from model_evaluation.core.compatibility import evaluate, facts_from_service
from model_evaluation.core.errors import AdapterExecutionError, ProcessError
from model_evaluation.core.files import atomic_json
from model_evaluation.core.orchestration_pipeline import start_service
from model_evaluation.core.run_diagnostics import current_state
from model_evaluation.core.run_lifecycle import RunContext
from model_evaluation.sdk.runtime import AdapterError


class VllmChatReadinessTests(unittest.TestCase):
    def _setup_service(self, chat_responses, requirements, *, ready_timeout=4.0):
        requests = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def send_json(self, status, obj):
                body = json.dumps(obj).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path == "/v1/models":
                    self.send_json(200, {"data": [{"id": "test-model"}]})
                else:
                    self.send_json(404, {"error": "unsupported route"})

            def do_POST(self):
                payload = json.loads(
                    self.rfile.read(int(self.headers["Content-Length"]))
                )
                if self.path == "/v1/completions":
                    choice = {"text": "Hello!"}
                    if payload.get("logprobs"):
                        choice["logprobs"] = {"token_logprobs": [None, -0.1]}
                    self.send_json(200, {"choices": [choice]})
                elif self.path == "/v1/chat/completions":
                    index = min(len(requests), len(chat_responses) - 1)
                    requests.append(payload)
                    status, obj, delay = chat_responses[index]
                    time.sleep(delay)
                    try:
                        self.send_json(status, obj)
                    except (BrokenPipeError, ConnectionResetError):
                        pass  # The real HTTP client timed out and closed its connection.
                else:
                    self.send_json(404, {"error": "unsupported route"})

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        )
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)

        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        app = Application(ROOT / "model_evaluation", root)
        orchestrator = app.orchestrator()
        base = f"http://127.0.0.1:{server.server_port}/v1"
        context = RunContext(
            plan={
                "resolved": {
                    "specs": {
                        "deployment": {
                            "schema_version": "1.1",
                            "id": "test-vllm",
                            "backend": {"adapter": "vllm"},
                            "management": {"mode": "attached"},
                            "endpoint": {"base_url": base, "tokenizer_path": str(root)},
                            "parameters": {"ready_timeout_seconds": ready_timeout},
                        },
                        "model": {
                            "schema_version": "1.0",
                            "id": "test-model",
                            "source": {"type": "other", "ref": "test-model"},
                        },
                    }
                },
                "run_spec": {},
            },
            run_dir=root / "run",
            started_at="",
            resolved_platform={},
            evaluator_requirements=requirements,
        )
        atomic_json(
            context.run_dir / ".run" / "status.json", {"state": "EVALUATOR_PREFLIGHT"}
        )
        return orchestrator, context, requests

    def test_probe_subprocess_timeout_can_recover_during_readiness(self):
        orchestrator, context, requests = self._setup_service(
            [
                (
                    200,
                    {"choices": [{"message": {"role": "assistant", "content": "ok"}}]},
                    0,
                )
            ],
            evalscope.requirements({}, {}),
        )
        run = subprocess.run
        attempts = []

        def invoke(cmd, **kwargs):
            body = kwargs.get("input")
            if body and json.loads(body)["operation"] == "probe_service":
                attempts.append(kwargs["timeout"])
                if len(attempts) == 1:
                    raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])
            return run(cmd, **kwargs)

        with patch(
            "model_evaluation.core.registry.adapter_registry.subprocess.run", invoke
        ):
            start_service(orchestrator, context)
        self.assertEqual(len(attempts), 2)
        self.assertLess(attempts[1], attempts[0])
        self.assertEqual(len(requests), 1)
        self.assertEqual(current_state(context.run_dir), "SERVICE_READY")

    def test_progress_uses_successful_writes_even_if_storage_shows_previous_state(self):
        orchestrator, context, _ = self._setup_service([], {})
        run_dir = context.run_dir
        atomic_json(run_dir / ".run/status.json", {"state": "TASK_READY"})
        orchestrator._status(run_dir, "EVALUATOR_PREFLIGHT")
        with patch(
            "model_evaluation.core.orchestrator.current_state",
            return_value="TASK_READY",
        ):
            orchestrator._status(run_dir, "SERVICE_STARTING")
            self.assertEqual(orchestrator._current_state(run_dir), "SERVICE_STARTING")
        self.assertEqual(current_state(run_dir), "SERVICE_STARTING")
        with self.assertRaisesRegex(ProcessError, "invalid run lifecycle transition"):
            orchestrator._status(run_dir, "EVALUATING")
        with patch(
            "model_evaluation.core.orchestrator.atomic_json",
            side_effect=OSError("full"),
        ):
            with self.assertRaises(OSError):
                orchestrator._status(run_dir, "SERVICE_READY")
        self.assertEqual(orchestrator._current_state(run_dir), "SERVICE_STARTING")
        other = run_dir.with_name("other")
        orchestrator._status(other, "CREATED")
        self.assertEqual(orchestrator._current_state(run_dir), "SERVICE_STARTING")

    def test_required_chat_waits_for_real_response_after_transient_failure(self):
        orchestrator, context, requests = self._setup_service(
            [
                (503, {"error": "initial warmup"}, 0),
                (
                    200,
                    {"choices": [{"message": {"role": "assistant", "content": "Hi"}}]},
                    0.65,
                ),
            ],
            evalscope.requirements({}, {}),
        )

        start_service(orchestrator, context)

        self.assertEqual(len(requests), 2)
        self.assertEqual(requests[0]["messages"], [{"role": "user", "content": "Hi"}])
        self.assertEqual(current_state(context.run_dir), "SERVICE_READY")
        self.assertIn("openai_chat", context.service["protocols"])
        self.assertEqual(
            context.service["metadata"]["capability_evidence"]["chat"], "observed"
        )

    def test_required_chat_permanent_failure_preserves_http_or_shape_error(self):
        for status, obj, expected in (
            (
                400,
                {"error": "chat template rejected"},
                "HTTP 400.*chat template rejected",
            ),
            (200, {"choices": {"message": {}}}, "response_shape"),
        ):
            with self.subTest(status=status):
                orchestrator, context, requests = self._setup_service(
                    [(status, obj, 0)],
                    evalscope.requirements({}, {}),
                )
                with self.assertRaisesRegex(AdapterExecutionError, expected) as error:
                    start_service(orchestrator, context)
                self.assertEqual(error.exception.code, "COMPATIBILITY_ERROR")
                self.assertFalse(error.exception.retryable)
                self.assertEqual(len(requests), 1)
                self.assertNotEqual(current_state(context.run_dir), "SERVICE_READY")

    def test_required_chat_cannot_outlive_readiness_budget(self):
        orchestrator, context, requests = self._setup_service(
            [(200, {"choices": [{"message": {"content": "Hi"}}]}, 5)],
            evalscope.requirements({}, {}),
            ready_timeout=1.5,
        )
        started = time.monotonic()

        with self.assertRaisesRegex(
            ProcessError, "readiness timeout.*Chat Completions.*timed out"
        ):
            start_service(orchestrator, context)

        self.assertLess(time.monotonic() - started, 3.5)
        self.assertTrue(requests)
        self.assertNotEqual(current_state(context.run_dir), "SERVICE_READY")

    def test_bbh_text_completions_does_not_require_chat(self):
        requirements = lm_eval_requirements(
            {"task": {"execution": {"inference": ["multiple_choice"]}}}, {}
        )
        requirements["requirements"].append(
            {
                "path": "service.protocol.openai_chat",
                "op": "equals",
                "value": True,
                "optional": True,
            }
        )
        orchestrator, context, requests = self._setup_service(
            [(503, {"error": "chat unavailable"}, 0)],
            requirements,
        )

        start_service(orchestrator, context)

        self.assertEqual(len(requests), 1)
        self.assertNotIn("openai_chat", context.service["protocols"])
        self.assertIn(
            "HTTP 503", context.service["metadata"]["capability_evidence"]["chat"]
        )
        self.assertTrue(
            evaluate(
                requirements,
                {
                    **facts_from_service(context.service),
                    "evaluation_environment.python": True,
                },
            ).compatible
        )

    def test_text_chat_readiness_does_not_skip_evalscope_image_preflight(self):
        orchestrator, context, requests = self._setup_service(
            [
                (200, {"choices": [{"message": {"content": "Hi"}}]}, 0),
                (400, {"error": "image input unsupported"}, 0),
            ],
            evalscope.requirements({}, {}),
        )
        start_service(orchestrator, context)

        with self.assertRaisesRegex(
            AdapterError,
            "Image input preflight failed: HTTP 400.*image input unsupported",
        ):
            evalscope.plan_evaluate(
                {
                    "service": context.service,
                    "task": {
                        "task_id": "vision-fixture",
                        "metadata": {"input_modality": "image_text"},
                    },
                    "evaluation": {},
                },
                {},
            )

        content = requests[1]["messages"][0]["content"]
        self.assertTrue(
            content[1]["image_url"]["url"].startswith("data:image/png;base64,")
        )
