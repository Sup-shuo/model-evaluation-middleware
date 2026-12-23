"""MMStar preflight and transport evidence, without optional SDK dependencies."""

import asyncio
import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

from model_evaluation.adapters.evaluator.evalscope.request_audit import (
    RequestAudit,
    trace_requests,
)
from model_evaluation.sdk.openai_image import require_chat_image
from model_evaluation.sdk.runtime import AdapterError


def request(body):
    return SimpleNamespace(
        method="POST",
        url=SimpleNamespace(path="/v1/chat/completions"),
        content=body,
    )


class RequestAuditTests(unittest.TestCase):
    def test_reject_ignored_template_switch(self):
        reply = {
            "choices": [{"message": {"content": "red"}}],
            "usage": {"prompt_tokens": 43},
        }
        with (
            patch(
                "model_evaluation.sdk.openai_image.request_json",
                return_value=(200, reply),
            ),
            self.assertRaisesRegex(AdapterError, "enable_thinking"),
        ):
            require_chat_image("url", "model", enable_thinking=False)
        audit = RequestAudit(False)
        with audit.observe(
            request(b'{"chat_template_kwargs":{"enable_thinking":false}}')
        ):
            pass
        self.assertIs(
            audit.summary()["profiles"][0]["parameters"]["enable_thinking"], False
        )
        for body in (b"{}", b'{"chat_template_kwargs":{"enable_thinking":true}}'):
            with (
                self.assertRaisesRegex(RuntimeError, "thinking_mode"),
                audit.observe(request(body)),
            ):
                self.fail("request should not be sent")

    def test_only_numeric_profile_and_observed_overlap(self):
        audit = RequestAudit()
        req = request(
            b'{"messages":["private"], "seed":42, "top_k":1, "temperature":0,'
            b'"top_p":1, "max_tokens":32, "repetition_penalty":"private"}'
        )
        with audit.observe(req):
            with self.assertRaises(TimeoutError), audit.observe(req):
                raise TimeoutError
        with audit.observe(request(b"malformed")):
            pass
        summary = audit.summary()
        self.assertEqual(audit.active, 0)
        self.assertEqual(summary["peak_client_inflight"], 2)
        self.assertEqual(summary["http_attempts"], 3)
        self.assertEqual(summary["unreadable"], 1)
        self.assertEqual(summary["profiles"][0]["attempts"], 2)
        self.assertEqual(
            summary["profiles"][0]["parameters"],
            dict(seed=42, top_k=1, temperature=0, top_p=1, max_tokens=32),
        )
        self.assertNotIn("private", json.dumps(summary))

    def test_scoped_clients_and_failure_evidence(self):
        class Sync:
            def send(self, request, **kwargs):
                return kwargs

        class Async:
            async def send(self, request):
                return 42

        sdk = SimpleNamespace(DefaultHttpxClient=Sync, DefaultAsyncHttpxClient=Async)
        original = Sync.send, Async.send
        req = request(b'{"max_tokens":12}')
        output = io.StringIO()
        with (
            patch.dict(sys.modules, openai=sdk),
            redirect_stdout(output),
            self.assertRaises(RuntimeError),
            trace_requests(),
        ):
            self.assertEqual(Sync().send(req, stream=False), {"stream": False})
            self.assertEqual(asyncio.run(Async().send(req)), 42)
            req.method = "GET"
            Sync().send(req)
            raise RuntimeError
        self.assertEqual(original, (Sync.send, Async.send))
        tag, data = output.getvalue().split(" ", 1)
        self.assertEqual(tag, "MMSTAR_REQUEST_AUDIT")
        self.assertEqual(json.loads(data)["http_attempts"], 2)

    def test_image_preflight_detects_dropped_question(self):
        def response(n):
            return 200, {
                "choices": [{"message": {"content": "red"}}],
                "usage": {"prompt_tokens": n},
            }

        for n in (None, 0, True, 129, 130):
            with (
                self.subTest(second=n),
                patch(
                    "model_evaluation.sdk.openai_image.request_json",
                    side_effect=[response(130), response(n)],
                ),
                self.assertRaisesRegex(AdapterError, "question text"),
            ):
                require_chat_image("chat", "fixture", verify_text=True)

        with patch(
            "model_evaluation.sdk.openai_image.request_json",
            side_effect=[response(130), response(149)],
        ) as post:
            require_chat_image("chat", "fixture", verify_text=True)
        first, second = [
            call.kwargs["payload"]["messages"][0]["content"]
            for call in post.call_args_list
        ]
        self.assertEqual(first[1], second[1])
        self.assertNotEqual(first[0], second[0])

    def test_worker_overflow_blocked_before_send_and_recorded(self):
        audit = RequestAudit(max_inflight=2)
        req = request(b'{"seed":42}')
        with audit.observe(req), audit.observe(req):
            with (
                self.assertRaisesRegex(RuntimeError, "eval_batch_size"),
                audit.observe(req),
            ):
                self.fail("third request escaped")
        self.assertEqual(audit.active, 0)
        self.assertEqual(audit.summary()["peak_client_inflight"], 3)


class ConcurrencyWindowTests(unittest.TestCase):
    def test_ramp_and_backoff_ignore_stale_completions(self):
        from model_evaluation.adapters.evaluator.evalscope.request_audit import (
            ConcurrencyWindow,
        )

        window = ConcurrencyWindow(13)
        with redirect_stdout(io.StringIO()):
            for n in (1, 4, 8, 13):
                slots = [window.enter(wait=False) for _ in range(n)]
                self.assertNotIn(None, slots)
                self.assertIsNone(window.enter(wait=False))
                if n == 13:
                    window.finish(slots.pop(), SimpleNamespace(status_code=429))
                for slot in slots:
                    window.finish(slot, SimpleNamespace(status_code=200))
        self.assertEqual(window.steps[window.level], 8)
        self.assertEqual(window.active, 0)
        self.assertEqual(window.successes, 0)

    def test_cancel_waiter_and_recover(self):
        class Sync:
            def send(self, req):
                return SimpleNamespace(status_code=200)

        class Async:
            async def send(self, req):
                await asyncio.sleep(0.03)
                return SimpleNamespace(status_code=200)

        async def run():
            req = request(b'{"max_tokens":12}')
            client = Async()
            first = asyncio.create_task(client.send(req))
            waiter = asyncio.create_task(client.send(req))
            await asyncio.sleep(0)
            waiter.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await waiter
            await first
            results = await asyncio.gather(*(client.send(req) for _ in range(6)))
            self.assertEqual(len(results), 6)
            Sync().send(req)

        output = io.StringIO()
        sdk = SimpleNamespace(DefaultHttpxClient=Sync, DefaultAsyncHttpxClient=Async)
        with (
            patch.dict(sys.modules, openai=sdk),
            redirect_stdout(output),
            trace_requests(max_inflight=3, ramp=True),
        ):
            asyncio.run(asyncio.wait_for(run(), timeout=3))
        report = json.loads(output.getvalue().split("MMSTAR_REQUEST_AUDIT ")[1])
        self.assertEqual(report["http_attempts"], 8)
        self.assertEqual(report["peak_client_inflight"], 3)
