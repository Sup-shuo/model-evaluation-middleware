"""Observe serialized MMStar chat requests inside one evaluator process."""

import asyncio
import json
import math
from collections import Counter
from contextlib import contextmanager
from threading import Condition, Lock
from unittest.mock import patch

# Only numeric settings and the boolean template switch. Never serialize messages, URLs or headers.
_FIELDS = (
    "seed",
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "max_tokens",
    "max_completion_tokens",
    "frequency_penalty",
    "presence_penalty",
    "repetition_penalty",
)


class RequestAudit:
    def __init__(
        self, expected_thinking=None, expected_generation=None, *, max_inflight=None
    ):
        self.max_inflight = max_inflight
        self.expected_generation = expected_generation
        self.mismatches = 0
        self.expected_thinking = expected_thinking
        self.lock = Lock()
        self.active = self.peak = self.unreadable = 0
        self.profiles = Counter()

    @contextmanager
    def observe(self, request):
        if not is_chat(request):
            yield
            return
        try:
            body = json.loads(request.content)
            profile = tuple(
                (name, body[name])
                for name in _FIELDS
                if type(body.get(name)) in (int, float) and math.isfinite(body[name])
            )
            kwargs = body.get("chat_template_kwargs")
            thinking = (
                kwargs.get("enable_thinking") if isinstance(kwargs, dict) else None
            )
            if type(thinking) is bool:
                profile += (("enable_thinking", thinking),)
            del body
        except (ValueError, AttributeError, TypeError, RuntimeError, OverflowError):
            # Observation must not consume a streaming body or break the request.
            profile = None
        mismatch = self.expected_generation is not None and (
            profile is None or dict(profile) != self.expected_generation
        )
        with self.lock:
            if mismatch:
                self.mismatches += 1
            if profile is None:
                self.unreadable += 1
            else:
                self.profiles[profile] += 1
            self.active += 1
            self.peak = max(self.peak, self.active)
            exceeded = self.max_inflight is not None and self.peak > self.max_inflight
        try:
            if exceeded:
                raise RuntimeError("MMStar request concurrency exceeds eval_batch_size")
            if mismatch:
                raise RuntimeError(
                    "MMStar serialized request disagrees with bound generation settings"
                )
            if self.expected_thinking is not None and (
                profile is None
                or dict(profile).get("enable_thinking") is not self.expected_thinking
            ):
                raise RuntimeError(
                    "MMStar serialized request disagrees with thinking_mode"
                )
            yield
        finally:
            with self.lock:
                self.active -= 1

    def summary(self):
        with self.lock:
            return {
                "http_attempts": sum(self.profiles.values()) + self.unreadable,
                "unreadable": self.unreadable,
                "peak_client_inflight": self.peak,
                "profiles": [
                    {"parameters": dict(profile), "attempts": count}
                    for profile, count in self.profiles.items()
                ],
            }


class ConcurrencyWindow:
    """Share a throughput budget across sync and async OpenAI clients."""

    def __init__(self, ceiling):
        if type(ceiling) is not int or ceiling < 1:
            raise ValueError("a positive concurrency ceiling is required")
        self.steps = sorted({n for n in (1, 4, 8, 16) if n < ceiling} | {ceiling})
        self.condition = Condition()
        self.level = self.active = self.successes = self.epoch = 0

    def enter(self, *, wait):
        with self.condition:
            while self.active >= self.steps[self.level]:
                if not wait:
                    return None
                self.condition.wait()
            self.active += 1
            return self.epoch

    def finish(self, epoch, response):
        with self.condition:
            self.active -= 1
            # Old in-flight completions cannot promote a new window after backoff.
            if epoch == self.epoch:
                ok = response is not None and 200 <= response.status_code < 300
                self.successes += int(ok)
                if not ok or (
                    self.successes >= self.steps[self.level]
                    and self.level + 1 < len(self.steps)
                ):
                    self.level = self.level + 1 if ok else max(0, self.level - 1)
                    self.successes = 0
                    self.epoch += 1
                    print(
                        "MMSTAR_CONCURRENCY "
                        + json.dumps(
                            {"limit": self.steps[self.level], "backoff": not ok}
                        ),
                        flush=True,
                    )
            self.condition.notify_all()


def is_chat(request):
    return request.method == "POST" and request.url.path.endswith("/chat/completions")


@contextmanager
def trace_requests(
    expected_thinking=None, expected_generation=None, *, max_inflight=None, ramp=False
):
    # EvalScope 1.10 uses the OpenAI SDK's sync and async default HTTP clients.
    # Intercept after extra_body merging, with the SDK's own retries and timeouts.
    from openai import DefaultAsyncHttpxClient, DefaultHttpxClient

    audit = RequestAudit(
        expected_thinking, expected_generation, max_inflight=max_inflight
    )
    send = DefaultHttpxClient.send
    async_send = DefaultAsyncHttpxClient.send

    window = ConcurrencyWindow(max_inflight) if ramp else None

    def traced(client, request, *args, **kwargs):
        epoch = window.enter(wait=True) if window and is_chat(request) else None
        response = None
        try:
            with audit.observe(request):
                response = send(client, request, *args, **kwargs)
                return response
        finally:
            if epoch is not None:
                window.finish(epoch, response)

    async def traced_async(client, request, *args, **kwargs):
        epoch = response = None
        if window and is_chat(request):
            # A cancelled waiter must never acquire a slot on a background thread.
            while (epoch := window.enter(wait=False)) is None:
                await asyncio.sleep(0.01)
        try:
            with audit.observe(request):
                response = await async_send(client, request, *args, **kwargs)
                return response
        finally:
            if epoch is not None:
                window.finish(epoch, response)

    try:
        with (
            patch.object(DefaultHttpxClient, "send", traced),
            patch.object(DefaultAsyncHttpxClient, "send", traced_async),
        ):
            yield
            if max_inflight is not None and audit.peak > max_inflight:
                raise RuntimeError("MMStar request concurrency exceeds eval_batch_size")
            if expected_generation is not None and (
                not audit.profiles or audit.mismatches
            ):
                raise RuntimeError(
                    "Expected matching MMStar requests for bound generation settings"
                )
            if expected_thinking is not None and not audit.profiles:
                raise RuntimeError(
                    "No MMStar requests observed for explicit thinking_mode"
                )
    finally:
        print("MMSTAR_REQUEST_AUDIT " + json.dumps(audit.summary()), flush=True)
