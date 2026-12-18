"""Observe serialized MMStar chat requests inside one evaluator process."""

import json
import math
from collections import Counter
from contextlib import contextmanager
from threading import Lock
from unittest.mock import patch

# Only numeric generation settings. Never serialize messages, URLs or headers.
_FIELDS = (
    "seed",
    "temperature",
    "top_p",
    "top_k",
    "max_tokens",
    "max_completion_tokens",
    "frequency_penalty",
    "presence_penalty",
    "repetition_penalty",
)


class RequestAudit:
    def __init__(self):
        self.lock = Lock()
        self.active = self.peak = self.unreadable = 0
        self.profiles = Counter()

    @contextmanager
    def observe(self, request):
        if request.method != "POST" or not request.url.path.endswith(
            "/chat/completions"
        ):
            yield
            return
        try:
            body = json.loads(request.content)
            profile = tuple(
                (name, body[name])
                for name in _FIELDS
                if type(body.get(name)) in (int, float) and math.isfinite(body[name])
            )
            del body
        except (ValueError, AttributeError, TypeError, RuntimeError, OverflowError):
            # Observation must not consume a streaming body or break the request.
            profile = None
        with self.lock:
            if profile is None:
                self.unreadable += 1
            else:
                self.profiles[profile] += 1
            self.active += 1
            self.peak = max(self.peak, self.active)
        try:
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


@contextmanager
def trace_requests():
    # EvalScope 1.10 uses the OpenAI SDK's sync and async default HTTP clients.
    # Intercept after extra_body merging, with the SDK's own retries and timeouts.
    from openai import DefaultAsyncHttpxClient, DefaultHttpxClient

    audit = RequestAudit()
    send = DefaultHttpxClient.send
    async_send = DefaultAsyncHttpxClient.send

    def traced(client, request, *args, **kwargs):
        with audit.observe(request):
            return send(client, request, *args, **kwargs)

    async def traced_async(client, request, *args, **kwargs):
        with audit.observe(request):
            return await async_send(client, request, *args, **kwargs)

    try:
        with (
            patch.object(DefaultHttpxClient, "send", traced),
            patch.object(DefaultAsyncHttpxClient, "send", traced_async),
        ):
            yield
    finally:
        print("MMSTAR_REQUEST_AUDIT " + json.dumps(audit.summary()), flush=True)
