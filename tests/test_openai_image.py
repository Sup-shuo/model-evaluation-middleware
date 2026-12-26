import unittest
from unittest.mock import patch

from model_evaluation.sdk.openai_image import require_chat_image
from model_evaluation.sdk.runtime import AdapterError


class OpenAIImageTests(unittest.TestCase):
    def test_image_request_uses_inline_png(self):
        with patch(
            "model_evaluation.sdk.openai_image.request_json",
            return_value=(
                200,
                {"choices": [{"message": {"content": "red"}}]},
            ),
        ) as request:
            require_chat_image("http://localhost/v1/chat/completions", "vl")
        args = request.call_args.kwargs
        self.assertEqual(args["method"], "POST")
        self.assertTrue(
            args["payload"]["messages"][0]["content"][1]["image_url"]["url"].startswith(
                "data:image/png;base64,"
            )
        )

    def test_image_request_requires_generated_response(self):
        for reply in ({}, {"choices": [{"message": {"content": ""}}]}):
            with self.subTest(reply=reply):
                with patch(
                    "model_evaluation.sdk.openai_image.request_json",
                    return_value=(200, reply),
                ):
                    with self.assertRaisesRegex(AdapterError, "Image input preflight"):
                        require_chat_image("http://localhost/v1/chat/completions", "vl")

    def test_image_request_rejection_is_a_compatibility_failure(self):
        with patch(
            "model_evaluation.sdk.openai_image.request_json",
            side_effect=AdapterError(
                "SERVICE_NOT_READY",
                "HTTP 400: image inputs not supported",
            ),
        ):
            with self.assertRaisesRegex(AdapterError, "image inputs not supported"):
                require_chat_image("http://localhost/v1/chat/completions", "vl")

    def test_image_request_forwards_configured_timeout_to_all_probes(self):
        replies = [
            (
                200,
                {
                    "choices": [{"message": {"content": "red"}}],
                    "usage": {"prompt_tokens": 10},
                },
            ),
            (
                200,
                {
                    "choices": [{"message": {"content": "red"}}],
                    "usage": {"prompt_tokens": 14},
                },
            ),
            (
                200,
                {
                    "choices": [{"message": {"content": "red"}}],
                    "usage": {"prompt_tokens": 22},
                },
            ),
        ]
        with patch(
            "model_evaluation.sdk.openai_image.request_json",
            side_effect=replies,
        ) as request:
            require_chat_image(
                "http://localhost/v1/chat/completions",
                "vl",
                verify_text=True,
                enable_thinking=False,
                timeout=600,
            )
        self.assertEqual(request.call_count, 3)
        for call in request.call_args_list:
            self.assertEqual(call.kwargs["timeout"], 600.0)

    def test_image_request_rejects_invalid_timeout(self):
        for bad in (0, -1, True):
            with self.subTest(timeout=bad):
                with self.assertRaisesRegex(AdapterError, "positive number"):
                    require_chat_image(
                        "http://localhost/v1/chat/completions",
                        "vl",
                        timeout=bad,
                    )
