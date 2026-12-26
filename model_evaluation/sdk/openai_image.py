"""Opt-in OpenAI Chat Completions image transport preflight."""

from model_evaluation.sdk.http import request_json
from model_evaluation.sdk.runtime import AdapterError

# Small, self-contained RGB PNG; no external URLs or dataset dependency.
_IMAGE = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAIAAAAlC+aJAAAAeUlEQVR4nO3PQQkAMAzAwEqpf1WTMhF7HINABFzm7H7dcEEDWtCAFjSgBQ1oQQNa0IAWNKAFDWhBA1rQgBY0oAUNaEEDWtCAFjSgBQ1oQQNa0IAWNKAFDWhBA1rQgBY0oAUNaEEDWtCAFjSgBQ1oQQNa0IAWNKAFj12kKwEPu0W5YAAAAABJRU5ErkJggg=="


def require_chat_image(
    url: str,
    model: str,
    *,
    verify_text: bool = False,
    enable_thinking: bool | None = None,
    timeout: float = 20.0,
) -> None:
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or timeout <= 0
    ):
        raise AdapterError(
            "CONFIG_INVALID", "Image input preflight timeout must be a positive number"
        )
    timeout_seconds = float(timeout)
    question = "What color is the image? Reply with one word."
    first = _probe(url, model, question, enable_thinking, timeout=timeout_seconds)
    if enable_thinking is not None:
        opposite = _probe(
            url, model, question, not enable_thinking, timeout=timeout_seconds
        )
        if first is None or opposite is None or first == opposite:
            raise AdapterError(
                "COMPATIBILITY_ERROR",
                "Cannot verify enable_thinking: missing or identical prompt_tokens for opposite template settings",
            )
    if verify_text:
        # The image and task stay fixed. Templates consuming chunk.content
        # instead of chunk.text can silently drop both questions.
        second = _probe(
            url,
            model,
            "Inspect the whole picture carefully. " * 4 + question,
            enable_thinking,
            timeout=timeout_seconds,
        )
        if first is None or second is None or second <= first:
            raise AdapterError(
                "COMPATIBILITY_ERROR",
                "Image input preflight could not verify question text: "
                "prompt_tokens missing or not increasing. Check the chat template, "
                "text content format and token usage reporting.",
            )


def _probe(
    url: str,
    model: str,
    question: str,
    enable_thinking: bool | None,
    *,
    timeout: float = 20.0,
) -> int | None:
    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": question},
                    {"type": "image_url", "image_url": {"url": _IMAGE}},
                ],
            }
        ],
        "max_tokens": 8,
        "temperature": 0,
    }
    if enable_thinking is not None:
        payload["chat_template_kwargs"] = {"enable_thinking": enable_thinking}
    try:
        _, reply = request_json(url, method="POST", payload=payload, timeout=timeout)
    except AdapterError as exc:
        raise AdapterError(
            "COMPATIBILITY_ERROR", f"Image input preflight failed: {exc}"
        ) from exc
    choices = reply.get("choices") if isinstance(reply, dict) else None
    first = choices[0] if isinstance(choices, list) and choices else None
    message = first.get("message") if isinstance(first, dict) else None
    if not isinstance(message, dict) or not any(
        isinstance(message.get(k), str) and message[k].strip()
        for k in ("content", "reasoning", "reasoning_content")
    ):
        raise AdapterError(
            "COMPATIBILITY_ERROR", "Image input preflight returned no generated text"
        )
    usage = reply.get("usage")
    count = usage.get("prompt_tokens") if isinstance(usage, dict) else None
    return count if type(count) is int and count > 0 else None
