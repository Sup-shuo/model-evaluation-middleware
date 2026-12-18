"""Token accounting shared by native generation drivers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .driver import NativeDriverError

BUDGET_KEYS = ("max_tokens", "max_completion_tokens", "max_new_tokens")


def generation_limit(parameters: Mapping[str, Any], *, default: int) -> int:
    budgets = [parameters[k] for k in BUDGET_KEYS if parameters.get(k) is not None]
    if any(type(value) is not int or value < 1 for value in budgets):
        raise NativeDriverError(
            "REQUEST_INVALID", "token limit must be a positive integer"
        )
    if len(set(budgets)) > 1:
        raise NativeDriverError("REQUEST_INVALID", "conflicting token limits")
    return budgets[0] if budgets else default


def generation_eos(model, tokenizer):
    """Prefer the EOS setting used by generate, including an explicit None."""
    for source in (
        getattr(model, "generation_config", None),
        getattr(model, "config", None),
        tokenizer,
    ):
        if hasattr(source, "eos_token_id"):
            return source.eos_token_id
    return None


def finish_reason(
    token_ids: Sequence[int],
    eos_token_id: int | Sequence[int] | None,
    limit: int,
    *,
    matched_stop: bool = False,
) -> str:
    """Classify only new tokens, before removing EOS or trimming visible text."""
    if not token_ids or len(token_ids) > limit:
        raise NativeDriverError(
            "GENERATION_FAILED",
            "Expected a nonempty generation within the token budget",
            status=500,
        )
    eos_ids = (eos_token_id,) if isinstance(eos_token_id, int) else eos_token_id
    if matched_stop or (eos_ids and token_ids[-1] in eos_ids):
        return "stop"
    return "length" if len(token_ids) == limit else "stop"
