"""Reject recorded generation failures before accepting EvalScope metrics."""

from __future__ import annotations

from pathlib import Path

from model_evaluation.sdk.jsonutil import loads as json_loads
from model_evaluation.sdk.runtime import AdapterError


def sample_rows(paths, kind):
    for path in paths:
        if not path.is_file() or path.is_symlink():
            continue
        with path.open(encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    row = json_loads(line)
                except (ValueError, TypeError) as exc:
                    if kind == "reviews":
                        raise AdapterError(
                            "RESULT_INVALID",
                            f"EvalScope completeness: invalid reviews JSON at {path}:{number}: {exc}",
                        ) from exc
                    raise AdapterError(
                        "RESULT_INVALID",
                        f"invalid EvalScope {kind} {path}:{number}: {exc}",
                    ) from exc
                if not isinstance(row, dict):
                    if kind == "reviews":
                        raise AdapterError(
                            "RESULT_INVALID",
                            f"EvalScope completeness: non-object reviews row at {path}:{number}",
                        )
                    raise AdapterError(
                        "RESULT_INVALID",
                        f"EvalScope {kind} must be an object: {path}:{number}",
                    )
                yield path, number, row


def prediction_rows(root: Path, *, paths=None):
    """Inspect structured output, not answer text or whether an answer is correct."""
    if paths is None:
        paths = sorted((root / "predictions").rglob("*.jsonl"))
    for path, number, row in sample_rows(paths, "prediction"):
        output = row.get("model_output")
        if isinstance(output, dict):
            reason = output.get("error")
            choices = output.get("choices")
            if isinstance(choices, list) and any(
                isinstance(choice, dict) and choice.get("stop_reason") == "model_length"
                for choice in choices
            ):
                reason = "model_length: input exceeds the service context budget"
            if reason:
                raise AdapterError(
                    "RESULT_INVALID",
                    f"EvalScope recorded a generation failure at {path}:{number}: {str(reason)[:300]}",
                )
        yield path, number, row


def validate_predictions(root: Path) -> None:
    for _ in prediction_rows(root):
        pass
