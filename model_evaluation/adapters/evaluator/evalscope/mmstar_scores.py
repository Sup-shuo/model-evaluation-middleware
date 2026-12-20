"""Normalize the MMStar canonical score from paired EvalScope 1.10 evidence."""

import re
from collections import Counter, defaultdict
from typing import NamedTuple

from model_evaluation.sdk.evalscope_mmstar import answer_protocol
from model_evaluation.sdk.repetition import PeriodicTail, periodic_tail
from model_evaluation.sdk.repetition import repeated_tail as _repeated_tail
from model_evaluation.sdk.runtime import AdapterError


def _invalid(message):
    raise AdapterError("RESULT_INVALID", f"EvalScope MMStar: {message}")


def _visible(message):
    content = message.get("content") if isinstance(message, dict) else None
    if isinstance(content, list):
        parts = []
        for part in content:
            if not isinstance(part, dict):
                _invalid("invalid model message content")
            if part.get("type") == "reasoning" and isinstance(
                part.get("reasoning"), str
            ):
                continue
            if part.get("type") != "text" or not isinstance(part.get("text"), str):
                _invalid("unknown model message content")
            parts.append(part["text"])
        content = "\n".join(parts)
    if not isinstance(content, str):
        _invalid("missing model message content")
    # Some OpenAI-compatible servers include reasoning inline instead of
    # returning a separate content block. Only text outside those tags counts.
    visible = content.rsplit("</think>", 1)[-1]
    unclosed = "<think>" in visible
    return ("" if unclosed else visible.strip()), unclosed


def _answer(text, mode):
    last = text.splitlines()[-1] if text else ""
    marked = re.fullmatch(
        r"ANSWER:[ \t]*(?:\[([A-D])\]|([A-D]))", last.strip(), re.IGNORECASE
    )
    if marked and (mode in ("thinking", "unified") or text == last):
        return (marked[1] or marked[2]).upper()
    if mode in ("direct", "unified") and re.fullmatch(r"[A-D]", text, re.IGNORECASE):
        return text.upper()
    return None


class _Prediction(NamedTuple):
    reason: str
    answer: str | None
    input_tokens: int
    output_tokens: int
    issue: str | None
    repeated_tail: bool
    unified_answer: str | None
    budget_loop: PeriodicTail | None


def _budget_loop(content):
    # _visible validated the blocks. Never join a reasoning block to an answer.
    if isinstance(content, str):
        return periodic_tail(content)
    loops = (periodic_tail(part[part["type"]]) for part in content)
    return max((p for p in loops if p), key=lambda p: p.length, default=None)


class _Review(NamedTuple):
    target: str
    native: int
    extraction: str


def _native_extraction(score, target):
    """Identify evidence consistent with EvalScope 1.10's last-uppercase fallback."""
    text = score.get("prediction")
    if not isinstance(text, str) or score.get("extracted_prediction") != target:
        return "unknown"
    # A marked answer in a paragraph can earn native credit without fallback.
    if re.search(r"(?i)ANSWER\s*:\s*[A-Za-z\d ,]+(?:[^\w]|$)", text):
        return "marked"
    for i in range(len(text) - 1, -1, -1):
        if text[i].isupper():
            if text[i] != target:
                return "unknown"
            if (i and text[i - 1].isalpha()) or text[i + 1 : i + 2].isalpha():
                return "fallback_word_letter"
            return "fallback_other"
    return "unknown"


def _response_audit(records, budget):
    """Summarize response patterns separately from the score and optional gates."""
    answers, targets, rejected = Counter(), Counter(), Counter()
    repeated = repeated_at_limit = stop_at_limit = 0
    loops = []
    missed = 0
    for identity, prediction in records["predictions"].items():
        review = records["reviews"][identity]
        targets[review.target] += 1
        if prediction.answer:
            answers[prediction.answer] += 1
        elif review.native:
            rejected[review.extraction] += 1
        # EOS can be the final allowed token. Do not override the reported stop.
        if prediction.reason == "stop" and prediction.output_tokens == budget:
            stop_at_limit += 1
        if prediction.repeated_tail:
            repeated += 1
            repeated_at_limit += prediction.reason == "max_tokens"
        if prediction.budget_loop:
            loops.append(prediction.budget_loop)
            missed += not prediction.repeated_tail
    return {
        "canonical_answer_counts": {letter: answers[letter] for letter in "ABCD"},
        "target_counts": {letter: targets[letter] for letter in "ABCD"},
        "stop_at_limit_count": stop_at_limit,
        "repeated_tail_count": repeated,
        "repeated_tail_at_limit_count": repeated_at_limit,
        "periodic_tail_at_limit": {
            "count": len(loops),
            "outside_repeated_tail_count": missed,
            "max_period_chars": max((p.period for p in loops), default=0),
            "periodic_chars": sum(p.length for p in loops),
        },
        "native_correct_unparseable_count": sum(rejected.values()),
        "native_correct_unparseable_by_extraction": {
            key: rejected[key]
            for key in ("marked", "fallback_word_letter", "fallback_other", "unknown")
        },
    }


def _parse_issue(text, mode, unclosed):
    # Only classify rejected answers. Never use these matches to award credit.
    if unclosed:
        return "unclosed_reasoning"
    if not text:
        return "empty_output"
    last = text.splitlines()[-1].strip()
    if mode == "direct" and text != last and _answer(last, "thinking"):
        return "explanation_then_answer"
    if re.match(r"[A-D]\s*[:：]\s*\S", last, re.IGNORECASE):
        return "option_with_text"
    if re.match(r"ANSWER:[ \t]*(?:\[[A-D]\]|[A-D]\b)\s*\S", last, re.IGNORECASE):
        return "answer_with_trailing_text"
    return "other_format_mismatch"


def audit_metadata(records, stats, parameters):
    issues = Counter()
    for identity, prediction in records["predictions"].items():
        target, native, _ = records["reviews"][identity]
        correct = prediction.answer == target
        if correct != bool(native):
            issues["canonical_only_correct" if correct else "native_only_correct"] += 1
        if prediction.issue:
            issues[prediction.issue] += 1
            if prediction.issue not in {"empty_output", "unclosed_reasoning"}:
                issues["format_mismatch"] += 1

    issues["budget_exhausted_no_answer"] = stats["max_tokens_no_answer"]
    issues["score_disagreement"] = (
        issues["native_only_correct"] + issues["canonical_only_correct"]
    )
    audit = {
        f"{key}_count": issues[key]
        for key in (
            "empty_output",
            "unclosed_reasoning",
            "budget_exhausted_no_answer",
            "format_mismatch",
            "option_with_text",
            "answer_with_trailing_text",
            "explanation_then_answer",
            "other_format_mismatch",
            "native_only_correct",
            "canonical_only_correct",
            "score_disagreement",
        )
    }
    audit["parseable_rate"] = stats["answer_coverage"]
    audit["budget_exhausted_rate"] = stats["max_tokens"] / stats["total"]
    metadata = {
        "parse_audit": audit,
        "response_audit": _response_audit(records, stats["protocol"]["max_tokens"]),
    }
    gate = quality_gate(stats, parameters)
    if gate:
        metadata["quality_gate"] = gate
    return metadata


def quality_gate(stats, parameters, *, reporting_overrides=None):
    """Rebuild the bound checks from counts, keeping optional reporting separate."""
    if stats["protocol"]["version"] == 3:
        parameters = {"max_budget_exhausted_rate": 0.01, "min_parseable_rate": 0.95}
    if reporting_overrides:
        parameters = {**parameters, **reporting_overrides}
    checks = {}
    for key, metric in (
        ("max_budget_exhausted_rate", "max_tokens"),
        ("min_parseable_rate", "answered"),
    ):
        if key not in parameters:
            continue
        limit = parameters[key]
        if type(limit) not in (int, float) or not 0 <= limit <= 1:
            raise AdapterError(
                "CONFIG_INVALID", f"{key} must be a number between 0 and 1"
            )
        observed = stats[metric] / stats["total"]
        checks[key] = {
            "threshold": limit,
            "observed": observed,
            "passed": observed <= limit
            if key.startswith("max_")
            else observed >= limit,
        }
    if checks:
        return {
            "passed": all(check["passed"] for check in checks.values()),
            "checks": checks,
        }
    return None


def projection(task, context_length):
    metadata = task.get("metadata") or {}
    protocol = metadata.get("mmstar_answer_protocol")
    if not isinstance(protocol, dict):
        _invalid("missing bound answer protocol")
    if protocol.get("mmstar_standard") == "recommended" and not isinstance(
        protocol.get("generation"), dict
    ):
        _invalid("missing recommended generation settings")
    try:
        expected = answer_protocol(
            {
                "mmstar_answer_protocol": protocol.get("mode"),
                "max_tokens": protocol.get("max_tokens"),
                **(
                    {"mmstar_standard": protocol["mmstar_standard"]}
                    if "mmstar_standard" in protocol
                    else {}
                ),
                "thinking_mode": protocol.get("thinking_mode", "default"),
                **(
                    {
                        "sampling_source": protocol.get("sampling_source"),
                        **protocol.get("generation", {}),
                    }
                    if protocol.get("mmstar_standard") == "recommended"
                    else {}
                ),
            }
        )
    except AdapterError as exc:
        _invalid(str(exc))
    metric_contract = task.get("metrics") or {}
    if (
        protocol != expected
        or metric_contract.get("namespace") != "canonical"
        or metric_contract.get("mapping") != {"mean_acc": "accuracy"}
    ):
        _invalid("unsupported bound answer/metric protocol")
    budget = protocol["max_tokens"]
    if type(context_length) is not int or context_length <= budget:
        _invalid("missing or invalid serving context length")

    if (
        protocol.get("mmstar_standard") in ("unified", "recommended")
        and context_length < budget + 8192
    ):
        _invalid(
            f"context length disagrees with {protocol['mmstar_standard']} MMStar standard"
        )

    def project(kind, row, identity):
        if kind == "reviews":
            target = row.get("target")
            score = row["sample_score"]["score"]
            native = score["value"].get("acc")
            if target not in ("A", "B", "C", "D") or native not in (0, 1):
                _invalid(
                    f"missing target or binary native review accuracy for {identity}"
                )
            extraction = _native_extraction(score, target) if native else "unknown"
            return _Review(target, native, extraction)
        output = row["model_output"]
        if len(output["choices"]) != 1:
            _invalid(f"expected one model choice for {identity}")
        choice = output["choices"][0]
        reason = choice.get("stop_reason")
        if reason not in ("stop", "max_tokens"):
            _invalid(f"unknown termination {reason!r} for {identity}")
        usage = output.get("usage")
        used = usage.get("output_tokens") if isinstance(usage, dict) else None
        if (
            type(used) is not int
            or not 0 <= used <= budget
            or (reason == "max_tokens" and used != budget)
        ):
            _invalid(f"missing or inconsistent output token usage for {identity}")
        input_tokens = usage.get("input_tokens")
        if type(input_tokens) is not int or input_tokens < 1:
            _invalid(f"missing or invalid input token usage for {identity}")
        if input_tokens + budget > context_length:
            _invalid(
                f"insufficient serving context for {identity}: input_tokens={input_tokens} + "
                f"max_tokens={budget} exceeds context_length={context_length}"
            )
        text, unclosed = _visible(choice.get("message"))
        unified = _answer(text, "unified")
        answer = (
            unified if protocol["version"] == 3 else _answer(text, protocol["mode"])
        )
        issue = None if answer else _parse_issue(text, protocol["mode"], unclosed)
        content = choice["message"]["content"]
        repeated = _repeated_tail(content)
        loop = _budget_loop(content) if reason == "max_tokens" else None
        return _Prediction(
            reason, answer, input_tokens, used, issue, repeated, unified, loop
        )

    return protocol, project


def reconcile(protocol, records, rows, details, capacity):
    if not records:
        _invalid("missing paired sample evidence")
    totals = defaultdict(Counter)
    termination = Counter()
    max_input_tokens = 0
    for identity, prediction in records["predictions"].items():
        reason, answer = prediction.reason, prediction.answer
        max_input_tokens = max(max_input_tokens, prediction.input_tokens)
        target, native, _ = records["reviews"][identity]
        termination[reason] += 1
        termination["answered" if answer else f"{reason}_no_answer"] += 1
        total = totals[identity[0]]
        total["count"] += 1
        total["native"] += native
        total["correct"] += int(answer == target)

    def verify(row, count, expected):
        score = row.get("score")
        if (
            not is_native_mmstar_row(row)
            or row.get("num") != count
            or not count
            or type(score) not in (float, int)
            or score != expected
        ):
            _invalid("native report accuracy does not match its paired reviews")

    if len(rows) != 1 or len(details) != len(totals):
        _invalid("unexpected native mean_acc report structure")
    overall = sum(totals.values(), Counter())
    count = overall["count"]
    native_weighted = 0.0
    breakdowns = {}
    for row in details:
        subset = row.get("subset_name")
        if (
            row.get("category_name") != "default"
            or subset not in totals
            or subset in breakdowns
        ):
            _invalid(f"unexpected native subset {subset!r}")
        total = totals[subset]
        native = round(total["native"] / total["count"], 4)
        verify(row, total["count"], native)
        native_weighted += native * total["count"]
        breakdowns[subset] = round(total["correct"] / total["count"], 4)
    # EvalScope 1.10 aggregates the already rounded subset scores for MMStar's
    # single category. The canonical score uses the actual paired sample counts.
    verify(rows[0], count, round(native_weighted / count, 4))
    stats = {
        name: termination[name]
        for name in (
            "stop",
            "max_tokens",
            "answered",
            "stop_no_answer",
            "max_tokens_no_answer",
        )
    }
    stats["total"] = count
    stats["answer_coverage"] = stats["answered"] / stats["total"]
    stats["service_context_length"], stats["service_context_length_evidence"] = capacity
    stats["max_input_tokens"] = max_input_tokens
    return (
        round(overall["correct"] / count, 4),
        breakdowns,
        {"protocol": protocol, **stats},
    )


def is_native_mmstar_row(row):
    dataset = row.get("dataset_name") or row.get("dataset")
    metric = row.get("metric_name") or row.get("metric")
    return dataset == "mm_star" and metric == "mean_acc"
