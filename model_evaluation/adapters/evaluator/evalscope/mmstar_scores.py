"""Normalize the MMStar canonical score from paired EvalScope 1.10 evidence."""

import re
from collections import Counter, defaultdict

from model_evaluation.sdk.evalscope_mmstar import answer_protocol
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
    return "" if "<think>" in visible else visible.strip()


def _answer(text, mode):
    last = text.splitlines()[-1] if text else ""
    marked = re.fullmatch(
        r"ANSWER:[ \t]*(?:\[([A-D])\]|([A-D]))", last.strip(), re.IGNORECASE
    )
    if marked and (mode == "thinking" or text == last):
        return (marked[1] or marked[2]).upper()
    if mode == "direct" and re.fullmatch(r"[A-D]", text, re.IGNORECASE):
        return text.upper()
    return None


def projection(task, context_length):
    metadata = task.get("metadata") or {}
    protocol = metadata.get("mmstar_answer_protocol")
    if not isinstance(protocol, dict):
        _invalid("missing bound answer protocol")
    try:
        expected = answer_protocol(
            {
                "mmstar_answer_protocol": protocol.get("mode"),
                "max_tokens": protocol.get("max_tokens"),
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

    def project(kind, row, identity):
        if kind == "reviews":
            target = row.get("target")
            native = row["sample_score"]["score"]["value"].get("acc")
            if target not in ("A", "B", "C", "D") or native not in (0, 1):
                _invalid(
                    f"missing target or binary native review accuracy for {identity}"
                )
            return target, native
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
        answer = _answer(_visible(choice.get("message")), protocol["mode"])
        return reason, answer, input_tokens, used

    return protocol, project


def reconcile(protocol, records, rows, details, capacity):
    if not records:
        _invalid("missing paired sample evidence")
    totals = defaultdict(Counter)
    termination = Counter()
    max_input_tokens = 0
    for identity, (reason, answer, input_tokens, _) in records["predictions"].items():
        max_input_tokens = max(max_input_tokens, input_tokens)
        target, native = records["reviews"][identity]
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
