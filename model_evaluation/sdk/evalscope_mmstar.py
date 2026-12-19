"""The bound MMStar answer protocol shared by the EvalScope adapters."""

from model_evaluation.sdk.runtime import AdapterError


def max_tokens(parameters):
    if "max_tokens" not in parameters:
        return None
    value = parameters["max_tokens"]
    if type(value) is not int or value <= 0:
        raise AdapterError(
            "CONFIG_INVALID", "EvalScope max_tokens must be a positive integer"
        )
    return value


def answer_protocol(parameters):
    mode = parameters.get("mmstar_answer_protocol")
    budget = max_tokens(parameters)
    if mode not in ("thinking", "direct") or budget is None:
        raise AdapterError(
            "CONFIG_INVALID",
            "MMStar requires explicit mmstar_answer_protocol (thinking or direct) and max_tokens",
        )
    thinking = parameters.get("thinking_mode", "default")
    if "mmstar_standard" in parameters:
        standard = parameters["mmstar_standard"]
        if standard not in ("unified", "native") or thinking not in (
            "enabled",
            "disabled",
            "default",
        ):
            raise AdapterError(
                "CONFIG_INVALID", "Invalid MMStar standard or thinking mode"
            )
        if thinking != "default" and (thinking == "enabled") != (mode == "thinking"):
            raise AdapterError(
                "CONFIG_INVALID", "MMStar prompt conflicts with template switch"
            )
        if standard == "unified" and budget != (32768 if mode == "thinking" else 16384):
            raise AdapterError(
                "CONFIG_INVALID", "Unexpected unified MMStar output budget"
            )
        if (
            parameters.get("max_budget_exhausted_rate", 0.01) != 0.01
            or parameters.get("min_parseable_rate", 0.95) != 0.95
        ):
            raise AdapterError(
                "CONFIG_INVALID", "Standard MMStar quality thresholds are fixed"
            )
        p = {
            "mode": mode,
            "max_tokens": budget,
            "version": 3,
            "mmstar_standard": standard,
        }
        if thinking != "default":
            p["thinking_mode"] = thinking
        return p
    if thinking in ("default", "required"):
        return {"mode": mode, "max_tokens": budget, "version": 1}
    if thinking not in ("enabled", "disabled"):
        raise AdapterError("CONFIG_INVALID", "Invalid MMStar thinking_mode")
    return {"mode": mode, "max_tokens": budget, "version": 2, "thinking_mode": thinking}


def is_mmstar(task):
    return task.get("task_id") == "mm_star" or task.get("benchmark_id") == "mmstar"
