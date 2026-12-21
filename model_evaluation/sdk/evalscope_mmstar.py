"""The bound MMStar answer protocol shared by the EvalScope adapters."""

from model_evaluation.sdk.runtime import AdapterError


def _recommended_generation(parameters):
    """Bind the model card's complete sampling profile and the experiment seed."""
    generation = {}
    for name, low, high in (
        ("temperature", 0, 2),
        ("top_p", 0, 1),
        ("min_p", 0, 1),
        ("presence_penalty", -2, 2),
        ("repetition_penalty", 0, 2),
    ):
        value = parameters.get(name)
        exclusive = name in ("temperature", "top_p", "repetition_penalty")
        if (
            type(value) not in (int, float)
            or not low <= value <= high
            or (exclusive and value == low)
        ):
            raise AdapterError("CONFIG_INVALID", f"Invalid recommended {name}")
        # Equivalent YAML integers and decimals must produce the same protocol.
        generation[name] = float(value) if value else 0.0
    k = parameters.get("top_k")
    if type(k) is not int or (k != -1 and k < 1):
        raise AdapterError("CONFIG_INVALID", "Invalid recommended top_k")
    seed = parameters.get("seed")
    if type(seed) is not int or not 0 <= seed <= 4294967295:
        raise AdapterError("CONFIG_INVALID", "Invalid recommended seed")
    return {**generation, "top_k": k, "seed": seed}


def execution_batch(parameters, limits=None):
    """Return requested and effective worker counts. None means planning offline."""
    explicit = "execution_mode" in parameters
    mode = parameters.get("execution_mode")
    recommended = parameters.get("mmstar_standard") == "recommended"
    if explicit:
        if mode not in ("diagnostic", "standard", "throughput"):
            raise AdapterError("CONFIG_INVALID", "Unknown execution_mode")
        if parameters.get("mmstar_standard") not in (
            "recommended",
            "unified",
            "native",
        ):
            raise AdapterError("CONFIG_INVALID", "execution_mode requires MMStar v3")
        if mode == "standard" and "eval_batch_size" not in parameters:
            raise AdapterError(
                "CONFIG_INVALID", "standard requires explicit eval_batch_size"
            )
    serial = mode == "diagnostic" or (not explicit and recommended)
    default = 1 if serial else 16 if mode == "throughput" else 8
    requested = parameters.get("eval_batch_size", default)
    if type(requested) is not int or requested < 1:
        raise AdapterError(
            "CONFIG_INVALID", "eval_batch_size must be a positive integer"
        )
    if serial and requested != 1:
        raise AdapterError(
            "CONFIG_INVALID", "Serial execution requires eval_batch_size=1"
        )
    if limits is None:
        return requested, requested
    if not isinstance(limits, dict):
        raise AdapterError("CONFIG_INVALID", "Service limits must be an object")
    if "recommended_concurrency" not in limits:
        if mode == "throughput":
            raise AdapterError(
                "COMPATIBILITY_ERROR", "throughput requires recommended_concurrency"
            )
        return requested, requested
    cap = limits["recommended_concurrency"]
    if type(cap) is not int or cap < 1:
        raise AdapterError(
            "CONFIG_INVALID", "recommended_concurrency must be a positive integer"
        )
    if mode == "standard" and requested > cap:
        raise AdapterError(
            "COMPATIBILITY_ERROR",
            "Fixed eval_batch_size exceeds recommended_concurrency",
        )
    return requested, min(requested, cap)


def validate_sampling_mode(parameters):
    execution_batch(parameters)
    if parameters.get("mmstar_standard") != "recommended" and {
        "min_p",
        "presence_penalty",
        "repetition_penalty",
        "sampling_source",
    }.intersection(parameters):
        raise AdapterError(
            "CONFIG_INVALID",
            "Model sampling settings require mmstar_standard=recommended",
        )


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
    validate_sampling_mode(parameters)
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
        if standard not in ("unified", "native", "recommended") or thinking not in (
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
        if standard in ("unified", "recommended") and budget != (
            32768 if mode == "thinking" else 16384
        ):
            raise AdapterError(
                "CONFIG_INVALID", f"Unexpected {standard} MMStar output budget"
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
        if standard == "recommended":
            source = parameters.get("sampling_source")
            if not isinstance(source, str) or not source.strip():
                raise AdapterError(
                    "CONFIG_INVALID", "Missing recommended sampling_source"
                )
            if thinking == "default":
                raise AdapterError(
                    "CONFIG_INVALID",
                    "Recommended sampling needs explicit thinking_mode",
                )
            p.update(
                sampling_source=source, generation=_recommended_generation(parameters)
            )
        return p
    if thinking in ("default", "required"):
        return {"mode": mode, "max_tokens": budget, "version": 1}
    if thinking not in ("enabled", "disabled"):
        raise AdapterError("CONFIG_INVALID", "Invalid MMStar thinking_mode")
    return {"mode": mode, "max_tokens": budget, "version": 2, "thinking_mode": thinking}


def is_mmstar(task):
    return task.get("task_id") == "mm_star" or task.get("benchmark_id") == "mmstar"
