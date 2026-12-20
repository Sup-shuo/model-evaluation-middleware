"""Compile explicit per-model recommendations into ordinary frozen profiles."""

from __future__ import annotations

from copy import deepcopy

from model_evaluation.core.config.adapter_config import validate_adapter_user_parameters
from model_evaluation.core.errors import ConfigError

_SAMPLING = (
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "presence_penalty",
    "repetition_penalty",
)


def register_evaluations(
    app, specs, base, *, system_parameters, requested, benchmarks, models
) -> dict[str, str]:
    """Share a profile only when its full recommendation, including source, matches."""
    if base.get("parameters", {}).get("mmstar_standard") != "recommended":
        specs.register("evaluation", base)
        return {}

    if benchmarks != ["mmstar"] or requested.get("mmstar_standard") != "recommended":
        raise ConfigError(
            "Select mmstar alone and explicitly request mmstar_standard=recommended"
        )
    for layer, params in (("system", system_parameters), ("evaluation", requested)):
        conflicts = set(params).intersection((*_SAMPLING, "sampling_source"))
        if conflicts:
            raise ConfigError(
                f"{layer} cannot override recommended_sampling: {sorted(conflicts)}"
            )
        batch = params.get("eval_batch_size", 1)
        if type(batch) is not int or batch != 1:
            raise ConfigError("recommended_sampling requires eval_batch_size=1")

    if type(requested.get("seed")) is not int:
        raise ConfigError(
            "recommended_sampling requires an explicit integer seed in evaluation"
        )
    thinking = requested.get("thinking_mode")
    if thinking not in ("enabled", "disabled"):
        raise ConfigError(
            "recommended_sampling requires explicit thinking_mode in evaluation"
        )

    profiles = {}
    paired = {}
    for model_id, row in models.items():
        sampling = row.get("recommended_sampling")
        if not sampling or type(sampling.get("top_k")) is not int:
            raise ConfigError(
                f"{model_id}: explicit recommended_sampling with integer top_k required"
            )
        if sampling["thinking_mode"] != thinking:
            raise ConfigError(
                f"{model_id}: recommended_sampling thinking_mode mismatch"
            )
        model = specs.resolve("model", model_id)
        if "recommended_sampling" in model["metadata"]:
            raise ConfigError(
                f"{model_id}: declare recommended_sampling only on the model"
            )
        model["metadata"]["recommended_sampling"] = deepcopy(sampling)
        specs.register("model", model)

        identity = tuple(sorted(sampling.items()))
        if identity not in profiles:
            profile = deepcopy(base)
            if profiles:
                profile["id"] += "-" + model_id
            profile["parameters"].update(
                {key: sampling[key] for key in _SAMPLING},
                sampling_source=sampling["source"],
                eval_batch_size=1,
            )
            validate_adapter_user_parameters(
                app,
                "evaluator",
                profile["framework"]["adapter"],
                profile["parameters"],
                f"{model_id}.recommended_sampling",
            )
            specs.register("evaluation", profile)
            profiles[identity] = profile["id"]
        paired[model_id] = profiles[identity]
    return paired
