"""Register evaluator parameters, sharing identical model recommendations."""

from copy import deepcopy

from model_evaluation.core.config.adapter_config import validate_adapter_user_parameters
from model_evaluation.core.errors import AdapterExecutionError, ConfigError


def register_evaluations(
    app, specs, base, *, client, system_parameters, requested, benchmarks, models
) -> dict[str, str]:
    if "compile_parameters" not in client.identity.manifest["operations"]:
        specs.register("evaluation", base)
        return {}

    # One isolated call per configuration. Never send model paths or backend settings.
    recommendations = {
        mid: row.get("recommended_sampling") for mid, row in models.items()
    }
    try:
        result = client.invoke(
            "compile_parameters",
            {
                "parameters": base.get("parameters", {}),
                "system": system_parameters,
                "requested": requested,
                "benchmarks": benchmarks,
                "recommendations": recommendations,
            },
        )
    except AdapterExecutionError as exc:
        if exc.code != "CONFIG_INVALID":
            raise
        raise ConfigError(str(exc)) from exc

    def register(profile, overrides):
        if overrides:
            profile.setdefault("parameters", {}).update(overrides)
            validate_adapter_user_parameters(
                app,
                "evaluator",
                client.identity.name,
                profile["parameters"],
                profile["id"],
            )
        specs.register("evaluation", profile)

    per_model = result.get("per_model")
    if not per_model:
        register(base, result["parameters"])
        return {}

    profiles = {}
    paired = {}
    for model_id, sampling in recommendations.items():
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
            register(profile, per_model[model_id])
            profiles[identity] = model_id, profile["id"]
        first, paired[model_id] = profiles[identity]
        if per_model[first] != per_model[model_id]:
            raise ConfigError(
                f"{model_id}: conflicting parameters for identical recommendations"
            )
    return paired
