"""Resolve the same chat rendering policy for dispatch, preflight and serve."""

from pathlib import Path

from model_evaluation.sdk.checkpoint_inputs import chat_template, template_traits
from model_evaluation.sdk.runtime import AdapterError


def visual_input(inputs):
    modality = inputs.get("input_modality") or ""
    return any(
        part in {"image", "vision", "visual", "video"} for part in modality.split("_")
    )


def configured_content_format(params, *, reject_duplicates=False):
    value = params.get("chat_template_content_format")
    source = "parameter" if value is not None else "auto"
    args = iter(params.get("extra_args") or [])
    for arg in args:
        if not isinstance(arg, str):
            continue
        flag, sep, inline = arg.partition("=")
        if flag.replace("_", "-") == "--chat-template-content-format":
            if reject_duplicates and source == "extra_args":
                raise AdapterError(
                    "CONFIG_CONFLICT",
                    "--chat-template-content-format specified twice in extra_args",
                )
            value = inline if sep else next(args, "")
            source = "extra_args"
    return value, source


def rendering(inputs, context, tokenizer):
    deployment = inputs["deployment"]
    params = deployment.get("parameters") or {}
    model = inputs["model"]
    root = Path(deployment["model_location"]["local_path"])
    path = Path(tokenizer)
    external = not path.is_absolute() or path.resolve() != root.resolve()
    override = params.get("chat_template", model.get("chat_template"))
    cwd = params.get("cwd") or context.get("workspace")
    template, source = chat_template(path, override, cwd=Path(cwd) if cwd else None)
    traits = template_traits(template)
    content, origin = configured_content_format(params, reject_duplicates=True)
    if origin != "auto" and content not in ("auto", "string", "openai"):
        raise AdapterError(
            "CONFIG_INVALID",
            "chat_template_content_format requires auto, string or openai",
        )
    if content is None and visual_input(inputs) and traits["structured_content"]:
        content, origin = "openai", "detected"
    mode = inputs.get("thinking_mode") or params.get("thinking_mode") or "default"
    if mode == "disabled" and params.get("thinking_mode") == "required":
        raise AdapterError(
            "CONFIG_CONFLICT", "Backend requires thinking but evaluator disables it"
        )
    required = mode in ("required", "enabled")
    facts = {
        "external_tokenizer": external,
        "chat_template_source": source,
        "chat_template_content_format": content or "auto",
        "content_format_source": origin,
        "thinking_forced_off": traits["thinking_forced_off"] if template else None,
        "thinking_mode": mode,
    }
    if inputs.get("answer_protocol") in ("thinking", "direct"):
        facts["answer_protocol"] = inputs["answer_protocol"]
    warnings = []
    if external:
        warnings.append(
            {
                "code": "TOKENIZER_OVERRIDE",
                "message": "An independent tokenizer can replace the model chat template.",
            }
        )
    if traits["thinking_forced_off"] and (
        required or inputs.get("answer_protocol") == "thinking"
    ):
        message = "The selected chat template forces enable_thinking=false."
        if required:
            raise AdapterError(
                "CONFIG_CONFLICT",
                message,
                details={**facts, "reason": "THINKING_DISABLED"},
            )
        warnings.append({"code": "THINKING_DISABLED", "message": message})
    return {"facts": facts, "warnings": warnings}
