"""Select comparison evidence from public, frozen run records."""

import re
from pathlib import PurePosixPath

from model_evaluation.adapters.backend.vllm.rendering import configured_content_format

COMPARISON_VERSION = 3


def _select(record, names):
    return {name: record[name] for name in names if record.get(name) is not None}


def comparison_conditions(
    config, versions, metadata, framework, backend, benchmark, *, is_derived
):
    evaluator = config["evaluator"]
    parameters = evaluator.get("parameters") or {}
    deployment = config["backend"]
    backend_parameters = deployment.get("parameters") or {}
    recorded = metadata.get("comparison_execution") or {}
    backend_version = versions.get("backend") or {}
    evaluator_version = versions.get("evaluator") or {}
    facts = evaluator_version.get("facts") or {}
    engine = next(
        (
            probe["facts"]
            for probe in backend_version.get("probes", [])
            if probe.get("status") == "passed"
            and (probe.get("facts") or {}).get("backend") == backend
        ),
        {},
    )
    mode = (deployment.get("management") or {}).get("mode")
    probed_version = next(
        (
            probe["version"]
            for probe in backend_version.get("probes", [])
            if probe.get("id") == "backend.import"
            and probe.get("status") == "passed"
            and probe.get("version")
        ),
        None,
    )
    model = config["model"]
    model_source = model.get("source") or {}
    tokenizer = model.get("tokenizer") or {}
    runtime = versions.get("runtime") or {}
    device = versions.get("device") or {}
    alignment = {
        "Evaluator version": facts.get("framework_version"),
        "Evaluator adapter version": evaluator_version.get("adapter_version"),
        "Task protocol identity": metadata.get("protocol_fingerprint"),
    }
    if "protocol" in evaluator:
        alignment["Evaluation protocol"] = evaluator["protocol"]
    if framework == "coco_caption":
        alignment["Caption mode"] = metadata.get("caption_mode", "native")
        if "service_restart" in parameters:
            alignment["Service restart policy"] = parameters["service_restart"]
        alignment["Evaluator version"] = metadata.get("scorer_version")
        alignment["Declared dataset snapshot revision"] = (
            config["benchmark"].get("metadata", {}).get("dataset_snapshot_revision")
        )
    if framework == "evalscope":
        effective = recorded.get("evaluator") or {}
        if "execution_mode" in parameters or "execution_mode" in effective:
            alignment["Execution mode"] = effective.get("execution_mode")
        generation = {
            **_select(
                parameters, ("temperature", "top_p", "top_k", "max_tokens", "seed")
            ),
            **(recorded.get("generation") or {}),
        }
        for key in (
            "temperature",
            "top_p",
            "min_p",
            "presence_penalty",
            "repetition_penalty",
        ):
            if type(generation.get(key)) in (int, float):
                generation[key] = float(generation[key])
        alignment.update(
            {
                "Temperature": generation.get("temperature"),
                "Top-p": generation.get("top_p"),
                "Top-k": generation.get("top_k"),
                "Output token budget": generation.get("max_tokens"),
                "Generation seed": generation.get("seed"),
                "Evaluation batch size": effective.get(
                    "eval_batch_size", parameters.get("eval_batch_size")
                ),
                "Dataset hub": effective.get(
                    "dataset_hub", parameters.get("dataset_hub")
                ),
            }
        )
        if parameters.get("thinking_mode") in ("enabled", "disabled"):
            alignment["Requested template thinking"] = parameters["thinking_mode"]
    if framework == "lm_eval":
        effective = recorded.get("evaluator") or {}
        alignment.update(
            {
                "Evaluator revision": effective.get(
                    "framework_revision", parameters.get("framework_revision")
                ),
                "Evaluator input limit": effective.get(
                    "max_length", parameters.get("max_length")
                ),
                "Tokenized requests": effective.get(
                    "tokenized_requests", parameters.get("tokenized_requests")
                ),
                "Request seed": effective.get(
                    "request_seed", parameters.get("request_seed")
                ),
            }
        )
        alignment.update(
            _select(
                effective,
                (
                    "random_seed",
                    "numpy_random_seed",
                    "torch_random_seed",
                    "fewshot_random_seed",
                    "pythonhashseed",
                ),
            )
        )
    mmstar = metadata.get("mmstar_answer_protocol") or {}
    if benchmark == "mmstar" and framework == "evalscope":
        answer = mmstar.get("protocol") or {}
        if answer.get("version") == 3:
            alignment["Quality gate passed"] = metadata.get("quality_gate", {}).get(
                "passed"
            )
        if answer.get("mmstar_standard") == "recommended":
            alignment.update(
                {
                    "MMStar standard": "recommended",
                    "Sampling source": answer.get("sampling_source"),
                    "Min-p": generation.get("min_p"),
                    "Presence penalty": generation.get("presence_penalty"),
                    "Repetition penalty": generation.get("repetition_penalty"),
                }
            )
        benchmark_metadata = config["benchmark"].get("metadata") or {}
        dataset_revision = benchmark_metadata.get("dataset_snapshot_revision")
        if not isinstance(dataset_revision, str) or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}", dataset_revision
        ):
            dataset_revision = None
        alignment.update(
            {
                "Answer protocol": answer.get(
                    "mode", parameters.get("mmstar_answer_protocol")
                ),
                "Answer scoring version": answer.get("version"),
                "Declared dataset snapshot revision": dataset_revision,
            }
        )
    alignment["Service context"] = recorded.get(
        "service_context_length", mmstar.get("service_context_length")
    )
    if backend == "vllm":
        location = deployment.get("model_location") or {}
        model_path = location.get("local_path")
        selected_tokenizer = location.get("tokenizer_path") or tokenizer.get("ref")
        independent_tokenizer = bool(
            selected_tokenizer
            and (
                not model_path
                or PurePosixPath(selected_tokenizer) != PurePosixPath(model_path)
            )
        )
        backend_comparison = backend_version.get("comparison") or {}
        generation_config = backend_comparison.get(
            "generation_config", backend_parameters.get("generation_config")
        )
        generation_config = (
            generation_config
            if generation_config in ("auto", "vllm")
            else ("custom" if generation_config is not None else None)
        )
        selected_devices = ((config.get("system") or {}).get("device") or {}).get(
            "devices"
        )
        selected_devices = device.get("devices") or selected_devices
        managed = mode == "managed"
        if managed:
            # Older frozen records may have no rendering evidence. Do not infer
            # template behavior by reading today's checkpoint or tokenizer.
            evidence = {**backend_comparison, **engine}
            if "chat_template_content_format" not in evidence:
                selected, _ = configured_content_format(backend_parameters)
                if selected in ("auto", "string", "openai"):
                    evidence["chat_template_content_format"] = selected
            if (
                "thinking_mode" not in evidence
                and backend_parameters.get("thinking_mode") == "required"
            ):
                evidence["thinking_mode"] = "required"
            independent_tokenizer = evidence.get(
                "external_tokenizer", independent_tokenizer
            )
            for field, label in (
                ("external_tokenizer", "External tokenizer"),
                ("chat_template_source", "Chat template source"),
                ("chat_template_content_format", "Chat template content format"),
                ("thinking_forced_off", "Template forces thinking off"),
                ("thinking_mode", "Thinking mode"),
                ("answer_protocol", "Requested answer protocol"),
                ("tokenizer_identity", "Tokenizer identity"),
            ):
                if field in evidence:
                    alignment[label] = evidence[field]
        tp = engine.get(
            "tensor_parallel_size", backend_parameters.get("tensor_parallel_size")
        )
        dp = engine.get("resolved_data_parallel_size")
        if dp is None:
            dp = engine.get(
                "data_parallel_size", backend_parameters.get("data_parallel_size")
            )
        alignment.update(
            {
                "Tensor parallel size": tp if managed else None,
                "Data parallel size": dp if managed else None,
                "Selected device count": len(selected_devices)
                if managed and isinstance(selected_devices, list) and selected_devices
                else None,
                "Backend seed": backend_comparison.get(
                    "seed", backend_parameters.get("seed")
                )
                if managed
                else None,
                "Backend generation config": generation_config if managed else None,
            }
        )
    platform = {
        "Backend version": (engine.get("packages") or {}).get(backend)
        or backend_version.get("version")
        or probed_version,
        "Backend adapter version": backend_version.get("adapter_version"),
        "Backend packages": _select(
            engine.get("packages") or {}, ("vllm-metax", "torch", "transformers")
        ),
        "Management mode": mode,
        "Hardware": sorted(
            {d["name"] for d in device.get("devices", []) if d.get("name")}
        )
        or None,
        "Runtime": runtime.get("family"),
        "Runtime version": runtime.get("version"),
        "Driver version": runtime.get("driver_version"),
    }
    artifact = {
        "Declared model revision": model_source.get("revision"),
        "Tokenizer": (
            "Independent override (identity unverified)"
            if independent_tokenizer
            else "Model artifact"
        )
        if backend == "vllm" and mode == "managed"
        else None,
        "Weight format": model.get("format"),
        "Quantization": engine.get("quantization", model.get("quantization")),
        "Precision": engine.get("dtype", backend_parameters.get("dtype")),
        "Language-only": engine.get(
            "language_model_only", backend_parameters.get("language_model_only")
        ),
    }
    unknown = [key for key, value in alignment.items() if value is None]
    if not platform["Backend version"]:
        unknown.append("Backend version")
    if mode in {"external", "attached"}:
        unknown.append("served artifact identity")
    revision = model_source.get("revision")
    if not isinstance(revision, str) or not re.fullmatch(
        r"[0-9a-fA-F]{40,64}", revision
    ):
        unknown.append("model weight identity (no pinned artifact revision)")
    elif is_derived and model_source.get("type") == "local":
        unknown.append(
            "local derived weight identity (conversion target needs verification)"
        )
    if backend == "vllm" and mode == "managed":
        if alignment.get("Chat template content format") == "auto":
            unknown.append("backend-selected chat template content format")
        if independent_tokenizer:
            unknown.append("independent tokenizer identity")
        if backend_comparison.get(
            "custom_chat_template",
            backend_parameters.get("chat_template", model.get("chat_template")),
        ):
            unknown.append("custom chat template")
        if backend_comparison.get(
            "custom_arguments", backend_parameters.get("extra_args")
        ):
            unknown.append("custom backend arguments")
        if generation_config == "custom":
            unknown.append("custom backend generation config")
    if framework == "lm_eval":
        cleanliness = (recorded.get("evaluator") or {}).get("framework_dirty")
        if cleanliness is not False:
            unknown.append("verified clean evaluator source")
    return {
        "version": COMPARISON_VERSION,
        "alignment": alignment,
        "platform": platform,
        "artifact": artifact,
        "unknown": unknown,
    }


def comparison_blockers(current, baseline):
    """Require equivalent experiment and artifact records, allowing different platforms."""
    reasons = []
    for side, record in (("current", current), ("baseline", baseline)):
        if not isinstance(record, dict) or record.get("version") != COMPARISON_VERSION:
            reasons.append(f"{side}: missing current comparison evidence")
            continue
        for field in ("alignment", "artifact", "platform"):
            if not isinstance(record.get(field), dict) or not record[field]:
                reasons.append(f"{side}: missing {field}")
        alignment = record.get("alignment")
        if isinstance(alignment, dict):
            evaluation = alignment.get("Evaluation protocol")
            if isinstance(evaluation, dict) and evaluation.get("purpose") != "formal":
                reasons.append(f"{side}: non-formal evaluation protocol")
            if alignment.get("Execution mode", "standard") != "standard":
                reasons.append(f"{side}: non-formal execution mode")
        if not isinstance(record.get("unknown"), list):
            reasons.append(f"{side}: missing evidence status")
        else:
            reasons.extend(f"{side}: {gap}" for gap in record["unknown"])
    if isinstance(current, dict) and isinstance(baseline, dict):
        for field in ("alignment", "artifact"):
            if current.get(field) != baseline.get(field):
                reasons.append(f"{field} differs")
    return reasons
