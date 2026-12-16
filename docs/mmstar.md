# MMStar with EvalScope

MMStar evaluates image-and-text inputs. vLLM serves the checkpoint through the OpenAI-compatible Chat Completions API; EvalScope prepares the validation split, sends the images and scores responses. The middleware selects the checkpoint, probes the image endpoint and records the result.

1. Copy the [example](../examples/mmstar). In `system.yaml`, set the inference executable, hardware, model root and a Python environment with EvalScope. The example uses CUDA; use the hardware and runtime profiles for your machine.
2. Replace the illustrative model references with directories you actually have. The selected model needs a vision encoder, any required projector, its processor files, and a backend that supports that architecture and weight format. Allow enough context for the image, prompt and response.
3. From the project root, validate the selection and run:

```bash
./eval-manager validate --system-config examples/mmstar/system.yaml --evaluation-config examples/mmstar/evaluation.yaml
./eval-manager evaluate --system-config examples/mmstar/system.yaml --evaluation-config examples/mmstar/evaluation.yaml --smoke
./eval-manager evaluate --system-config examples/mmstar/system.yaml --evaluation-config examples/mmstar/evaluation.yaml
```

For a native multimodal checkpoint, specify its catalog ID directly. To reuse an original ID while selecting a separate visual checkpoint, opt in with `select_artifact_by_modality: true` and map `image_text` to that checkpoint's catalog ID. This selects an existing artifact; it never converts or downloads weights. Set `language_model_only: false` in the evaluation when a backend profile or model default was intended for text-only tasks.

Use EvalScope 1.10.0 in the selected evaluator environment. Declare `evaluator.parameters.mmstar_answer_protocol` and a positive integer `max_tokens` for every MMStar run. They are part of the bound task identity. The serving context length must exceed the budget; for attached and external services, an endpoint profile alone does not prove capacity. Size the context to also fit the largest image plus prompt. No budget is silently supplied or increased.

The image probe checks that the service accepts an image, not that the largest evaluation input fits. For a new checkpoint or processor configuration, check the input token usage of a representative large MMStar image-and-text request on the actual service. Leave room for the chat template and visual tokens as well as the configured output budget; an HTTP success on a short smoke case alone does not establish this.

Before publishing a new score, every prediction must report input tokens, and `input_tokens + max_tokens` must fit the serving context even when that prediction stopped early. A validly recorded stop without an answer still counts in the denominator. The result records the effective serving context, its source, and the largest measured input token count.

- [Thinking](../examples/mmstar/evaluation.yaml) uses the native EvalScope step-by-step prompt and a 32768-token budget. The final visible line must be `ANSWER: A` (or B, C, D; brackets around the letter are accepted).
- [Direct](../examples/mmstar/evaluation-direct.yaml) uses EvalScope 1.10.0 with the stock `evalscope` CLI in the selected Python environment. Only that invocation's MMStar prompt changes: it asks for exactly one line, `ANSWER: A` (or B, C, D). A bare option letter is also accepted. This changes the prompt, not model-side thinking, and still counts all generated tokens toward the declared budget.

For a full result, the MMStar preset checks the validation split (six categories of 250), image-bearing predictions and matching reviews. Canonical accuracy keeps every validly recorded sample in its denominator. A budget stop without a legitimate final answer scores zero, even if EvalScope's native fallback found the correct letter. Invalid answers on ordinary stops also score zero. Canonical metadata reports normal and budget stops, no-answer counts, and answer coverage; native reports and sample files remain intact. A request error, context overflow, unknown finish, or missing/inconsistent evidence invalidates the result. A smoke run is for integration, not a benchmark score. Older archived results are not retroactively validated.

Manual Qwen conversions store vision and MTP (multi-token prediction) retention separately in `DERIVATION.json`. A missing field in a legacy artifact is unknown. A preserved vision parameter set still requires a working image processor and service.

If the controller reports `system timezone is unavailable`, check that the Python running `eval-manager` can load the configured IANA timezone. In a container that ships a separate zoneinfo directory, set `PYTHONTZPATH` to that directory's absolute path for the job (`PYTHONTZPATH="$zoneinfo_dir" ./eval-manager ...`). Keep the timezone in `system.yaml` unchanged so run timestamps remain comparable.

## Inspecting an interrupted full run

Use the frozen single-run plan, the original MMStar validation Arrow stream and a Python environment with the controller dependencies and PyArrow. The diagnostic reads a managed EvalScope 1.10.0 run that failed during evaluation and finished cleanup. An unfinished run yields a provisional snapshot with a missing-terminal blocker.

```bash
python -B scripts/check_mmstar_resume.py "$run_dir" --plan "$execution_plan" --val-arrow "$val_arrow"
```

The JSON lists global indices for matched pairs and records found on only one side. Each match checks the subset-local position, dataset identity, prompt, image bytes, reference answer, model output and token budget. The command leaves the archive untouched and never starts a service or writes a cache. It reports `can_resume: false` and exits nonzero because the archived model path and configuration cannot establish the identity of the loaded weights. A diagnostic count cannot serve as a published score.

## 中文速查

使用已有的完整图文权重时，直接配置它的模型 ID。如果同一模型有文本版和保留视觉的派生版，可以在模型目录声明 `metadata.artifacts_by_modality.image_text`，并在本次评测为该模型启用 `select_artifact_by_modality`。先替换示例中的路径，再运行上面的命令。纯语言派生不能用于 MMStar；MTP 是否保留与能否接收图片是两件事。验收看全量样本、图片和评分记录，不只看有没有总分。

全量评测中断后，上面的只读命令可核对已配对的全局题号和缺失记录。旧档无法证明实际加载的权重仍与当前文件一致，命令以非零状态退出，不会启动服务或复用缓存。
