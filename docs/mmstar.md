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

The image probe sends the same inline PNG twice. The second question is longer and must increase `usage.prompt_tokens`. If this check fails, inspect the text field consumed by the chat template and the service's token accounting. This detects a dropped question without requiring a particular model answer. It cannot prove that every input was rendered correctly. For a new checkpoint or processor configuration, check the input token usage of a representative large MMStar image-and-text request on the actual service. Leave room for the chat template and visual tokens as well as the configured output budget; an HTTP success on a short smoke case alone does not establish this.

Before publishing a new score, every prediction must report input tokens, and `input_tokens + max_tokens` must fit the serving context even when that prediction stopped early. A validly recorded stop without an answer still counts in the denominator. The result records the effective serving context, its source, and the largest measured input token count.

### Standard comparisons

Set `mmstar_standard: unified` under evaluator parameters for version 3. Choose the profile once from the checkpoint's native template and keep it fixed across platforms. Verify template behavior before choosing a profile. For a switchable template set `thinking_mode: enabled` or `disabled` explicitly to match the profile.

- [Thinking](../examples/mmstar/evaluation.yaml) uses the native step-by-step prompt, 32768 output tokens and 40960 context tokens.
- [Direct](../examples/mmstar/evaluation-direct.yaml) asks for one answer line, with 16384 output tokens and 24576 context tokens.

These context sizes are minimums. Increase the context for all platforms of a release if the largest measured image and prompt need more than 8192 tokens. Keep the output budget unchanged.

Both profiles accept a final line such as `ANSWER: A` or `ANSWER: [A]`, or a bare option as the entire visible reply. Unclosed reasoning invalidates the answer. Require all 1500 predictions, at least 95% parseable answers and at most 1% budget stops. Verify successful requests and actual sampling settings in the request audit before acceptance. Record mean output tokens and run duration separately. For a checkpoint with a different native capacity, use `mmstar_standard: native` with its own fixed budget and compare only within that profile.

Run `python scripts/rescore_mmstar.py RUN` to check the original scores and compute a separate unified score from preserved predictions. This cannot change the generation mode or recover truncated outputs. Add `--baseline REFERENCE_RUN` for two matching full version 3 runs. Check `comparison.passed`. Both unified and EvalScope native correct counts must be within 5% of their respective nonzero reference counts.

### Model-recommended sampling

Use [evaluation-recommended.yaml](../examples/mmstar/evaluation-recommended.yaml) for an independent MMStar comparison with EvalScope 1.10.0. The example uses the [Qwen3.5-9B general thinking settings](https://huggingface.co/Qwen/Qwen3.5-9B#best-practices). Check that the model card applies to the selected checkpoint and task. Supply a source link or revision and all six sampling values in the selected model's `recommended_sampling` block, inline or in the model catalog. The controller does not fetch the card or infer settings from a model name.

Set `mmstar_standard: recommended` in the evaluation. Choose an explicit experiment seed (42 in the example). Keep sampling values out of evaluator and system overrides. Each model gets its own settings. Omitting `execution_mode` preserves the original single-request behavior for recommended sampling. Group models by template switch in separate evaluations. Use `enabled` with `thinking` and 32768 output tokens, or `disabled` with `direct` and 16384. These budgets and the quality checks above remain fixed by the benchmark.

```bash
./eval-manager plan --system-config examples/mmstar/system.yaml --evaluation-config examples/mmstar/evaluation-recommended.yaml --smoke
./eval-manager evaluate --system-config examples/mmstar/system.yaml --evaluation-config examples/mmstar/evaluation-recommended.yaml --smoke
python scripts/rescore_mmstar.py RUN
```

EvalScope 1.10.0 counts the initial call in `max_retries`. Use 1 for a single attempt. Inspect `requests_match` and `quality_gate.passed` before a full run. The request audit checks the serialized sampling values, seed, output budget and template switch. Full acceptance also checks the model declaration and recorded execution. Compare runs only within the same mode, source and settings. Keep unified results separate.

### Controlling template thinking

For legacy configurations without `mmstar_standard`, omitting `thinking_mode` or selecting `default` preserves the original request and protocol. The legacy `required` check rejects templates known to force thinking off. Use `enabled` or `disabled` to send an explicit boolean via `chat_template_kwargs.enable_thinking` with the stock EvalScope CLI. A backend requiring thinking conflicts with `disabled`.

Before evaluation, the service must report different prompt token counts for the same image and question with opposite switch values. This conservative check rejects equal-length renderings too. The request audit checks the serialized switch on every call. Check `MMSTAR_REQUEST_AUDIT` in the evaluation log, then inspect `metadata.mmstar_answer_protocol.protocol`, `metadata.parse_audit` and `metadata.quality_gate.passed` in the result. The standard thresholds require every six-sample smoke answer to parse and no budget stops. They flag quality separately from execution success. Use the same explicit mode and budget for the baseline and all comparison runs.

For a full result, the MMStar preset checks the validation split (six categories of 250), image-bearing predictions and matching reviews. Canonical accuracy keeps every validly recorded sample in its denominator. A budget stop without a legitimate final answer scores zero, even if EvalScope's native fallback found the correct letter. Invalid answers on ordinary stops also score zero. Canonical metadata reports normal and budget stops, no-answer counts, and answer coverage; native reports and sample files remain intact. A request error, context overflow, unknown finish, or missing/inconsistent evidence invalidates the result. A smoke run is for integration, not a benchmark score. Older archived results are not retroactively validated.

Manual Qwen conversions store vision and MTP (multi-token prediction) retention separately in `DERIVATION.json`. A missing field in a legacy artifact is unknown. A preserved vision parameter set still requires a working image processor and service.

If the controller reports `system timezone is unavailable`, check that the Python running `eval-manager` can load the configured IANA timezone. In a container that ships a separate zoneinfo directory, set `PYTHONTZPATH` to that directory's absolute path for the job (`PYTHONTZPATH="$zoneinfo_dir" ./eval-manager ...`). Keep the timezone in `system.yaml` unchanged so run timestamps remain comparable.

## Inspecting an interrupted full run

Use the frozen single-run plan, the original MMStar validation Arrow stream and a Python environment with the controller dependencies and PyArrow. The diagnostic reads a managed EvalScope 1.10.0 run that failed during evaluation and finished cleanup. An unfinished run yields a provisional snapshot with a missing-terminal blocker.

```bash
python -B scripts/check_mmstar_resume.py "$run_dir" --plan "$execution_plan" --val-arrow "$val_arrow"
```

The JSON lists global indices for matched pairs and records found on only one side. Each match checks the subset-local position, dataset identity, prompt, image bytes, reference answer, model output and token budget. The command leaves the archive untouched and never starts a service or writes a cache. It reports `can_resume: false` and exits nonzero because the archived model path and configuration cannot establish the identity of the loaded weights. A diagnostic count cannot serve as a published score.

`budget_stops` includes all validated predictions with a budget stop,
including those still awaiting a review. Each entry records the sample index,
the original repetition flag and any long exact suffix in character units.
For structured messages, the start offset is relative to the block with the
longest qualifying suffix. No generated text or image is included.

## Choosing request concurrency

Each request contains one image and question. EvalScope can send several requests at once. The top-level `execution.mode` controls scheduling between runs. The separate `evaluator.parameters.execution_mode` controls workers within one MMStar v3 run. It works with `unified`, `native` and `recommended` sampling. Keep the prompt, seed, output budget and sampling values fixed while choosing concurrency.

| Execution mode | Worker count | Use |
| --- | --- | --- |
| `diagnostic` | 1. Omit `eval_batch_size` or set it to 1. | Reproduce a failure |
| `standard` | Specify a positive integer `eval_batch_size`. A lower advertised service limit fails the run before evaluation. | Compare full runs at the same fixed concurrency |
| `throughput` | Smaller of `eval_batch_size` (default 16) and the required service recommendation | Explore throughput within configured limits |

For example, merge the following fields into the corresponding sections of [the recommended example](../examples/mmstar/evaluation-recommended.yaml) after validating four workers on the selected hardware.

```yaml
backend:
  parameters:
    max_num_seqs: 4
    num_concurrent: 4
evaluator:
  parameters:
    execution_mode: standard
    eval_batch_size: 4
```

Managed vLLM advertises the lower of `max_num_seqs` and `num_concurrent`. These are configured ceilings. Check KV cache capacity, memory and observed scheduling independently. Without an execution mode the recommended profile stays at one worker. Other profiles retain their existing default of eight workers, capped by the service recommendation when available.

In `throughput` mode the MMStar wrapper starts with one active chat request.
A full window of successful HTTP responses opens the next level at 4, 8, 16,
then the effective worker ceiling, skipping any levels above that ceiling.
A transport error or non-2xx response lowers the window one level. In-flight
requests drain normally. Sync and async clients share the same budget.
`MMSTAR_CONCURRENCY` lines record limit changes separately from the request
audit. These signals measure transport pressure only. They do not establish
answer quality or available KV cache. Standard and diagnostic runs keep their
fixed worker counts.

Start with the same limited sample IDs at 1, 2, 4, 8 and 16 workers, increasing only while capacity, request audits and quality checks pass. Use enough questions to occupy the pool. Inspect both scores, parse rate, budget stops, repetition and memory before selecting a fixed size. Compare `execution_statistics.samples_per_hour` in the offline rescore report. It uses evaluator time, excludes service startup and requires a verified request audit. The report distinguishes the requested size, advertised limit, effective pool and observed peak. A small run may use fewer workers than configured.

Diagnostic, throughput and limited runs stay outside formal summaries. Keep the same execution mode and effective worker count for formal comparisons. Existing results without a mode remain a separate group.

## Diagnosing differences between runs

For the default MMStar CLI, look for `MMSTAR_REQUEST_AUDIT` in the evaluation log. Each profile counts HTTP attempts with the same observed numeric sampling parameters after SDK serialization. Retries count separately. `peak_client_inflight` measures overlapping client calls. Server scheduling and batch composition require separate backend evidence. Check `http_attempts` and `unreadable` before drawing conclusions. A custom evaluator executable may bypass this instrumentation. The audit omits prompts, images, credentials, headers and URLs.

Result metadata and the offline rescore report include `response_audit`. Compare the canonical answer distribution against the targets and inspect repeated suffixes, native-only hits on unparseable responses, and `stop_at_limit_count`. A stop exactly at the limit can be a legitimate EOS. Verify the last generated token and EOS settings before classifying it as truncation. These are diagnostics and leave both scoring rules unchanged.

`periodic_tail_at_limit` inspects only completions stopped by the output budget.
It counts a completion once if any text or reasoning block ends in at least
512 Unicode characters spanning three or more exact cycles. The longest
qualifying suffix per completion contributes to `periodic_chars` and
`max_period_chars`. The period has no upper bound. The existing
`repeated_tail_count` checks three copies of an 8–2,048 character suffix
on every completion. `outside_repeated_tail_count` counts additional hits
missed by that check. Neither rule detects paraphrased repetition.
For token-level diagnosis, pass the original token IDs to
`model_evaluation.sdk.repetition.periodic_tail`. Its zero-based start,
period and length use the same units as its input.

## 中文速查

使用已有的完整图文权重时，直接配置它的模型 ID。如果同一模型有文本版和保留视觉的派生版，可以在模型目录声明 `metadata.artifacts_by_modality.image_text`，并在本次评测为该模型启用 `select_artifact_by_modality`。先替换示例中的路径，再运行上面的命令。纯语言派生不能用于 MMStar；MTP 是否保留与能否接收图片是两件事。验收看全量样本、图片和评分记录，不只看有没有总分。

同一图片配两种长度的问题做预检。若输入词元数未增加，先排查模板是否丢失题干以及服务的用量统计。有效并发取请求批量和服务声明上限中的较小值。默认入口在评估日志记录 `MMSTAR_REQUEST_AUDIT`，其中客户端峰值不能直接当成服务端批次。离线复算的 `response_audit` 只提供诊断，不改变两套评分。

全量评测中断后，上面的只读命令可核对已配对的全局题号和缺失记录。旧档无法证明实际加载的权重仍与当前文件一致，命令以非零状态退出，不会启动服务或复用缓存。

### Interpreting a baseline check

The two numeric checks feed `comparison.within_tolerance`. Formal acceptance
also requires `comparison.quality_passed` and `comparison.comparable`. An
unknown model revision, missing dataset snapshot, unresolved backend options
or different experiment or artifact records will keep `comparison.passed`
false. Inspect `comparison.comparison_blockers` before rerunning. A missing
version cannot be recovered by relabeling an old result. Use the same
[task protocol](task-matching.md) for both runs and verify the deployed inputs.
