# NVIDIA A100 integration guide

## Environment

- GPU: NVIDIA A100-SXM4-40GB
- GPU allocation: one GPU for single-device inference or two for tensor parallelism
- Driver: 550.90.07
- Backend: vLLM 0.25.1, OpenAI-compatible Completions API
- Evaluator: lm-evaluation-harness 0.4.13.dev0
- Harness revision: `f4d4b3de3ee6741a7151a9fe74945ee515262f4c`
- Transformers: 5.14.1
- Dataset: local BBH, 3-shot, 24 tasks, 5,761 effective examples

## Managed vLLM with lm-evaluation-harness

Configure separate Backend and Evaluator Python environments. Select the GPU
allocation in the System configuration and set tensor parallelism for the
managed Backend. The `local-completions` integration requires prompt logprobs
and echo support. The result directory contains task metrics, raw output and
optional sample records. The controller cleans up the managed service after
evaluation.

## EvalScope existing-service smoke

Point the Backend configuration at an existing vLLM 0.25.1 OpenAI-compatible
Chat service. Configure EvalScope 1.10.0 in a dedicated Conda environment, select
the GSM8K test split and set zero-shot evaluation. Use `--smoke` to limit the
example to one sample and `--render-summary` to produce TXT and SVG summaries.
Check that the result maps EvalScope's `mean_acc` to `accuracy`. The controller
leaves the external service running.

```bash
eval-manager check --system-config <nvidia-system> --evaluation-config <evalscope-gsm8k> --smoke
eval-manager run --system-config <nvidia-system> --evaluation-config <evalscope-gsm8k> --smoke --render-summary
eval-manager result-check "results/<platform>/<original-model>/<run-id>"
```

## Reproduction shape

```bash
eval-manager validate --system-config <nvidia-system> --evaluation-config <full-bbh>
eval-manager doctor   --system-config <nvidia-system> --evaluation-config <full-bbh>
eval-manager run      --system-config <nvidia-system> --evaluation-config <full-bbh>
eval-manager inspect  "results/<platform>/<original-model>/<run-id>"
```

Provide local paths and any required credentials through your configuration.
