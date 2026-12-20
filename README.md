# Model Evaluation Middleware

[简体中文](docs/README.zh-CN.md)

A portable glue layer for model evaluation across hardware, inference engines,
models, datasets, and evaluation frameworks. It turns machine-specific runtime
details and reusable evaluation intent into one planned execution path and one
consistent result product.

![Model Evaluation Middleware architecture](docs/assets/architecture.svg)

## Start here

| Goal | Documentation |
|---|---|
| Install the project and finish a first real run | [Installation and first evaluation](docs/installation.md) |
| Understand System, Model, and Evaluation files | [Configuration overview](docs/configuration.md) |
| Match tasks and isolate diagnostics | [Task matching](docs/task-matching.md) |
| Plan across machines | [Campaigns](docs/campaign.md) |
| Run image captioning | [COCO Caption](docs/coco-caption.md) |
| Find a command | [CLI reference](docs/cli-reference.md) |
| Run local or scheduler-exported matrices | [Matrix execution lifecycle](docs/matrix-execution.md) |
| List, validate, or migrate a configuration catalog | [Configuration management](docs/configuration/management.md) |
| Configure hardware, inference, evaluation, or datasets | [Components and integrations](docs/components/index.md) |
| Register text, quantized, multimodal, or derived models | [Model guide](docs/models/index.md) |
| Inspect built-in support and validation status | [Compatibility matrix](docs/compatibility.md) |
| Consume JSON, Python, TXT, or SVG results | [Result product protocol](docs/result-product.md) |
| Add an external or built-in Adapter | [Adapter guide](docs/adapters/index.md) |

## Quickstart: Mock demo

From the source checkout on Linux with procfs mounted, run the Mock demo.
It exercises the configuration, planning, process, and result pipeline on CPU
without model files or an accelerator.

```bash
python -m pip install -r requirements.txt
./eval-manager demo --render-summary
```

The JSON report gives the actual `report.run_dir` and the `contract_ok=1`
middleware execution check.

## Integration snapshot

The project is extended by adding named Adapters. This summary shows the current
built-in surface; `…` indicates that more integrations can be added without
changing Core.

| Layer | Built-in integrations |
|---|---|
| Hardware | CPU · NVIDIA GPU · Cambricon MLU · MetaX GPU · Moore Threads S5000 · AMD GPU · Ascend NPU · … |
| Runtime | CPU · CUDA · Neuware · MACA · MUSA · ROCm · CANN · … |
| Inference Backend | vLLM · Transformers · model-family native service · OpenAI-compatible service · Ollama · llama.cpp · Reference Backend · … |
| Evaluator | lm-evaluation-harness · EvalScope · Reference Evaluator · … |
| Dataset / Binding | BBH local · MMStar (image + text, EvalScope) · local files · virtual dataset · … |
| Model material | Hugging Face/local Safetensors · BF16/FP16 · quantized checkpoints · text/VL · derived artifacts · … |

For multimodal evaluation, see [Run MMStar](docs/mmstar.md) for the model,
service, and evaluator settings.

Built-in means the Adapter and its contract are present. It does not by itself
mean that every combination has completed real-machine validation. The
[compatibility matrix](docs/compatibility.md) separates full E2E, smoke E2E,
and contract-tested support.

## What the middleware provides

| Capability | Product behavior |
|---|---|
| Portable configuration | Separates machine-owned System settings from reusable Model and Evaluation intent |
| Validation and planning | Resolves effective configuration, checks compatibility, and previews resources |
| Adapter orchestration | Connects devices, runtimes, environments, Backends, Datasets, Bindings, and Evaluators |
| Managed execution | Starts or attaches to services, evaluates, records, and cleans up owned processes |
| Consistent results | Publishes normalized metrics, native output, samples, effective config, versions, and logs |
| Reproduction support | Records the inputs and observable runtime context needed to reconstruct a run |

The middleware coordinates existing inference and evaluation systems; their
model loading, request semantics, benchmark definitions, and metric algorithms
remain authoritative. The project records reproducible experiments but does not
turn them into tamper-proof evidence.

## Validation coverage

| Level | Current exercised path |
|---|---|
| Full real-machine E2E | NVIDIA A100/CUDA, Cambricon MLU/Neuware, MetaX C500/MACA, Moore Threads S5000/MUSA, and Ascend 910B/CANN with the recorded vLLM platform stack + lm-eval + full BBH |
| Real-machine smoke E2E | NVIDIA A100/CUDA with an existing vLLM OpenAI-compatible service + EvalScope + GSM8K |
| Mock E2E | CPU + Reference Backend/Evaluator + virtual Dataset |
| Contract-tested | Transformers, TinyLLaVA family service, AMD/ROCm, Ollama, llama.cpp, generic OpenAI, and other built-ins |

Full environment records and commands are available for
[NVIDIA A100](docs/validation/nvidia-a100.md),
[Cambricon MLU](docs/validation/cambricon-mlu.md),
[MetaX C500](docs/validation/metax-c500.md),
[Moore Threads S5000](docs/validation/s5000.md), and
[Ascend 910B](docs/validation/ascend-910b.md).
These records describe validated text BBH integration paths, their software
environments, and model-format limitations.
[Portable S5000/910B examples](examples/hardware/README.md) reuse one Model/Evaluation
across two System configurations.

## Beginner path: one managed evaluation

Install the Controller, then let the guided initializer create the three user
configuration files:

```bash
python -m pip install -e .
eval-manager init my-evaluation --guided
cd my-evaluation
```

The prompts show the selected hardware template's validation level, ask for
explicit device IDs, and state that the generated vLLM + lm-eval template uses
the Controller's current Python environment until System is edited. After the
paths point to installed frameworks and a local model, the beginner command owns
the complete run workflow:

```bash
# First verify the connection with one sample per task.
eval-manager evaluate --smoke

# Then run the complete configured evaluation.
eval-manager evaluate
```

`evaluate` performs validation, environment and compatibility checks, plan and
resource preview, managed inference startup or attachment, evaluation, result
publication, owned-process cleanup, and TXT/SVG summary generation. If optional
TXT/SVG projection fails after a successful Result Product is published, the
command reports a warning without changing the evaluation outcome. If preflight
fails, it explains the blocking layer and does not start the inference service.

The [installation guide](docs/installation.md) explains each prompt and the
equivalent non-interactive configuration. Advanced users can continue to use
`check`, `plan`, `run`, `run-plan`, and Matrix commands independently.

## Three user configuration types

| File | Describes | Reusable scope |
|---|---|---|
| System | Hardware, Runtime, environments, Backend/Evaluator profiles, model root, cache, and results paths | One machine or deployment |
| Model | Model identity, source, architecture, format, quantization, context, and Backend loading parameters | Across machines |
| Evaluation | Selected models, benchmarks, profiles, seeds, limits, and one-run overrides | Across compatible machines |

```text
config/
├── systems/                 # Machine profiles
├── models/                  # Model catalog; may be grouped by provider/family
├── evaluations/             # Benchmark and one-off selections
├── system.yaml              # Generic init template
└── evaluation.yaml          # Generic init template
```

A System may register multiple named Backend and Evaluator environments. Every
Evaluation explicitly selects both profiles for one run; unused environments
remain inert. System hardware profiles expose device pools, while an Evaluation
may request a different device count for each model in a mixed-size batch.
See [configuration precedence](docs/configuration.md#selection-and-precedence).

## Common workflow

```bash
# Explain configuration or resource failures without starting the service
./eval-manager explain --system-config config/system.yaml --evaluation-config config/evaluation.yaml --smoke

# Preview and save the resolved execution plan
./eval-manager plan --system-config config/system.yaml --evaluation-config config/evaluation.yaml --smoke \
  -o /tmp/plan.json

# Execute and save optional TXT/SVG projections
./eval-manager run --system-config config/system.yaml --evaluation-config config/evaluation.yaml --smoke \
  --render-summary

# Set run_dir to the actual directory reported by the run.
run_dir="results/<platform>/<original-model>/<run-id>"
./eval-manager result-check "$run_dir"
./eval-manager inspect "$run_dir"
```

`--smoke` temporarily limits the selected Evaluation to one sample per task; it
does not modify YAML and must not be reported as a full benchmark. Omit it for
the full run. `check` combines validation, Doctor, plan preview, and read-only
resource checks. `validate`, `doctor`, `plan`, and `explain` remain available
separately.

Manage a growing configuration catalog without starting a Backend:

```bash
eval-manager config list
eval-manager config check
eval-manager config show evaluation full_bbh
eval-manager config migrate                    # dry-run
```

For large matrices, export child plans for Slurm, Kubernetes, Ray, or an
internal scheduler. Matrix execution is serial on a single host. To overlap
individual plans on that host, see [local parallel runs](docs/cli-reference.md#plan-and-execute).
The Matrix export bundle manifest and shards use Schema
1.2; each scheduler job uses Schema 1.1. Jobs contain no physical device IDs,
incompatible execution stacks stay separate, and `resource_balanced` balances
each compatibility group only by declared accelerator count:

```bash
eval-manager matrix-export /tmp/matrix-plan.json \
  -o /tmp/matrix-jobs --shards 8 --strategy resource_balanced
```

## Result product

Successful runs use the following default name:

```text
<platform>_<model-id>_<backend>_<benchmark-id>_YYMMDD-HHMM
```

```text
results/<platform>/<original-model>/<run-id>/
├── result.json
├── metrics.json
├── performance.json          # Evaluator time and exact token usage when available
├── terminal.json
├── raw/
├── samples/
├── config/
├── logs/
├── result-summary.txt       # Optional projection
└── result-summary.svg       # Optional projection
```

Failed runs add `failure.json`. Each public JSON document has an independent
Schema and is checked together with cross-file consistency rules.
`performance.json` measures only the Evaluator subprocess. Its
`tokens_per_second` is total endpoint-reported tokens divided by that duration,
not raw model decode speed; unavailable exact token counters remain `null`.
The [synthetic result example](examples/result_example/) includes the complete
result directory and the summary shown below.

![Synthetic CPU result summary](examples/result_example/cpu_example-model_reference_example-benchmark_260101-1200/result-summary.svg)

Python consumers can use the same product boundary:

```python
from model_evaluation.results import load_run

run = load_run("results/<platform>/<original-model>/<run-id>")
summary = run.metrics.summary()
tasks = run.metrics.tasks()
runtime = run.runtime()
performance = run.performance()
artifacts = run.artifacts()
```

## Adapter extension

Seven Adapter kinds cover Device, Runtime, Environment, Backend, Dataset,
Binding, and Evaluator. Built-ins, development roots, and installed Python
entry points use the same versioned JSON-over-stdio contract.

Start with the [Adapter inventory](docs/adapters/index.md), then follow
[Adding an Adapter](docs/adapters/adding-an-adapter.md). The complete protocol
is defined in [Architecture and Adapter protocol](ARCHITECTURE_AND_ADAPTER_PROTOCOL.md).

## Repository layout

```text
model-evaluation-middleware/
├── model_evaluation/        # Installable package: Core, SDK, Schemas, Adapters
├── config/                  # User System, Model, and Evaluation files
├── docs/                    # Layered user, integration, and validation guides
├── examples/result_example/ # Synthetic final-result example
├── tests/                   # Unit, integration, and static-boundary tests
├── scripts/                 # Release and result-view automation
├── tools/                   # Standalone manual inspection/conversion tools
└── eval-manager             # Source-tree entry point
```

## Documentation map

- [Documentation index](docs/index.md)
- [Installation and first evaluation](docs/installation.md)
- [Configuration overview](docs/configuration.md)
- [CLI reference](docs/cli-reference.md)
- [Matrix execution lifecycle](docs/matrix-execution.md)
- [Components and integrations](docs/components/index.md)
- [Model guide](docs/models/index.md)
- [Adapter guide](docs/adapters/index.md)
- [Result product protocol](docs/result-product.md)
- [Compatibility matrix](docs/compatibility.md)
- [Contributing](CONTRIBUTING.md), [security](SECURITY.md), and
  [changelog](CHANGELOG.md)
