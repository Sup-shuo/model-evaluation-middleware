# Configuration overview

Users maintain three configuration types. Keeping them separate is what makes
an evaluation portable between machines without mixing hardware paths into the
model identity or benchmark intent.

| Configuration | Owns | Detailed guide |
|---|---|---|
| System | Hardware, Runtime, environments, Backend/Evaluator profiles, model root, cache, result paths | [System configuration](configuration/system.md) |
| Model | Model identity, source, architecture, format, quantization, context, and Backend loading parameters | [Model configuration](configuration/model.md) |
| Evaluation | Models, benchmarks, selected profiles, seeds, limits, and one-run overrides | [Evaluation configuration](configuration/evaluation.md) |

The Controller resolves these user documents into internal canonical Specs.
Files under `model_evaluation/presets/` are packaged implementation data and
are not user configuration.

## Recommended layout

```text
config/
├── systems/
│   ├── nvidia.yaml
│   └── mlu.yaml
├── models/
│   ├── README.md
│   └── qwen/
│       └── qwen35_08b_base.yaml
├── evaluations/
│   └── bbh.yaml             # Reused for smoke and full runs
├── system.yaml
└── evaluation.yaml
```

System and Evaluation may be supplied as a file path or as an ID resolved
recursively below `config/systems/` and `config/evaluations/`; for example,
`--evaluation-config teams/bbh` resolves
`config/evaluations/teams/bbh.yaml`. Model files are discovered recursively
below `config/models/`; their directories organize the catalog but do not
create namespaces. Evaluations always select a model by its globally unique
`id`, not by file path.

Use `eval-manager config list`, `config show`, `config check`, and the
dry-run-first `config migrate` workflow for catalog maintenance. See
[Configuration management](configuration/management.md).

## Selection and precedence

Evaluation must explicitly select `backend.profile` and `evaluator.profile`.
System registers the available implementations and environments but does not
silently choose either framework. Hardware may be selected through
`evaluation.profiles.hardware`; otherwise the System hardware default, or its
only registered hardware profile, is used. Only selected profiles and their
referenced environments enter the plan.

The compiler resolves each field by scope. For parameter and environment
conflicts, later entries take precedence:

| Scope | From lowest to highest precedence |
|---|---|
| Backend parameters | Adapter defaults → System `profiles.backend.<profile>.parameters` → Evaluation `backend.parameters` → selected Model `backends.<adapter>` → Evaluation `models[].overrides.backend` |
| Evaluator parameters | Evaluator preset → System `profiles.evaluator.<profile>.parameters` → Evaluation `evaluator.parameters` |
| Backend or Evaluator environment | System profile `environment` → Evaluation `environments.<role>` → Model `environments.<role>` → Evaluation `models[].overrides.environments.<role>` |
| Device selection (managed Backend) | System `profiles.hardware.<profile>.devices` exposes the pool → Evaluation `resources.devices` can subset or reorder it → Evaluation `models[].resources.device_count` takes the first N devices from that selection. [Memory-aware placement](configuration/evaluation.md#memory-aware-placement) can select one device or a compatible pair |

Use `backend.parameters` for settings shared by the run; they do not replace an
explicit Model loading requirement. If a specific Model needs to depart from
that requirement for this run, put the setting in `models[].overrides.backend`
instead of repeating it at both levels. Identity-changing fields such as model
source, architecture, format, or quantization require a new Model ID.

The CLI resolves configuration in this order:

1. `--system-config` / `--evaluation-config`;
2. `MODEL_EVAL_SYSTEM_CONFIG` / `MODEL_EVAL_EVALUATION_CONFIG`;
3. `config/system.yaml` / `config/evaluation.yaml`.

## Ownership rules

- Put the exposed device pool, Runtime roots, executable paths, environments,
  ports, concurrency, and capacity policy in System.
- Put source, tokenizer, architecture, format, quantization, context, and
  stable Backend-specific loading requirements in Model.
- Put Backend/Evaluator selection, benchmark choice, seeds, temporary limits,
  per-model device counts, and temporary parameter overrides in Evaluation.
- Put Dataset-to-framework behavior in Dataset/Binding Adapters and benchmark
  presets, not in machine profiles.

For example, Model `context_length` declares the checkpoint's context capacity;
vLLM `max_model_len` sets the context limit of the served instance. The
[MMStar examples](mmstar.md) set the service limit in `backend.parameters` and
the answer protocol and generation budget (`max_tokens`) in
`evaluator.parameters`. They inherit vLLM's `language_model_only: false`
default and select the vision-capable checkpoint separately through the Model
catalog.

Use `eval-manager plan --check-inputs` when freezing a managed vLLM plan for
dispatch. The check reads the resolved model and tokenizer inputs and, for
image-text workloads, the image processor configuration. It reads every indexed
safetensors shard header, checks the mapped tensor keys and expected file length,
and samples the payload tail without loading weights. The run entry points
repeat the check before acquiring resource leases. The effective vLLM memory
fraction must be in `(0, 1]`. Image-text workloads require
`language_model_only: false` and a nonzero image allowance. A text workload can
still set `language_model_only: true`.

## Environment isolation

A Backend and an Evaluator may use different Conda/venv environments. One
System can register any practical number of named environments and evaluator
profiles. See [Environment isolation](configuration/environments.md).

## Dataset and cache boundary

`paths.cache` declares the materialization root. Dataset and Evaluator Adapters
own their internal cache layout and offline variables. A typical BBH chain is:

```text
BenchmarkSpec(bbh)
  -> DatasetProvider(bbh_local)
  -> FrameworkBinding(lm_eval.bbh)
  -> Evaluator(lm_eval)
```

The default `basic` integrity policy checks the files required to run. A
Dataset Adapter may expose a stronger `strict` policy. Core does not require
all model and dataset assets to be registered as cryptographic evidence.

## Validate before running

```bash
eval-manager check \
  --system-config nvidia \
  --evaluation-config teams/bbh --smoke

eval-manager explain \
  --system-config nvidia \
  --evaluation-config teams/bbh --smoke
```

`--smoke` is a transient CLI mode: it freezes one sample per task into the
resolved execution plan without changing the Evaluation file. Omit the flag for
a full benchmark. `check` combines Schema validation, Doctor, plan preview, and
read-only resource checks. `explain` presents the effective compatibility and
resource decision without starting a model service.

## Related guides

- [Installation and first evaluation](installation.md)
- [Model catalog examples](models/index.md)
- [Configuration management](configuration/management.md)
- [Components and integrations](components/index.md)
- [Compatibility and validation status](compatibility.md)
- [Result product protocol](result-product.md)
