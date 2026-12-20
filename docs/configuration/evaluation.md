# Evaluation configuration

An Evaluation file selects reusable Model and benchmark identities and records
the temporary choices for one experiment.

```yaml
schema_version: "1.3"

models:
  - id: example-text-model
    resources:
      device_count: 1

benchmarks:
  - bbh

backend:
  profile: vllm
  parameters:
    seed: 1234
    pythonhashseed: 1234

evaluator:
  profile: lm_eval
  parameters:
    batch_size: 1
    random_seed: 0
    numpy_random_seed: 1234
    torch_random_seed: 1234
    fewshot_random_seed: 1234
    request_seed: 1234
    pythonhashseed: 1234

offline: true

execution:
  mode: serial
  continue_on_error: false
```

## Select profiles for one run

Every Evaluation explicitly selects one registered inference Backend and one
Evaluator. This keeps the execution intent visible in the file instead of
silently inheriting framework choices from System:

```yaml
backend:
  profile: vllm

evaluator:
  profile: evalscope
```

System remains the machine inventory: it defines what those profile names mean
and which environments they use. An optional `profiles.hardware` selects a
hardware profile when the System registers more than one.

## Device pool and per-model count

`profiles.hardware.<name>.devices` in System is the physical device pool
exposed to this middleware. Evaluation can request a different count and
vLLM parallelism for each model. For example, in System:

```yaml
profiles:
  hardware:
    nvidia:
      type: nvidia
      runtime:
        type: cuda
      devices: [0, 1, 2, 3]
```

And in one Evaluation:

```yaml
schema_version: "1.3"

models:
  - id: qwen35-08b-base
    resources:
      device_count: 2
    overrides:
      backend:
        tensor_parallel_size: 1
        data_parallel_size: 2
  - id: example-vision-model
    resources:
      device_count: 4
    overrides:
      backend:
        tensor_parallel_size: 2
        data_parallel_size: 2
  - id: legacy-model
    resources:
      device_count: 1

benchmarks: [bbh]
backend:
  profile: vllm
evaluator:
  profile: lm_eval
execution:
  mode: serial
  continue_on_error: true
```

For a managed Backend, Core assigns the first N devices from the selected pool.
With managed vLLM, each child needs at least `TP × DP` selected devices. Set
both sizes explicitly when enabling DP: an omitted TP still derives from the
assigned count when a device list is configured. DP defaults to 1, so the
legacy model in the example keeps its existing TP behavior. A count larger
than the pool fails during validation. Without `device_count` or `placement`, the
model keeps the entire selected pool.

`eval-manager run --system-config <system> --evaluation-config <evaluation>`
executes the child runs serially, so they may reuse the same devices. Each child
has its own result or failure record. `continue_on_error: true` lets later runs
proceed after a child failure unless cleanup is incomplete or execution is
interrupted.

For a one-off run, top-level `resources.devices` must contain only devices
from the selected System pool; it may select a subset and define their order
before per-model counts are applied. Physical device IDs stay out
of reusable Model catalog files.

## Memory-aware placement

For a managed vLLM deployment, declare an explicit System device pool and
enable placement on individual Evaluation entries. Limit the pool to devices
approved for sharing. Exclude devices reserved for other queues. The fractions
below are illustrative and depend on the checkpoint, context and concurrency.

```yaml
models:
  - id: example-vision-model
    resources:
      placement:
        single_fraction: 0.70
        dual_fraction: 0.40
        required_link: HCCS
        reserve_mib: 8192
```

- Each fraction is a share of **one card's total memory**. Each card must have
  at least `ceil(total_mib × fraction) + reserve_mib` free. The reserve defaults
  to 8192 MiB. Only specify a dual budget for a model tested with TP2.
  Omit both `dual_fraction` and `required_link` for single-card placement.
- Core samples the pool twice, three seconds apart. A candidate needs good
  health, zero compute utilization and enough free memory in both readings.
  Existing allocations may remain. The planner skips leased devices, prefers
  a single card, then considers equal-capacity pairs linked in both directions.
  It ranks each width by the smallest remaining headroom across cards and
  readings. Ties follow pool order.
- Ascend supports a single card or an HCCS pair. Cambricon MLU supports a
  single card with physical memory counters from `cnmon`. Missing evidence
  disqualifies a device. Use fixed selection for adapters without these facts.
- Placement controls `tensor_parallel_size` and `gpu_memory_utilization`.
  Remove explicit values for both from System, Model and Evaluation. Use one
  data-parallel replica. Placement and `device_count` are mutually exclusive.

Run `eval-manager plan` to inspect the selected devices, resource claims and
effective deployment. The plan freezes that selection. All framework device
and port leases remain exclusive. Immediately before launch, the executor
repeats both observations under lease and records them in
`config/placement.json`. If a card becomes busy, replan when the
pool is available. The framework never retries a partial run on another
topology. An external allocation can still change after the last sample.
Validate each width with a smoke run and report TP1 and TP2 separately.

## Temporary model override

An Evaluation may override a loading parameter without changing the catalog:

```yaml
models:
  - id: qwen35-08b-base
    overrides:
      backend:
        max_model_len: 8192
```

Do not override source, architecture, format, quantization, or experiment
identity. Create a new Model declaration when those facts change.

## Smoke and full evaluation

Reuse the same Evaluation file for both modes. `--smoke` is available on
`validate`, `doctor`, `check`, `explain`, `plan`, and `run`; add it when checking
connectivity:

```bash
eval-manager check --system-config <system> --evaluation-config <evaluation> --smoke
eval-manager run --system-config <system> --evaluation-config <evaluation> --smoke
```

The Controller freezes `execution.mode: smoke` and `sample_limit: 1` into the
resolved Evaluation Spec; Evaluator Adapters translate that intent to their
framework-specific limit. The source YAML is unchanged. Omit `--smoke` for the
full benchmark. A smoke result validates integration only and must not be
presented as a complete benchmark score. Saved RunSpec/MatrixPlan files are
immutable inputs, so `--smoke` is intentionally rejected by `run-plan` and
`run-matrix-plan`.

## Matrix and external scheduling

The built-in matrix path expands a finite set of Model, Platform, Deployment,
Benchmark, and Evaluation axes. Local execution remains serial with resource
locks. For larger work, export a bundle whose manifest and shards use Schema
1.2 and whose scheduler jobs use Schema 1.1:

```bash
eval-manager matrix-export /tmp/matrix-plan.json \
  -o /tmp/matrix-jobs \
  --shards 8 \
  --strategy resource_balanced
```

Each `jobs/*.json` file contains logical accelerator count/type, Runtime,
Backend, Evaluator intent, and claim counts without physical device IDs. The
bundle also retains exact `plans/*.json` files for workers with compatible
paths and environments. `round_robin` remains available for deterministic
legacy-style sharding. Despite its compatibility-preserving CLI name,
`resource_balanced` is accelerator-count balanced: Core does not estimate model
memory, latency, or benchmark duration. Jobs with different accelerator, Runtime, Backend,
management, Evaluator, or resolved environment capabilities are kept in
separate shards; the
requested shard count must provide at least one shard for every compatibility
group. The scheduler owns distribution; each worker returns the same result
product. See [Matrix execution lifecycle](../matrix-execution.md) for plan creation,
local execution, export, worker execution, resume, and Batch validation.

## Before execution

```bash
eval-manager check \
  --system-config nvidia \
  --evaluation-config full_bbh

eval-manager plan \
  --system-config nvidia \
  --evaluation-config full_bbh \
  --output /tmp/full-bbh-plan.json
```

Review the selected devices, environments, model path, resources, and
benchmark before calling `eval-manager run`.
