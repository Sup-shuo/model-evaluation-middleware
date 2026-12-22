# System configuration

A System file describes one machine or deployment: what hardware and Runtime
exist, which execution environments and framework profiles are available, and
where models, cache, and results live.

```yaml
schema_version: "1.3"

system:
  name: nvidia-vllm

metadata:
  timezone: Asia/Shanghai
  result_platform: nvidia

profiles:
  defaults:
    hardware: nvidia

  environment:
    vllm-env:
      type: current
    lm-eval-env:
      type: conda
      profile: /opt/conda/envs/lm_eval_env
      executable: /opt/conda/bin/conda

  hardware:
    nvidia:
      type: nvidia
      devices: [0]
      runtime:
        type: cuda
        root: /usr/local/cuda

  backend:
    vllm:
      type: vllm
      executable: /usr/local/bin/vllm
      environment: vllm-env
      compatibility:
        runtime_families: [cuda]
      parameters:
        gpu_memory_utilization: 0.8
        max_num_seqs: 8
        num_concurrent: 8

  evaluator:
    lm_eval:
      type: lm_eval
      root: /opt/lm-evaluation-harness
      environment: lm-eval-env

models:
  root: /data

paths:
  cache: cache
  results: results
```

## Profile groups

| Group | Purpose |
|---|---|
| `environment` | Resolve or wrap the executable context (`current`, Conda, venv) |
| `hardware` | Select devices and their Runtime |
| `backend` | Configure a managed, attached, or external inference service |
| `evaluator` | Configure the evaluation framework and its environment |

Profile names are local aliases. The `type` selects the Adapter. This lets one
machine register multiple Backend or Evaluator choices without duplicating its
hardware and path configuration.

## Rules that affect portability

- `hardware.devices` is the device pool this machine exposes to the middleware.
  Evaluation may select and reorder only members of this pool, then assign a
  `device_count` per model;
  reusable Model files must never contain physical device IDs.
- Managed Backends declare `compatibility.runtime_families`; Core compares
  capabilities rather than guessing compatibility from profile names.
- Backend and Evaluator may reference different environments.
- Service concurrency, memory utilization, executable paths, and device
  selection belong here, not in Model.
- Relative cache and result paths resolve from the project root and may not
  escape it with `..`. Absolute paths may point to controlled shared storage.
- Use one canonical model root. Avoid describing the same physical directory
  through multiple symlink aliases because that creates confusing run records.
- `metadata.timezone` controls display and result timestamps; use an IANA name
  such as `Asia/Shanghai`.
- `metadata.result_platform` is the short platform prefix used in run names.

## Multiple evaluation frameworks

Register each framework environment and profile under a distinct name:

```yaml
profiles:
  environment:
    lm-eval-env:
      type: conda
      profile: /opt/conda/envs/lm_eval_env
      executable: /opt/conda/bin/conda
    evalscope-env:
      type: conda
      profile: /opt/conda/envs/evalscope_env
      executable: /opt/conda/bin/conda

  evaluator:
    lm_eval:
      type: lm_eval
      root: /opt/lm-evaluation-harness
      environment: lm-eval-env
    evalscope:
      type: evalscope
      environment: evalscope-env
      parameters:
        executable: evalscope
        expected_version: 1.10.0
```

An Evaluation selects one explicitly with `evaluator.profile`; the unused
profile remains inactive. For setup guidance see [Environment isolation](environments.md) and
[Evaluation frameworks](../components/evaluators.md).

## Reuse data and compiled kernels

These optional System settings keep immutable inputs, compiled kernels,
per-job scratch space and published results in separate directories.
Leave them unset to keep the existing cache layout.

```yaml
profiles:
  backend:
    vllm:
      type: vllm
      environment: vllm-env
      parameters:
        compile_cache_root: /srv/worker/compiled
        compile_cache_profile: sm80-cuda12-stack1
  evaluator:
    evalscope:
      type: evalscope
      environment: evalscope-env
      parameters:
        readonly_dataset_dir: /srv/benchmarks/mmstar-release
paths:
  cache: /srv/jobs/example/scratch
  results: /srv/jobs/example/results
```

Choose a trusted local compilation directory. Set the profile to identify
the accelerator architecture and installed driver, runtime, vLLM and compiler
versions. Change it when any of these change. The controller adds the device
vendor and ordered device IDs and claims that partition for parallel execution.
Workers sharing a partition must use the same controller lock directory.
Keep scratch and results unique per concurrent worker. Cache reuse does not
change where model weights or Hugging Face files are stored.

For MMStar on EvalScope 1.10.0, prepare the validation split once using the
native loader. Copy the resulting `datasets/evalscope_MMStar-*` directory
from the EvalScope dataset directory to the same relative location beneath
`readonly_dataset_dir`. Keep one snapshot with its original directory name,
state, dataset metadata and Arrow shards. Remove write permissions from the
snapshot tree including both parent directories inside the release, or use
a read-only mount with read-only file modes. Publish updates at new paths.
Preflight checks the local split before serving. A cache miss stops evaluation
without downloading a replacement. Use a separate evaluator profile for other
tasks or custom dataset arguments.

## Platform examples

The repository includes examples under `config/systems/`. Treat them as site
templates: copy one and replace machine paths, devices, environments, and
capacity values. Validation evidence for a named platform is documented
separately in the [compatibility matrix](../compatibility.md).
