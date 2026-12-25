# CLI reference

This page is a compact command index. Use `eval-manager <command> --help` for
all arguments. `<system>` and `<evaluation>` may be file paths or catalog IDs;
commands use `config/system.yaml` and `config/evaluation.yaml` when both are
omitted.

## Project and configuration

| Command | Purpose |
|---|---|
| `eval-manager init [path] --guided` | Prompt for the minimum vLLM + lm-eval values, device IDs, validation level, and shared-environment notice; never installs or downloads |
| `eval-manager init [path] --hardware <type> ...` | Create the same project non-interactively without overwriting existing files |
| `eval-manager config list [--kind ...]` | List System, Model, and Evaluation catalog entries |
| `eval-manager config show <kind> <reference>` | Display one stored configuration document |
| `eval-manager config check` | Validate the catalog and optional System/Evaluation pair |
| `eval-manager config migrate` | Preview supported Schema migrations; add `--write` only after review |
| `eval-manager environment-snapshot` | Record the Controller Python environment and optionally write a requirements lock |

## Pre-run checks

| Command | Purpose |
|---|---|
| `eval-manager validate` | Validate and resolve the selected user configuration |
| `eval-manager doctor` | Check local hardware, environments, executables, framework, and model material |
| `eval-manager check` | Run validation, Doctor, plan preview, and read-only resource checks together |
| `eval-manager explain` | Explain why a selected model/backend/machine combination can or cannot run |

These commands accept `--system-config` and `--evaluation-config`. Add
`--smoke` to freeze one sample per task into a newly resolved plan without
modifying YAML. Use `--format json` on `doctor`, `check`, and `explain` for
automation.

## Plan and execute

| Command | Purpose |
|---|---|
| `eval-manager evaluate [--smoke]` | Beginner workflow: preflight, managed inference/evaluation, cleanup, and TXT/SVG results |
| `eval-manager plan ... -o <plan.json>` | Resolve user configuration or a RunSpec into a frozen plan |
| `eval-manager run ...` | Lower-level execution without the combined beginner preflight |
| `eval-manager run-plan <plan.json>` | Execute a saved ExecutionPlan or MatrixPlan without re-resolving configuration |

`evaluate` uses `config/system.yaml` and `config/evaluation.yaml` by default,
accepts `--system-config`, `--evaluation-config`, `--results-root`, and
`--cache-root`, and attempts TXT/SVG rendering for successful runs. Projection
failure is emitted as `RESULT_PROJECTION_FAILED` without changing a formally
successful evaluation exit status. It exits before service startup if the
combined preflight fails.

`run` and `run-plan` accept `--results-root` and `--cache-root` overrides.
`run-plan` also supports `--resume-dir` and `--continue-on-error` when its input
is a MatrixPlan. Add `--render-summary` to write TXT and SVG views for successful
runs. A saved plan is immutable, so `--smoke` belongs on the earlier user-config
command, not on `run-plan`.

To overlap separate runs on one machine, export or select individual
ExecutionPlans and start each with `run-plan <plan.json> --parallel`. Give the
runs distinct devices, service ports, and writable `--results-root` and
`--cache-root` directories. In offline mode, populate each cache with the
required data first. Configured backend working directories and writable cache
roots also need to be disjoint. If an adapter needs additional shared resources,
its plan must claim them explicitly. Local tensor and data parallelism within
a run use the devices frozen into that plan.

All controllers on the machine must use the same host runtime directory and
see the same devices, process namespace, and network namespace. A conflicting
claim fails before starting a service. A default or older controller holds an
exclusive host lease, so wait for that controller to finish before starting a
parallel run. Matrix execution keeps its serial behavior.

`doctor` and `check` validate checkpoint inputs first. Their environment probes
then hold a shared host lease and register a live controller. This allows
parallel runs to start without reclaiming an active probe. The probes do not
reserve devices or service ports. A running serial controller holds the host
lease exclusively, so run these probes after it finishes.

## Filling free devices

Use one queue per host and a dedicated directory on a filesystem with working
file locks. Pass prechecked managed single-run plans in priority order. Include
only uncovered targets that passed their smoke tests. The queue accepts one
plan per device vendor and model experiment ID, falling back to the model ID.

```sh
eval-manager run-queue plans/first.json plans/second.json plans/third.json \
  --queue-dir work/first-pass --workers 2 --idle-timeout 600 --startup-retries 1
```

The controller skips busy claims and fills a free worker as soon as a run
finishes. Each worker uses the normal parallel orchestrator with separate
`<queue-dir>/<plan-id>/results` and `cache` directories. Provision offline
inputs before dispatch. A placement policy also triggers a live memory and
health check before allocation. The worker rechecks under lease before service
startup. A frozen plan keeps its selected devices, port and generation settings.
Include eligible single-device plans alongside larger ones so that a blocked
multi-device plan can yield to work that fits. NVIDIA placement checks free
memory, utilization and volatile uncorrectable ECC readings. Dual placement
also requires the configured topology label in both directions. Missing health
or link evidence disqualifies that placement. Device UUIDs, when supplied,
must remain consistent with the plan across container and driver views.

Managed vLLM runs probe a private Unix socket directory under the host
runtime root. Choose a short, local, writable runtime root shared by all
controllers on the host. The backend uses this directory for temporary files,
RPC sockets and compilation by default. An explicit compile cache partition
still takes precedence. A write/read probe checks each compilation directory.
Dataset and Hugging Face cache locations are independent. The controller removes
the private directory after clean shutdown and keeps it if cleanup is incomplete.

The queue records a failure category, stage and run directory when available.
For transient storage or explicitly retryable resource and backend errors,
`--startup-retries` permits 0–5 extra attempts (default 1). Allocated runs
require a verified failure product and clean shutdown before a retry. Retries
wait 2, 4, 8, 16 and at most 30 seconds inside the current controller. Fresh
plans get priority during this delay. Each retry preserves the previous run
and appends its failure to `history`. Readiness timeouts and failures after
evaluation starts, including later service segments, require inspection.
Conflicting plans stay pending after incomplete cleanup or uncertain ownership.
These rules apply to `run-queue`. Independent launch scripts manage their own
lifecycles. No background scheduler is installed.

Inspect `queue.json` for each plan's state. The idle timeout defaults to zero,
which leaves pending work for a later invocation when only busy targets remain.
Run the same command to resume pending plans. The controller verifies saved
successful products and leaves failed runs for inspection. Exit code 3 means
some plans failed or remain pending. A second controller, changed plan set or
interrupted `running` entry blocks replay. Reconcile live processes and results
first, then use a fresh directory for verified remaining work. Separate queues
do not share completion history. Queue success requires a valid run product.
Apply benchmark-specific full sample and quality checks before counting coverage.

## Matrix lifecycle

| Command | Purpose |
|---|---|
| `eval-manager matrix-validate <matrix>` | Validate a MatrixSpec |
| `eval-manager matrix-expand <matrix>` | Preview the concrete RunSpec combinations |
| `eval-manager matrix-plan <matrix> -o <plan.json>` | Resolve and freeze every child ExecutionPlan |
| `eval-manager matrix-run <matrix>` | Plan and execute a MatrixSpec locally and serially |
| `eval-manager run-matrix-plan <plan.json>` | Execute or resume a saved MatrixPlan locally |
| `eval-manager matrix-export <plan.json> -o <dir>` | Export exact child plans and scheduler-neutral jobs/shards |

See [Matrix execution lifecycle](matrix-execution.md) for the complete local and
external-scheduler flow.

## Adapters and protocol

| Command | Purpose |
|---|---|
| `eval-manager adapters` | List discovered built-in and external Adapters |
| `eval-manager adapter-check <root>` | Validate an external Adapter root and its manifests |
| `eval-manager schema-check` | Validate all packaged protocol Schemas |
| `eval-manager demo --render-summary` | Run the hardware-free Reference E2E |

## Result products

| Command | Purpose |
|---|---|
| `eval-manager result-check <path>` | Validate a completed run or Matrix batch product |
| `eval-manager inspect <path>` | Validate and render the same product for humans |
| `eval-manager inspect <path> --format json` | Return the inspection report for automation |

See [Final result product protocol](result-product.md) for JSON documents,
optional exact token usage and Evaluator timing, the Python consumer API, Batch
products, and TXT/SVG projections.
