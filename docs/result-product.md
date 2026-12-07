# Final result product protocol

The run directory is the public product boundary of the middleware. Version 1.0
defines the following formal documents:

| File | Purpose | Presence |
|---|---|---|
| `result.json` | Run identity, normalized summary metrics and artifact references | Required on success |
| `metrics.json` | Summary, group and task metrics | Required with `result.json` |
| `performance.json` | Evaluator-process duration and exact endpoint token usage when available | Optional on success; emitted by current Core |
| `terminal.json` | Final outcome, local timestamps and cleanup status | Always required |
| `failure.json` | Failure stage, primary error, log excerpts and cleanup result | Required on failure |
| `config/run_config.json` | Effective run selection, resolved Specs and Adapter identities | Always required after initialization |
| `config/runtime_versions.json` | Observed Backend, Evaluator and environment versions | Required on success |

Their schemas are distributed with the Python package as
`model_evaluation/schemas/`, including dedicated schemas for the result,
metrics, performance, terminal, failure, run configuration, and runtime-version
products.
Result Product Schema `1.0` is frozen for the 4.1 release line: incompatible
changes require a new schema version. `terminal.json` is written last and is the public completion
marker; a directory without it is not a completed result product.

Validate a directory with either command:

```bash
eval-manager result-check results/<platform>/<original-model>/<run-id>
eval-manager inspect results/<platform>/<original-model>/<run-id>
eval-manager inspect results/<platform>/<original-model>/<run-id> --format json
```

A synthetic, sanitized, schema-valid directory is available at
[`examples/result_example/`](../examples/result_example/). It is intended for
format discovery and consumer integration tests; its score is illustrative and
must not be reported as a model benchmark result.

The check covers JSON Schema, cross-file run/model/benchmark identities, metric
agreement, success/failure file rules, and confined artifact paths. It does not
verify cryptographic provenance and does not turn a result into tamper-proof
evidence. The product records what was run and preserves the framework output;
trust and governance remain outside this glue layer.

`performance.json` uses the fixed `evaluator_process` measurement scope. The
duration starts immediately before the Evaluator process and ends when that
process exits, excluding model-service startup, normalization, cleanup, and
TXT/SVG rendering. The lm-eval Adapter sums exact `usage` counters returned by
every successful OpenAI-compatible completion response. If any response lacks
complete counters, prompt, completion, total, and throughput values are
`null`; periodic Backend log rates are never used to infer totals.
`tokens_per_second` is `total_tokens / evaluation_duration_seconds`, so it is
an end-to-end evaluator rate rather than a pure model decode benchmark.

Python consumers can use the same validation boundary without parsing CLI
output:

```python
from model_evaluation.results import load_run

run = load_run("results/<platform>/<original-model>/<run-id>")
run.metrics.summary()
run.metrics.groups()
run.metrics.tasks()
run.runtime()
run.performance()
run.artifacts()
```

The SDK returns defensive copies and read-only artifact descriptors. It does not
create another result format or reinterpret framework metrics.

`--render-summary` is available on `demo`, `run`, `run-plan`, `matrix-run`, and
`run-matrix-plan`. When enabled, the CLI writes `result-summary.txt` and
`result-summary.svg` after each successful run. Failed runs are not rendered.
These are human-readable projections, not additional protocol documents; they
do not change or recompute the normalized metrics. In the beginner `evaluate`
workflow, a projection write failure becomes a `RESULT_PROJECTION_FAILED`
warning after formal success and does not change the evaluation outcome or exit
status. Existing successful results can be rendered with
`scripts/print_result.py`.

Matrix batches are also public products. `_batches/<batch-id>/summary.json` and
`runs.json` have dedicated schemas, while the three TSV tables provide summary,
group, and task projections:

```text
results/_batches/<batch-id>/
├── summary.json
├── runs.json
├── metrics.tsv
├── group_metrics.tsv
└── task_metrics.tsv
```

`eval-manager result-check` accepts either a run directory or a batch directory.
For a batch, it validates every referenced successful run, regenerates the
summary, group, and task projections from those run products, and requires exact
agreement with all three TSV files. Inspect a batch with the same product API:

```bash
eval-manager result-check results/_batches/<batch-id>
eval-manager inspect results/_batches/<batch-id>
```

Framework-native data remains under `raw/`. Per-sample files remain under
`samples/` and are present only when the evaluator was explicitly configured to
emit them. `config/` records the effective run and observed runtime versions;
`logs/` contains operational logs.

## Storage and cross-platform summaries

New runs default to `results/<platform>/<original-model>/<run-id>/`. The platform
uses the System's `metadata.result_platform` (or its Device Adapter identity).
The original model follows explicitly recorded `metadata.derived_from` links;
native and derived artifacts therefore share a parent directory. Model directory
components preserve the organization name (`org--ModelName`) with reversible
escaping for path separators and ambiguous characters. Existing run IDs are preserved.
New limited and smoke runs include `_limited_` or `_smoke_` in the run ID and record
their scope in the Result Product. Batch products stay under `results/_batches/`.

### Summarize one storage location

```bash
python -B scripts/summarize_results.py --results-root results
```

Default output, dated in Beijing time:

```text
results/Summary/
├── Summary_YYYY-MM-DD.md
└── Summary_YYYY-MM-DD.json
```

The Markdown table adds original-model rows and platform columns automatically.
Native scores are shown directly; derived artifact scores are shown in parentheses.
Accuracy ratios are displayed as percentages with four decimal places; other
metrics retain their own units. Tables separate runs by benchmark, evaluator,
backend, metric, and common conditions such as the bound task, scoring protocol,
sampling settings, token budget, context, and parallel/device counts.
The run index shows recorded hardware, runtime, backend versions and model
artifact details. Known platform and engine differences are visible even when
the common conditions align and the runs share a table.

Only validated `success` + `clean` products without smoke/sample limits are eligible.
For BBH, 24 tasks and 5761 effective samples are required. Failed, incomplete,
limited, and invalid products are listed as exclusions in JSON, never rewritten.
For MMStar, the raw EvalScope report must identify `mm_star` and `mean_acc`,
and its subsets must match the six official subsets in the published tasks.
The summary checks 250 unique prediction and review identities
per subset and requires both identity sets to match. It reads only artifacts
referenced by that run's result. The Summary 1.1 JSON records the validated
counts and pairing in `mmstar_coverage`. Recorded answer protocols and token
budgets remain in the comparison key. Older runs can qualify when their
published artifacts establish coverage, even when their answer protocol is unknown.
All eligible run candidates and full numeric precision remain in JSON.
`protocol.conditions` contains evidence drawn from the frozen run configuration,
the runtime version probes, and the evaluator's effective request settings when
the Result Product records them in `metadata.comparison_execution`. Managed
vLLM runs also save the effective backend seed and standard generation config in
`runtime_versions.json`. A missing condition, unpinned model revision, local
derived weight identity, or custom template or launch argument leaves each score
visible under an unverified heading. Custom argument values and template paths
are omitted from the report. The latest-run selection requires matching
comparison conditions, platform facts, and recorded artifact identity.
For vLLM, a tokenizer resolved to the same checkpoint is part of the model
artifact, regardless of the local mount path. A separately selected tokenizer
requires identity verification, and its local path is omitted from the Summary.
EvalScope reports the dataset hub passed to the running framework when recorded.
For MMStar, set `benchmark.metadata.dataset_snapshot_revision` in the frozen
BenchmarkSpec when the operator has pinned the dataset snapshot independently.
The summary labels that value as declared. The virtual benchmark's default
revision identifies the benchmark configuration and leaves snapshot identity
unverified.
Repeated generation adds a numeric suffix instead of overwriting an existing
Summary pair.

### Merge different storage locations

Copy only the exported JSON files to a location you choose, then run:

```bash
python -B scripts/merge_summaries.py \
  /path/to/shared/Summary_YYYY-MM-DD.json \
  /path/to/a100/Summary_YYYY-MM-DD.json \
  --output-dir results/Summary
```

This reads Summary files only: it does not connect to servers or require the
original run directories. New models add rows and new platforms add columns.
Existing Summary 1.1 files remain readable. Rows with missing or older
comparison evidence appear under an unverified label until the Summary is
regenerated from the original run archives.
When a Summary 1.0 file is used to produce a new report, MMStar rows without
coverage evidence are listed as exclusions. Regenerate those summaries from the
original run archives to include eligible rows. Other rows and existing
exclusions are carried forward.
Identical run entries are deduplicated; conflicting content for the same
platform/run ID is rejected rather than silently overwritten. The merged JSON
retains source references; unavailable remote paths are not presented as working
local artifact links. Markdown is a view, not the merge input format.

### Migrate an existing flat directory

```bash
# Audit first; no result directories are moved.
python -B scripts/migrate_results.py --results-root results

# Explicitly apply the audited layout.
python -B scripts/migrate_results.py --results-root results --apply
```

Migration moves same-filesystem directories only; it does not rewrite run IDs,
scores, samples, logs, or saved configuration. It refuses existing destinations
and unsafe paths, skips incomplete/unclean or unidentifiable products, and uses
execution/allocation locks. Where AFS lacks atomic no-replace rename support, the
tool exclusively creates and records its own empty destination reservation and
only replaces that recorded directory under the shared cooperative lock. It
does not claim kernel-level compare-and-swap protection against writers that
ignore that lock. An unrecorded or changed reservation is a conflict requiring
manual review; it is never silently removed.
`MIGRATION.json` records progress for an interrupted
migration; `RELOCATION.json` maps old stored run paths so existing batch products
and resume records still resolve. Keep these two files with the result tree.
Rerunning the same command audits already-moved entries and safely resumes pending
ones. No file or weight hashes are computed by these tools.
