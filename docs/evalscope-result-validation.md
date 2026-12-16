EvalScope result validation
===========================

Benchmarks may opt into `protocol.evalscope_result_validation` with a positive integer `subset_counts` mapping and `require_images: true`. MMStar enables all six official subsets at 250 each. Normalization requires matching report counts and unique, matching prediction/review identities, image-bearing inputs, structured outputs and numeric review scores. Generation errors and context overflow invalidate the result. For MMStar, the [bound answer protocol](mmstar.md) determines how confirmed budget stops and invalid answers contribute to canonical accuracy. Native files are retained.

The binding captures the requested sample limit in task metadata. Integer limits apply per selected subset (all subsets by default), up to the subset size. Fractional limits in (0, 1] use `int(subset_size * fraction)`. Tasks started before this policy keep their original contract. When comparing older runs, check their saved sample artifacts; upgrading does not retroactively validate them. BBH and other benchmarks that do not opt in are unchanged.

Validation streams each artifact once and stores only sample identities/counts; it does not hash artifacts or decode images. Image presence establishes an image-bearing input, not a fresh model-capability probe.

### Offline MMStar rescore

```bash
python -B scripts/rescore_mmstar.py results/<platform>/<original-model>/<run-id>
```

Run this against a successful, clean Run Result with its frozen configuration,
published EvalScope report and paired prediction/review JSONL files. It reads the
product in place without starting a service or EvalScope. The JSON on stdout
separates canonical `accuracy` from EvalScope's native `mean_acc` (both ratios),
and records the sample count, agreement with the published scores, answer
statistics and evidence paths. A limited or smoke product retains its scope.

The `generation_statistics` section reports the configured per-sample budget and
the total and per-sample median of EvalScope's recorded `usage.output_tokens`.
It also gives the count and share of samples that stopped with `max_tokens` and
the number and share of output tokens those samples consumed. A normal stop at
the same token count stays in the overall total and median. The budget-stop token
share is `null` when no output tokens were recorded. These quantities measure
generation volume. Elapsed time and time spent on budget stops require timing
evidence.

The command uses the published serving context evidence. For older managed vLLM
products that did not publish it, the explicit `max_model_len` in the frozen
configuration must agree with the vLLM startup record in `logs/backend.log`.
Missing, incomplete or conflicting evidence exits nonzero; scores are not
inferred or written back.
