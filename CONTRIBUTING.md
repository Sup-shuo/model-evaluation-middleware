# Contributing

Contributions should preserve the project boundary: this repository coordinates
existing hardware, runtimes, inference backends, datasets and evaluators. It is
not an inference engine, benchmark implementation, experiment tracker or
tamper-proof evidence system.

## Development flow

1. Create a focused branch and keep machine-private paths, credentials, model
   weights, caches and result directories out of the change.
2. Review each change before committing. Check that it addresses the project's
   evaluation workflow, keeps inference and evaluation independent, and puts
   vendor-specific behavior in the relevant Adapter. Update JSON Schema for
   public object changes and check the affected success and failure paths.
3. Keep each commit focused on one independently reviewable change. State its
   main purpose in the commit message and include the corresponding code,
   tests, and documentation. Keep debugging files and temporary outputs out
   of the commit.
4. Run the same checks as CI:

```bash
python -m pip install -r requirements.txt
python -m pip install pre-commit==4.5.1
pre-commit run --all-files --show-diff-on-failure
python scripts/check_public_tree.py
python ./eval-manager schema-check
python tests/static_contract_check.py
python -m unittest discover -s tests -p 'test_*.py'
python scripts/build_release.py
```

Use `pre-commit install` to run the hooks automatically before local commits.
If a hook edits a file, review the diff and rerun the checks before committing.

Run the full suite on Linux with procfs mounted. Tests that exercise real
managed processes are skipped on other platforms: process ownership and
cleanup require Linux procfs identities.

For a third-party Adapter, prefer a separate Python distribution with the
`model_evaluation.adapters` entry point. Use `eval-manager adapter-check <root>`
before publishing it. New hardware/backend compatibility claims need a real
target-machine smoke and the intended benchmark; contract tests alone are not
sufficient.

Keep code readable: one responsibility per helper, no compressed multi-statement
control flow, bounded subprocess/network operations, and explicit cleanup.

## Public documentation and examples

Describe integration capabilities, validation levels, environment requirements,
and reproducible configuration examples. Keep internal evaluation campaign
details private: completed or successful run/model totals, per-platform counts,
conversion totals, pending or failed model lists, download inventories,
operational timelines, and unpublished scores. Redact these details from prose,
tables, screenshots, SVGs, attachments, and release descriptions before upload.

Software versions, device requirements, benchmark protocol parameters, and
synthetic examples may remain when needed to explain usage. A real result
example requires explicit approval for publication and a review of its metadata;
approval for an example does not authorize publishing campaign-wide statistics.
Review the content itself before publishing; a path/secret scan alone cannot
identify sensitive operational information.
