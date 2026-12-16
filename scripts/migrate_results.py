#!/usr/bin/env python3
"""Audit result reorganization; --apply is the only mutation opt-in."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model_evaluation.core.serialization import json_dumps_strict
from model_evaluation.result_migration import migrate_results


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", default="results")
    parser.add_argument("--project-root")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--apply",
        action="store_true",
        help="rename clean terminal runs under execution/allocation locks",
    )
    mode.add_argument("--dry-run", action="store_true", help="audit only (the default)")
    args = parser.parse_args(argv)
    try:
        report = migrate_results(
            args.results_root, project_root=args.project_root, apply=args.apply
        )
    except Exception as exc:
        print(
            json_dumps_strict({"ok": False, "error": str(exc)}, indent=2),
            file=sys.stderr,
        )
        return 2
    print(json_dumps_strict(report, indent=2, sort_keys=True))
    return 1 if report["conflicts"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
