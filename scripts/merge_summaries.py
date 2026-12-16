#!/usr/bin/env python3
"""Read-only result aggregation entry point."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_evaluation.summary_merge import main

if __name__ == "__main__":
    raise SystemExit(main())
