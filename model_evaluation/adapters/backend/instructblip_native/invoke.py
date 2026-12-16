from __future__ import annotations

import sys
from pathlib import Path


def main():
    path = Path(__file__).resolve()
    sys.path.insert(0, str(path.parents[4]))
    global __package__
    __package__ = "model_evaluation.adapters.backend.instructblip_native"
    from model_evaluation.sdk.manifest import load_manifest
    from model_evaluation.sdk.runtime import run_adapter

    from .impl import OPERATIONS

    run_adapter(load_manifest(path.with_name("manifest.json")), OPERATIONS)


if __name__ == "__main__":
    main()
