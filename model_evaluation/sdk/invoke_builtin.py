"""Run a built-in adapter's operations in its isolated Python process."""

import sys
from importlib import import_module
from pathlib import Path


def main() -> None:
    adapter_dir = Path(sys.argv.pop(1))
    sdk_dir = Path(__file__).resolve().parent
    # Keep SDK modules such as http.py off the standard-library search path.
    if str(sdk_dir) in sys.path:
        sys.path.remove(str(sdk_dir))
    sys.path[:0] = [str(sdk_dir.parents[1]), str(adapter_dir)]

    from model_evaluation.sdk.manifest import load_manifest
    from model_evaluation.sdk.runtime import run_adapter

    operations = import_module("impl").OPERATIONS
    run_adapter(load_manifest(adapter_dir / "manifest.json"), operations)


if __name__ == "__main__":
    main()
