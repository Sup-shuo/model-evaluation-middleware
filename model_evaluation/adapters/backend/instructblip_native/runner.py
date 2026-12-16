from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
    __package__ = "model_evaluation.adapters.backend.instructblip_native"
    from model_evaluation.sdk.native_backend import serve_native_backend

    from .driver import (
        InstructBlipDriver,
        model_libraries,
    )
    from .preflight import (
        check_model,
    )

    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["dependency", "model", "serve"])
    parser.add_argument("payload", type=json.loads)
    args = parser.parse_args()
    payload = args.payload
    if args.mode == "dependency":
        import PIL
        import safetensors

        torch, model, processor = model_libraries(payload["runtime"])
        print(
            json.dumps(
                {
                    "torch": torch.__version__,
                    "safetensors": safetensors.__version__,
                    "Pillow": PIL.__version__,
                    "model": model.__name__,
                    "processor": processor.__name__,
                }
            )
        )
    elif args.mode == "model":
        result = check_model(payload)
        print(json.dumps(result))
        raise SystemExit(result["status"] != "passed")
    else:
        serve_native_backend(
            InstructBlipDriver(payload),
            host=payload["host"],
            port=payload["port"],
            model_id=payload["model_id"],
            max_request_bytes=16 * 1024 * 1024,
            max_concurrent=1,
        )
