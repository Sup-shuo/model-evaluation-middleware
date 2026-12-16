from __future__ import annotations

from pathlib import Path

from model_evaluation.sdk.runtime import AdapterError

from .dispatch_inputs import validate_checkpoint


def check_model(payload):
    try:
        facts = validate_checkpoint(
            Path(payload["model_path"]),
            payload["context_length"],
            payload.get("language_model", "decoder_only"),
            payload.get("dtype"),
        )
        facts["runtime"] = payload["runtime"]
        return {"schema_version": "1.0", "status": "passed", "facts": facts}
    except AdapterError as error:
        return {
            "schema_version": "1.0",
            "status": "failed",
            "error": {"code": error.code, "message": str(error)},
        }
