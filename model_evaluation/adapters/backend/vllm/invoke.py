#!/usr/bin/env python3
import sys
from pathlib import Path

path = Path(__file__).resolve()
sys.path.insert(0, str(path.parents[4]))
__package__ = "model_evaluation.adapters.backend.vllm"

from model_evaluation.sdk.manifest import load_manifest
from model_evaluation.sdk.runtime import run_adapter

from .dispatch_inputs import check_inputs
from .impl import OPERATIONS

run_adapter(
    load_manifest(path.with_name("manifest.json")),
    {**OPERATIONS, "check_inputs": check_inputs},
)
