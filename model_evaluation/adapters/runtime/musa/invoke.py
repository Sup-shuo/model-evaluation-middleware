#!/usr/bin/env python3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from impl import OPERATIONS

from model_evaluation.sdk.manifest import load_manifest
from model_evaluation.sdk.runtime import run_adapter

run_adapter(load_manifest(Path(__file__).with_name("manifest.json")), OPERATIONS)
