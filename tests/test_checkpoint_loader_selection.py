import json
import tempfile
import unittest
from pathlib import Path

from model_evaluation.sdk.checkpoint_inputs import CheckpointInputError, weights


class CheckpointLoaderSelectionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.safe = self.root / "model.safetensors"
        self.pt = self.root / "model.pt"
        self.bin = self.root / "pytorch_model.bin"

    def test_pt_checks_only_inference_pt_files(self):
        self.safe.write_bytes(b"broken")
        self.bin.write_bytes(b"\x80\x02xx")
        (self.root / "optimizer.pt").write_bytes(b"training state")
        with self.assertRaisesRegex(CheckpointInputError, r"no .*\.pt"):
            weights(self.root, load_format="pt")
        self.pt.write_bytes(b"\x80\x02xx")
        weights(self.root, load_format="pt")
        (self.root / "second.pt").write_bytes(b"broken")
        with self.assertRaisesRegex(CheckpointInputError, "second.pt"):
            weights(self.root, load_format="pt")

    def test_safetensors_does_not_fall_back_to_pytorch(self):
        self.bin.write_bytes(b"\x80\x02xx")
        self.pt.write_bytes(b"\x80\x02xx")
        with self.assertRaisesRegex(CheckpointInputError, "no safetensors"):
            weights(self.root, load_format="safetensors")
        header = {"weight": {"dtype": "U8", "shape": [1], "data_offsets": [0, 1]}}
        raw = json.dumps(header).encode()
        self.safe.write_bytes(len(raw).to_bytes(8, "little") + raw + b"x")
        self.bin.write_bytes(b"broken")
        weights(self.root, load_format="safetensors")

    def test_default_and_other_loaders_keep_original_search_order(self):
        self.bin.write_bytes(b"\x80\x02xx")
        weights(self.root)
        for loader in ("auto", "bitsandbytes"):
            weights(self.root, load_format=loader)
        self.safe.write_bytes(b"broken")
        for loader in (None, "auto", "bitsandbytes"):
            with self.assertRaisesRegex(CheckpointInputError, "model.safetensors"):
                weights(self.root, load_format=loader)
