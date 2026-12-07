from __future__ import annotations

import fcntl
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import yaml

from model_evaluation.core.resources import ResourceManager

ROOT = Path(__file__).resolve().parents[1]
LINUX_PROCFS = sys.platform.startswith("linux")

_BARRIER = """
    (gate / "entered").touch()
    deadline = time.monotonic() + 20
    while not (gate / "release").exists():
        if time.monotonic() > deadline:
            raise TimeoutError("parallel test did not release the run")
        time.sleep(0.025)
"""


class ParallelExecutionTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.source = self.root / "source"
        self.source.mkdir()
        package = self.source / "model_evaluation"
        shutil.copytree(
            ROOT / "model_evaluation",
            package,
            ignore=shutil.ignore_patterns("__pycache__"),
        )
        shutil.copy2(ROOT / "eval-manager", self.source)
        self.runtime = self.root / "runtime"
        self.env = {
            **os.environ,
            "MODEL_EVAL_PROJECT_ROOT": str(self.source),
            "MODEL_EVAL_RUNTIME_ROOT": str(self.runtime),
        }

        device = package / "adapters/device/cpu/impl.py"
        device.write_text(
            device.read_text().replace('"id": "cpu"', '"id": i["requested_devices"][0]')
        )
        # Hold actual managed children on Linux. Where procfs is unavailable,
        # rendezvous before subprocess startup to exercise the portable leases.
        if LINUX_PROCFS:
            runner = package / "adapters/evaluator/reference_eval/runner.py"
            runner.write_text(
                runner.read_text()
                .replace("import json", "import json\nimport os\nimport time")
                .replace(
                    "    root = Path(args.output_root).resolve()",
                    '    gate = Path(os.environ["XDG_CACHE_HOME"])\n'
                    + _BARRIER
                    + "    root = Path(args.output_root).resolve()",
                )
            )
        else:
            dataset = package / "adapters/dataset/virtual/impl.py"
            dataset.write_text(
                dataset.read_text()
                .replace("import json", "import json\nimport time")
                .replace(
                    "    root.mkdir(parents=True, exist_ok=True)",
                    "    root.mkdir(parents=True, exist_ok=True)\n"
                    + '    gate = Path(i["cache_root"])'
                    + _BARRIER
                    + '    raise RuntimeError("portable lease test reached dataset")',
                )
            )

    def _command(self, *args):
        return [sys.executable, "-B", str(self.source / "eval-manager"), *args]

    def _cli(self, *args):
        return subprocess.run(
            self._command(*args),
            env=self.env,
            text=True,
            capture_output=True,
            timeout=20,
        )

    def _plan(self, name, device, port):
        example = self.source / "model_evaluation/examples/mock"
        system = yaml.safe_load((example / "system.yaml").read_text())
        system["profiles"]["hardware"]["cpu"]["devices"] = [device]
        system["profiles"]["backend"]["reference"]["parameters"] = {"port": port}
        system_path = self.root / f"{name}.system.json"
        system_path.write_text(json.dumps(system))
        plan = self._cli(
            "plan",
            "--system-config",
            str(system_path),
            "--evaluation-config",
            str(example / "evaluation.yaml"),
        )
        self.assertEqual(plan.returncode, 0, plan.stderr)
        path = self.root / f"{name}.plan.json"
        path.write_text(json.dumps(json.loads(plan.stdout)["plans"][0]))
        return path

    def _args(self, plan, label, *, results=None, cache=None):
        return (
            "run-plan",
            str(plan),
            "--results-root",
            str(results or self.root / label / "results"),
            "--cache-root",
            str(cache or self.root / label / "cache"),
        )

    def _assert_claim_conflict(self, *args):
        completed = self._cli(*args)
        self.assertNotEqual(completed.returncode, 0, completed.stdout)
        self.assertIn("resource is already claimed", completed.stderr)

    def _start(self, plan, label):
        process = subprocess.Popen(
            self._command(*self._args(plan, label), "--parallel"),
            env=self.env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        gate = self.root / label / "cache"

        def cleanup():
            gate.mkdir(exist_ok=True, parents=True)
            (gate / "release").touch()
            try:
                process.communicate(timeout=15)
            except subprocess.TimeoutExpired:
                process.terminate()
                process.communicate(timeout=15)

        self.addCleanup(cleanup)
        deadline = time.monotonic() + 15
        while not (gate / "entered").exists():
            if process.poll() is not None:
                self.fail(process.communicate()[1])
            self.assertLess(
                time.monotonic(), deadline, f"{label} did not enter evaluation"
            )
            time.sleep(0.025)
        return process

    def test_run_plan_multiprocess_claims_and_legacy_lease(self):
        with socket.socket() as first, socket.socket() as second:
            first.bind(("127.0.0.1", 0))
            second.bind(("127.0.0.1", 0))
            port_a, port_b = first.getsockname()[1], second.getsockname()[1]
        plan_a = self._plan("a", 0, port_a)
        plan_b = self._plan("b", 1, port_b)
        device_overlap = self._plan("device-overlap", 0, port_b)
        port_overlap = self._plan("port-overlap", 1, port_a)

        manager = ResourceManager(self.runtime / "resources")
        legacy = manager._lease_for(
            {"kind": "run_lock", "id": "global-orchestrator", "exclusive": True}
        ).path
        legacy.parent.mkdir(parents=True, exist_ok=True)
        with legacy.open("a+") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self._assert_claim_conflict(*self._args(plan_a, "legacy"), "--parallel")

        first_run = self._start(plan_a, "a")
        self._assert_claim_conflict(*self._args(plan_b, "serial"))
        self._assert_claim_conflict(
            *self._args(device_overlap, "same-device"), "--parallel"
        )
        self._assert_claim_conflict(
            *self._args(port_overlap, "same-port"), "--parallel"
        )
        self._assert_claim_conflict(
            *self._args(plan_b, "same-results", results=self.root / "a/results"),
            "--parallel",
        )
        cache_alias = self.root / "cache-alias"
        cache_alias.symlink_to(self.root / "a/cache", target_is_directory=True)
        self._assert_claim_conflict(
            *self._args(plan_b, "same-cache", cache=cache_alias / "nested"),
            "--parallel",
        )

        second_run = self._start(plan_b, "b")
        self.assertIsNone(first_run.poll())
        if LINUX_PROCFS:
            with socket.create_connection(("127.0.0.1", port_a), timeout=1) as conn:
                self.assertEqual(conn.recv(100), b"reference-backend\n")
        with legacy.open("a+") as handle, self.assertRaises(BlockingIOError):
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)

        for label, process in (("a", first_run), ("b", second_run)):
            (self.root / label / "cache/release").touch()
            stdout, stderr = process.communicate(timeout=15)
            if LINUX_PROCFS:
                self.assertEqual(process.returncode, 0, stderr)
                checked = self._cli("result-check", stdout.strip())
                self.assertEqual(checked.returncode, 0, checked.stderr)
                self.assertEqual(json.loads(checked.stdout)["cleanup"], "clean")
            else:
                self.assertIn("portable lease test reached dataset", stderr)

        with legacy.open("a+") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
