import subprocess
import unittest
from unittest.mock import patch

from model_evaluation.adapters.device.ascend import impl as ascend
from model_evaluation.sdk.runtime import AdapterError


def board(ident, *, health="OK", counters="12  0 / 0   2048 / 8192"):
    return (
        f"| {ident}  910B2C     | {health} | 87.5   35  0 / 0 |\n"
        f"| 0              | 0000:19:00.0   | {counters} |\n"
    )


TABLE = (
    "| NPU Name | Health | Power(W) Temp(C) Hugepages-Usage(page) |\n"
    "| Chip | Bus-Id | AICore(%) Memory-Usage(MB) HBM-Usage(MB) |\n"
    + board(0)
    + board(3, health="Critical", counters="0  4 / 16  8192/ 8192")
    + board(7)
    + "| NPU Chip | Process id | Process name | Process memory(MB) |\n"
    "| 0  0 | 1 | example | 8 |\n"
)
TOPO = """   NPU7    NPU0   NPU3   CPU Affinity
NPU0    PIX     X      HCCS   0-7
NPU3    PHB     HCCS   X      0-7
NPU7    X       PIX    PHB    8-15
Legend:
  X = Self
"""


def response(text):
    return subprocess.CompletedProcess([], 0, text)


class AscendSnapshotTests(unittest.TestCase):
    def setUp(self):
        for obj, name, value in [
            (ascend, "_ids", ["0", "3", "7"]),
            (ascend.shutil, "which", "npu-smi"),
            (ascend.subprocess, "run", None),
        ]:
            mock = patch.object(obj, name, return_value=value)
            setattr(self, name + "_mock", mock.start())
            self.addCleanup(mock.stop)

    def snapshot(self, ids=("0", "3")):
        return ascend.snapshot(
            {"requested_devices": list(ids), "parameters": {}}, {"timeout_seconds": 3}
        )

    def test_probe_remains_independent_of_smi(self):
        self.which_mock.return_value = None
        self.assertEqual(
            ascend.probe({}, {})["devices"], [{"id": "0", "name": "Ascend NPU"}]
        )
        self.which_mock.assert_not_called()
        self.run_mock.assert_not_called()
        with self.assertRaises(AdapterError) as caught:
            self.snapshot()
        self.assertEqual(caught.exception.code, "DEPENDENCY_MISSING")

    def test_snapshot_preserves_order_filters_peers_and_reads_hbm(self):
        self.run_mock.side_effect = [response(TABLE), response(TOPO)]
        with patch.object(ascend.time, "monotonic", side_effect=[0, 0.5, 2]):
            result = self.snapshot(("3", "0"))
        self.assertEqual(result["vendor"], "huawei")
        first, second = result["devices"]
        self.assertEqual(first["id"], "3")
        self.assertEqual(first["health"], "Critical")
        self.assertEqual(first["free_memory_mb"], 0)
        self.assertEqual(first["links"], {"0": "HCCS"})
        self.assertEqual(
            second,
            {
                "id": "0",
                "name": "Ascend NPU",
                "health": "OK",
                "total_memory_mb": 8192,
                "used_memory_mb": 2048,
                "free_memory_mb": 6144,
                "memory_bytes": 8192 * 1024**2,
                "utilization_percent": 12,
                "links": {"3": "HCCS"},
            },
        )
        info, topo = self.run_mock.call_args_list
        self.assertEqual(info.args[0], ["npu-smi", "info"])
        self.assertEqual(topo.args[0], ["npu-smi", "info", "-t", "topo"])
        self.assertEqual([info.kwargs["timeout"], topo.kwargs["timeout"]], [2.5, 1])

    def test_default_device_skips_topology(self):
        self.run_mock.return_value = response(TABLE)
        (row,) = self.snapshot(())["devices"]
        self.assertEqual((row["id"], row["links"]), ("0", {}))
        self.run_mock.assert_called_once()

    def test_bad_or_ambiguous_board_never_looks_idle(self):
        for invalid in (
            "",
            board(0) + board(0),
            board(0) + "| 1  0000:21:00.0 | 0 0/0 0/8192 |\n",
            board(0) + "| 1 | N/A | N/A |\n",
            board(0).replace("| 0              |", "| 1              |"),
            board(0, counters="N/A  0/0 0/8192"),
            board(0, counters="0  0/8192"),
            board(0, counters="0  0/0 8193/8192"),
            board(0, counters="0  0/0 0/0"),
            board(0, counters="101 0/0 0/8192"),
        ):
            with self.subTest(invalid=invalid):
                self.run_mock.side_effect = [
                    response(invalid + board(3)),
                    response(TOPO),
                ]
                unknown, valid = self.snapshot()["devices"]
                self.assertNotIn("free_memory_mb", unknown)
                self.assertNotIn("utilization_percent", unknown)
                self.assertEqual(valid["free_memory_mb"], 6144)

    def test_topology_failure_retains_observations(self):
        for outcome in (
            subprocess.TimeoutExpired("npu-smi", 1),
            subprocess.CalledProcessError(1, ["npu-smi"]),
            response(TOPO.replace("NPU7    NPU0", "NPU0    NPU0")),
            response(TOPO.replace("PIX     X", "PIX     PIX")),
            response(TOPO.replace("X      HCCS", "X")),
            response(""),
        ):
            with self.subTest(outcome=outcome):
                self.run_mock.side_effect = [response(TABLE), outcome]
                rows = self.snapshot()["devices"]
                self.assertEqual([row["links"] for row in rows], [{}, {}])
                self.assertEqual(rows[0]["free_memory_mb"], 6144)

    def test_asymmetric_links_are_not_mirrored(self):
        self.run_mock.side_effect = [
            response(TABLE),
            response(TOPO.replace("PHB     HCCS", "PHB     SYS")),
        ]
        first, second = self.snapshot()["devices"]
        self.assertEqual(first["links"], {"3": "HCCS"})
        self.assertEqual(second["links"], {})

    def test_missing_or_failed_inventory_is_retryable(self):
        for outcome in (
            subprocess.TimeoutExpired("npu-smi", 3),
            subprocess.CalledProcessError(1, ["npu-smi"]),
            OSError("driver unavailable"),
            response("unrecognized report"),
        ):
            with self.subTest(outcome=outcome):
                self.run_mock.side_effect = [outcome]
                with self.assertRaises(AdapterError) as caught:
                    self.snapshot()
                self.assertEqual(caught.exception.code, "RESOURCE_UNAVAILABLE")
                self.assertTrue(caught.exception.retryable)

    def test_unavailable_and_duplicate_requests_do_not_query(self):
        for invalid in (["4"], ["0", "0"]):
            with self.assertRaises(AdapterError):
                self.snapshot(invalid)
        self.run_mock.assert_not_called()
