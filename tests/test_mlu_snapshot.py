import subprocess
import unittest
from unittest.mock import patch

from model_evaluation.adapters.device.mlu import impl as mlu
from model_evaluation.core.placement_candidates import ranked_candidates
from model_evaluation.sdk.runtime import AdapterError


def card(ident):
    return f"""Card {ident}
    Driver                          : v6.5.42
    Health State
        Device                      : Good
        Driver                      : Running
    Utilization
        Image Codec 0               : 0 %
        Video Decoder 0             : 0 %
        MLU Average                 : 0 %
        MLU 0-3                     : 0 % 0 % 0 % 0 %
        MLU 4-7                     : 0 % 0 % 0 % 0 %
        idle                        : 8
        busy                        : 0
        Tensor Average              : 0 %
        MLU Activity                : 0 %
    Physical Memory Usage
        Total                       : 81920 MiB
        Used                        : 12232 MiB
        Reserved                    : 1174 MiB
        Free                        : 68514 MiB
    Global Memory                   : 81920 MiB
    Virtual Memory Usage
        Total                       : 1048576 MiB
        Used                        : 10240 MiB
        Free                        : 1038336 MiB
    Device System Memory Usage
        Total                       : 623868 KB
        Used                        : 358656 KB
        Free                        : 265212 KB
"""


class MLUSnapshotTests(unittest.TestCase):
    def setUp(self):
        for obj, name, value in (
            (mlu, "_ids", ["0", "3"]),
            (mlu.shutil, "which", "cnmon"),
            (mlu.subprocess, "run", None),
        ):
            mocked = patch.object(obj, name, return_value=value)
            setattr(self, name + "_mock", mocked.start())
            self.addCleanup(mocked.stop)

    def snapshot(self, raw="", ids=("3", "0")):
        self.run_mock.return_value = subprocess.CompletedProcess([], 0, raw)
        return mlu.snapshot({"requested_devices": list(ids)}, {"timeout_seconds": 3})

    def test_selects_physical_counters_by_id_without_assuming_links(self):
        result = self.snapshot(
            card(0)
            + card(1)
            + card(3).replace("12232", "12231").replace("68514", "68515")
        )
        self.assertEqual(result["vendor"], "cambricon")
        first, second = result["devices"]
        self.assertEqual((first["id"], first["free_memory_mb"]), ("3", 68515))
        self.assertEqual(
            second,
            {
                "id": "0",
                "name": "Cambricon MLU",
                "health": "OK",
                "utilization_percent": 0,
                "total_memory_mb": 81920,
                "used_memory_mb": 12232,
                "free_memory_mb": 68514,
                "memory_bytes": 81920 * 1024**2,
                "links": {},
            },
        )
        self.run_mock.assert_called_once_with(
            ["cnmon", "info", "-c", "3,0", "-m", "-u"],
            text=True,
            capture_output=True,
            check=True,
            timeout=3,
        )
        policy = {"single_fraction": 0.7, "dual_fraction": 0.4, "required_link": "MLK1"}
        self.assertEqual(
            ranked_candidates(["0", "3"], [result, result], policy), [["3"], ["0"]]
        )

    def test_invalid_evidence_does_not_promote_a_device(self):
        for old, new in (
            ("Good", "Critical"),
            ("Running", "Stopped"),
            ("Health State", "Unknown"),
            ("Physical Memory Usage", "Unavailable"),
            ("68514 MiB", "68514 MB"),
            ("68514 MiB", "N/A"),
            ("68514 MiB", "68515 MiB"),
            ("1174 MiB", "-1174 MiB"),
            ("Reserved", "Unknown"),
            (
                "Free                        : 68514 MiB",
                "Free : 68514 MiB\n        Free : 68514 MiB",
            ),
            ("MLU Activity", "Missing"),
            ("Tensor Average", "Missing"),
            ("MLU Average", "Missing"),
            ("0 % 0 % 0 % 0 %", "0 % 0 % 0 %"),
            ("MLU 4-7", "MLU 3-6"),
            ("busy                        : 0", "busy : 1"),
            ("0 %", "101 %"),
        ):
            with self.subTest(old=old, new=new):
                bad, good = self.snapshot(card(3).replace(old, new) + card(0))[
                    "devices"
                ]
                self.assertNotIn("health", bad)
                self.assertNotIn("free_memory_mb", bad)
                self.assertEqual(good["health"], "OK")

    def test_activity_in_any_counter_prevents_idle_placement(self):
        for name in (
            "MLU Average",
            "MLU Activity",
            "Tensor Average",
            "MLU 4-7",
            "Image Codec 0",
            "Video Decoder 0",
        ):
            raw = "\n".join(
                line.replace("0 %", "7 %", 1) if line.strip().startswith(name) else line
                for line in card(0).splitlines()
            )
            with self.subTest(name=name):
                (row,) = self.snapshot(raw, ids=())["devices"]
                self.assertEqual(row["utilization_percent"], 7)

    def test_missing_or_duplicate_cards_are_not_filled_from_other_rows(self):
        for raw in (card(0), card(3) + card(0) + card(3)):
            missing, good = self.snapshot(raw)["devices"]
            self.assertNotIn("utilization_percent", missing)
            self.assertEqual(good["free_memory_mb"], 68514)

    def test_probe_does_not_require_the_snapshot_tool(self):
        self.which_mock.return_value = None
        self.assertEqual(
            mlu.probe({}, {})["devices"], [{"id": "0", "name": "Cambricon MLU"}]
        )
        self.which_mock.assert_not_called()
        with self.assertRaises(AdapterError) as caught:
            self.snapshot()
        self.assertEqual(caught.exception.code, "DEPENDENCY_MISSING")
        self.run_mock.assert_not_called()

    def test_rejects_missing_and_duplicate_requests_before_query(self):
        for ids in (["7"], ["3", "3"]):
            with self.assertRaises(AdapterError):
                self.snapshot(ids=ids)
        self.run_mock.assert_not_called()

    def test_failed_query_is_retryable(self):
        for failure in (
            subprocess.TimeoutExpired("cnmon", 3),
            subprocess.CalledProcessError(1, ["cnmon"]),
            OSError("unavailable"),
            UnicodeError("invalid output"),
            None,
        ):
            with self.subTest(failure=failure):
                self.run_mock.side_effect = failure
                with self.assertRaises(AdapterError) as caught:
                    self.snapshot("unrecognized output")
                self.assertTrue(caught.exception.retryable)
                self.assertEqual(caught.exception.code, "RESOURCE_UNAVAILABLE")
