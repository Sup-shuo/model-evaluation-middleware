import unittest
from copy import deepcopy

from model_evaluation.core.placement_candidates import ranked_candidates

SINGLE = {"single_fraction": 0.7, "reserve_mib": 0}
DUAL = {**SINGLE, "dual_fraction": 0.4, "required_link": "HCCS"}


def card(key, free=80, total=100, peers=()):
    return {
        "id": key,
        "total_memory_mb": total,
        "free_memory_mb": free,
        "used_memory_mb": total - free,
        "utilization_percent": 0.0,
        "health": "OK",
        "links": dict.fromkeys(peers, "HCCS"),
    }


def frame(*devices):
    return {"vendor": "example", "devices": list(devices)}


class PlacementCandidatesTests(unittest.TestCase):
    def test_pool_order_breaks_ties_and_inputs_are_unchanged(self):
        pool = ["3", "1", "3", "2"]
        first = frame(*(card(i, peers=pool) for i in ["2", "1", "3", "4"]))
        second = frame(*(card(i, peers=pool) for i in ["4", "3", "1", "2"]))
        args = (pool, [first, second], DUAL.copy())
        original = deepcopy(args)
        self.assertEqual(
            ranked_candidates(*args),
            [["3"], ["1"], ["2"], ["3", "1"], ["3", "2"], ["1", "2"]],
        )
        self.assertEqual(args, original)

    def test_worst_frame_and_weaker_peer_determine_rank_per_width(self):
        pool = ["2", "0", "1"]
        frames = [
            frame(*(card(i, n, peers=pool) for i, n in zip(pool, sizes)))
            for sizes in [(100, 90, 80), (60, 70, 90)]
        ]
        self.assertEqual(
            ranked_candidates(pool, frames, DUAL),
            [["1"], ["0"], ["0", "1"], ["2", "0"], ["2", "1"]],
        )
        self.assertEqual(ranked_candidates(pool, frames, SINGLE), [["1"], ["0"]])

    def test_rank_by_remaining_memory_instead_of_free_memory(self):
        samples = [frame(card("large", 141, 200), card("small", 80))]
        self.assertEqual(
            ranked_candidates(["large", "small"], samples, SINGLE),
            [["small"], ["large"]],
        )

    def test_default_reserve_and_ceiling_are_per_device(self):
        # ceil(20001 * 0.5) + 8192 = 18193.
        samples = [frame(card("0", 18192, 20001), card("1", 18193, 20001))]
        self.assertEqual(
            ranked_candidates(["0", "1"], samples, {"single_fraction": 0.5}),
            [["1"]],
        )
        self.assertEqual(
            ranked_candidates(
                ["0"], [frame(card("0", 7))], dict(SINGLE, single_fraction=0.07)
            ),
            [["0"]],
        )

    def test_each_peer_must_fit_without_pooling_memory_and_match_capacity(self):
        for right in (card("1", 39, peers=["0"]), card("1", 60, 101, ["0"])):
            with self.subTest(right=right):
                samples = [frame(card("0", 69, peers=["1"]), right)]
                self.assertEqual(ranked_candidates(["0", "1"], samples, DUAL), [])

    def test_reserve_and_ceiling_apply_to_both_members_of_a_pair(self):
        policy = dict(DUAL, reserve_mib=10)
        left = card("0", 60, 101, ["1"])
        exact = frame(left, card("1", 51, 101, ["0"]))
        short = frame(left, card("1", 50, 101, ["0"]))
        self.assertEqual(ranked_candidates(["0", "1"], [exact], policy), [["0", "1"]])
        self.assertEqual(ranked_candidates(["0", "1"], [short, exact], policy), [])

    def test_incomplete_policy_cannot_enable_an_unsafe_fallback(self):
        samples = [frame(card("0", peers=["1"]), card("1", peers=["0"]))]
        for change in (
            {"reserve_mib": False},
            {"single_fraction": float("nan")},
            {"dual_fraction": True},
            {"dual_fraction": float("inf")},
            {"required_link": " "},
        ):
            with self.subTest(change=change):
                self.assertEqual(
                    ranked_candidates(["0", "1"], samples, {**DUAL, **change}), []
                )

    def test_link_must_match_in_both_directions_in_every_frame(self):
        good = frame(card("0", 50, peers=["1"]), card("1", 50, peers=["0"]))
        for side in range(2):
            for links in (None, {}, {"0": "PCIe", "1": "PCIe"}, "HCCS"):
                bad = deepcopy(good)
                bad["devices"][side]["links"] = links
                with self.subTest(side=side, links=links):
                    self.assertEqual(
                        ranked_candidates(["0", "1"], [bad, good], DUAL), []
                    )

    def test_missing_changed_or_duplicate_device_is_excluded_individually(self):
        first = frame(card("0"), card("1"))
        for rows in ([], [card("0", 80, 101)], [card("0"), card("0")]):
            with self.subTest(rows=rows):
                self.assertEqual(
                    ranked_candidates(
                        ["0", "1"], [first, frame(*rows, card("1"))], DUAL
                    ),
                    [["1"]],
                )

    def test_invalid_or_absent_evidence_is_never_assumed_idle(self):
        good = frame(card("0"), card("1"))
        for field, invalid in {
            "total_memory_mb": [None, 0, -1, 100.0, True],
            "used_memory_mb": [None, -1, 21, False, 20.0],
            "free_memory_mb": [None, -1, 101, True, 80.0, float("inf")],
            "utilization_percent": [None, False, "0", -1, 0.1, float("nan")],
            "health": [None, True, "Critical", "unknown"],
            "id": [None, "", 0, False],
        }.items():
            for value in invalid:
                bad = deepcopy(good)
                device = bad["devices"][0]
                if value is None:
                    del device[field]
                else:
                    device[field] = value
                with self.subTest(field=field, value=value):
                    self.assertEqual(
                        ranked_candidates(["0", "1"], [good, bad], SINGLE), [["1"]]
                    )

    def test_missing_frames_and_vendor_drift_fail_closed(self):
        good = frame(card("0"))
        for bad in ({}, frame(), None, {"vendor": "example", "devices": None}):
            self.assertEqual(ranked_candidates(["0"], [good, bad], SINGLE), [])
        for vendor in ("other", None, " ", 1):
            bad = dict(good, vendor=vendor)
            self.assertEqual(ranked_candidates(["0"], [bad, good], SINGLE), [])
        self.assertEqual(ranked_candidates(["0"], [], SINGLE), [])
        self.assertEqual(ranked_candidates([], [good], SINGLE), [])
