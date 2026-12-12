"""Checks for the Development-only glass replay. No camera or model access."""

import unittest

from replay_glass_direction import summarize, tier


class GlassReplayTest(unittest.TestCase):
    def test_caution_then_high_and_reset(self):
        self.assertEqual(tier(False, 0.10, 0), "NONE")
        self.assertEqual(tier(True, 0.10, 0.10), "HIGH")
        self.assertEqual(tier(True, 0.10, 0.09), "CAUTION")
        self.assertEqual(tier(True, 0.09, 0.09), "NONE")
        self.assertEqual(tier(False, 0.8, 0.8), "NONE")

    def test_empty_cone_is_not_a_hit(self):
        counts = summarize(
            [
                {
                    "case": "empty",
                    "gate": "cone",
                    "head": "G2",
                    "n": 0,
                    "p50": 0,
                    "p70": 0,
                    "frame": 27,
                    "tier": "NONE",
                }
            ]
        )["empty/cone/G2"]
        self.assertEqual(
            (counts["p50_hits"], counts["p70_hits"], counts["confirmed"]), (0, 0, 0)
        )

    def test_sparse_frames_are_not_confirmed_negatives(self):
        rows = [
            {
                "case": "street",
                "gate": "box",
                "head": "G31",
                "n": 120,
                "p50": 12,
                "p70": 1,
                "frame": f,
                "tier": "NOT_EVALUABLE",
            }
            for f in (162, 168)
        ]
        counts = summarize(rows)["street/box/G31"]
        self.assertEqual(counts["p50_hits"], 2)
        self.assertIsNone(counts["confirmed"])
        self.assertIsNone(counts["high"])
        self.assertIsNone(counts["first_confirmation"])

    def test_counts_are_frames_not_episodes(self):
        states = ["NONE", "CAUTION", "HIGH", "HIGH"]
        rows = [
            {
                "case": "front",
                "gate": "cone",
                "head": "G2",
                "n": 50,
                "p50": 7,
                "p70": 6 if f >= 2 else 0,
                "frame": f,
                "tier": value,
            }
            for f, value in enumerate(states)
        ]
        counts = summarize(rows)["front/cone/G2"]
        self.assertEqual(
            (counts["frames"], counts["confirmed"], counts["high"]), (4, 3, 2)
        )
        self.assertEqual(counts["first_confirmation"], 1)


if __name__ == "__main__":
    unittest.main()
