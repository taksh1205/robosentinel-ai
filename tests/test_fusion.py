import unittest

from robot_attention.fusion import fuse


class FusionTests(unittest.TestCase):
    def test_joint_evidence(self):
        r = fuse(
            {
                "threshold": 0.2,
                "frames": [
                    {
                        "frame": 0,
                        "seconds": 0,
                        "novelty": 0.3,
                        "objects": [
                            {"track_id": 1, "category": "motion_region", "displacement": 0.1}
                        ],
                    }
                ],
            }
        )
        self.assertEqual(r["frames"][0]["priority"], "elevated")
        self.assertEqual(r["frames"][0]["semantic_observations"], [])

    def test_routine(self):
        self.assertEqual(
            fuse(
                {
                    "threshold": 0.2,
                    "frames": [{"frame": 0, "seconds": 0, "novelty": 0.1, "objects": []}],
                }
            )["frames"][0]["priority"],
            "routine",
        )

    def test_invalid(self):
        with self.assertRaises(ValueError):
            fuse({"threshold": float("nan"), "frames": []})
