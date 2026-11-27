"""Offline, source-only correctness and research-leakage tests."""

import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from robot_attention.core import Observation, ReferenceCounts, score_observation, select_objects
from robot_attention.evaluate import VARIANTS, ablate, load_observations


def obs(video, frame, oid, cat="person", ctx="street", x=0.5, y=0.5, hazard=False):
    return Observation(frame, oid, cat, ctx, x, y, 0.5, 0.5, hazard, video)


class AttentionTests(unittest.TestCase):
    def setUp(self):
        self.train = [
            obs("train", "a", "1", hazard=True),
            obs("train", "a", "2", "tree", x=1),
            obs("train", "b", "3", "tree", x=0.9),
            obs("train", "b", "4", "person", hazard=True),
        ]
        self.priors = ReferenceCounts.fit(self.train)

    def test_distance_monotonic(self):
        near = score_observation(obs("test", "f", "n", x=0.51), self.priors)
        far = score_observation(obs("test", "f", "f", x=1, y=1), self.priors)
        self.assertGreater(near["relevance"], far["relevance"])

    def test_no_attention_is_uniform(self):
        a = score_observation(
            obs("test", "f", "n", x=0.5), self.priors, relevance=False, group=False, context=False
        )
        b = score_observation(
            obs("test", "f", "f", "tree", x=1, y=1),
            self.priors,
            relevance=False,
            group=False,
            context=False,
        )
        self.assertEqual(a["attention_score"], 1.0)
        self.assertEqual(b["attention_score"], 1.0)

    def test_rare_or_unknown_category_is_finite(self):
        for o in [obs("test", "f", "x", "unknown", "other"), obs("test", "f", "y", "tree")]:
            self.assertTrue(
                all(math.isfinite(v) for v in score_observation(o, self.priors).values())
            )

    def test_invalid_geometry_rejected(self):
        for x in [-0.1, 1.1, float("nan"), float("inf")]:
            with self.assertRaises(ValueError):
                obs("test", "f", "x", x=x)

    def test_deterministic_rank_and_tie(self):
        objects = [obs("test", "f", "b"), obs("test", "f", "a")]
        result = select_objects(
            objects, self.priors, top_k=1, relevance=False, group=False, context=False
        )
        self.assertEqual(result[0][0].object_id, "a")

    def test_positive_alpha_required(self):
        with self.assertRaises(ValueError):
            score_observation(obs("test", "f", "a"), self.priors, alpha=0)

    def test_bad_k_rejected(self):
        with self.assertRaises(ValueError):
            select_objects([], self.priors, top_k=0)

    def test_leakage_same_video_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "leakage"):
            ablate(self.train, [obs("train", "other-frame", "x")])

    def test_missing_video_id_rejected(self):
        sample = Observation("f", "x", "tree", "street", 0.5, 0.5, 0.5, 0.5)
        with self.assertRaisesRegex(ValueError, "video_id"):
            ablate(self.train, [sample])

    def test_separate_video_splits_run_all_ablation_modes(self):
        result = ablate(
            self.train, [obs("test", "f", "a", hazard=True), obs("test", "f", "b", "tree")], top_k=1
        )
        self.assertEqual(set(result["variants"]), set(VARIANTS))
        self.assertEqual(result["n_test_frames"], 1)
        for v in result["variants"].values():
            self.assertEqual(v["selected"], 1)
            self.assertEqual(v["labeled_hazards"], 1)
            self.assertLessEqual(v["precision_at_k"], 1)

    def test_zero_positives_yields_undefined_recall_not_fake_zero(self):
        data = ablate(self.train, [obs("test", "f", "a", "tree")], top_k=1)
        self.assertIsNone(data["variants"]["full_attention"]["recall_at_k"])

    def test_training_only_label_dependency(self):
        one = obs("test", "f", "a", hazard=False)
        two = obs("test", "f", "a", hazard=True)
        self.assertEqual(score_observation(one, self.priors), score_observation(two, self.priors))

    def test_json_schema_rejects_nonlist(self):
        with TemporaryDirectory() as td:
            path = Path(td) / "invalid.json"
            path.write_text("{}")
            with self.assertRaises(ValueError):
                load_observations(path)

    def test_empty_train_rejected(self):
        with self.assertRaises(ValueError):
            ReferenceCounts.fit([])

    def test_two_frames_have_independent_top_k(self):
        test = [
            obs("test", "f1", "a", hazard=True),
            obs("test", "f1", "b", "tree"),
            obs("test", "f2", "a", hazard=False),
            obs("test", "f2", "b", "tree", hazard=True),
        ]
        result = ablate(self.train, test, top_k=1)
        self.assertEqual(result["n_test_frames"], 2)
        self.assertEqual(result["variants"]["full_attention"]["selected"], 2)


if __name__ == "__main__":
    unittest.main()
