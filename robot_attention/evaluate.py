"""Evaluate attention as *object triage*, not as anomaly classification accuracy."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from .core import Observation, ReferenceCounts, select_objects

VARIANTS = {
    "no_attention": {"relevance": False, "group": False, "context": False},
    "relevance_only": {"relevance": True, "group": False, "context": False},
    "group_only": {"relevance": False, "group": True, "context": False},
    "context_only": {"relevance": False, "group": False, "context": True},
    "full_attention": {"relevance": True, "group": True, "context": True},
}


def load_observations(path: Path) -> list[Observation]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("Expected a JSON list of object observations")
    return [Observation(**row) for row in data]


def ablate(training: list[Observation], test: list[Observation], *, top_k: int = 2) -> dict:
    if not training or not test:
        raise ValueError("Both training and test observations required")
    train_videos = {o.video_id for o in training}
    test_videos = {o.video_id for o in test}
    if not all(train_videos) or not all(test_videos):
        raise ValueError("Every observation needs a nonempty video_id to audit leakage")
    overlap = train_videos & test_videos
    if overlap:
        raise ValueError(f"Video-level train/test leakage: {sorted(overlap)}")
    priors = ReferenceCounts.fit(training)
    frames = defaultdict(list)
    for obs in test:
        frames[(obs.video_id, obs.frame_id)].append(obs)
    report = {
        "task": "ranked annotated object triage, not video anomaly detection",
        "n_train": len(training),
        "n_test": len(test),
        "n_test_frames": len(frames),
        "top_k": top_k,
        "variants": {},
    }
    for name, flags in VARIANTS.items():
        selected, correct, total_positive = 0, 0, 0
        per_frame = []
        for (vid, fid), objs in sorted(frames.items()):
            best = select_objects(objs, priors, top_k=top_k, **flags)
            selected += len(best)
            correct += sum(o.hazard for o, _ in best)
            total_positive += sum(o.hazard for o in objs)
            per_frame.append(
                {"video_id": vid, "frame_id": fid, "selected": [o.object_id for o, _ in best]}
            )
        report["variants"][name] = {
            "precision_at_k": correct / selected if selected else None,
            "recall_at_k": correct / total_positive if total_positive else None,
            "selected": selected,
            "hazards_selected": correct,
            "labeled_hazards": total_positive,
            "frames": per_frame,
        }
    return report
