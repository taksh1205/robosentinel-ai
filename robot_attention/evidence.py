"""Grounded review prioritization; not a calibrated hazard classifier."""

import math


def review_evidence(report):
    """Fuse visual novelty and image-plane motion without inventing semantics."""
    threshold = float(report["threshold"])
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError("Invalid novelty threshold")
    rows = []
    for frame in report["frames"]:
        score = float(frame["novelty"])
        if not math.isfinite(score) or score < 0:
            raise ValueError("Invalid novelty score")
        novel = score > threshold
        moving = [
            o
            for o in frame["objects"]
            if o.get("displacement") is not None and o["displacement"] > 0.02
        ]
        evidence = [
            {
                "kind": "visual_novelty",
                "frame": frame["frame"],
                "score": score,
                "threshold": threshold,
            }
        ]
        evidence.extend(
            {
                "kind": "image_plane_motion",
                "frame": frame["frame"],
                "track_id": o["track_id"],
                "displacement": o["displacement"],
            }
            for o in moving
        )
        rows.append(
            {
                "frame": frame["frame"],
                "seconds": frame["seconds"],
                "priority": 2 if novel and moving else int(novel or bool(moving)),
                "evidence": evidence,
                "interpretation": "Review suggested; hazard status unknown"
                if novel or moving
                else "No review signal; safety unknown",
            }
        )
    return sorted(rows, key=lambda r: (-r["priority"], r["frame"]))
