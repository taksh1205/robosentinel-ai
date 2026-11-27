"""Evidence-grounded review summaries; never a robot control decision."""

import math


def fuse(report):
    threshold = float(report["threshold"])
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError("Invalid novelty threshold")
    output = []
    for frame in report["frames"]:
        score = float(frame["novelty"])
        if not math.isfinite(score) or score < 0:
            raise ValueError("Invalid novelty score")
        evidence = []
        if score > threshold:
            evidence.append({"kind": "visual_novelty", "score": score, "threshold": threshold})
        for obj in frame["objects"]:
            displacement = obj.get("displacement")
            if displacement is not None and displacement >= 0.05:
                evidence.append(
                    {
                        "kind": "image_plane_motion",
                        "track_id": obj["track_id"],
                        "displacement": displacement,
                    }
                )
        kinds = {e["kind"] for e in evidence}
        output.append(
            {
                "frame": frame["frame"],
                "seconds": frame["seconds"],
                "priority": "elevated" if len(kinds) > 1 else "review" if kinds else "routine",
                "evidence": evidence,
                "semantic_observations": [
                    {
                        "category": o["category"],
                        "confidence": o["detector_confidence"],
                        "track_id": o["track_id"],
                    }
                    for o in frame["objects"]
                    if o.get("detector_confidence") is not None
                ],
                "references": frame.get("reference_matches", []),
            }
        )
    return {
        "scope": "Research review prioritization only; motion and novelty do not establish danger",
        "frames": output,
    }
