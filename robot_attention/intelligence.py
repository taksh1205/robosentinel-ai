"""Video-disjoint calibration, evidence retrieval and temporal event aggregation."""

from collections import defaultdict

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score

from .neural import fit, predict


def validate_splits(*splits):
    seen = set()
    for rows in splits:
        ids = {r.video_id for r in rows}
        if not ids or "" in ids or seen & ids:
            raise ValueError("Nonempty video-disjoint splits required")
        seen |= ids
        if len({r.hazard for r in rows}) != 2:
            raise ValueError("Both classes required in each split")


def logits(scores):
    p = np.clip(scores, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def experiment(train, calibration, test, epochs=100):
    validate_splits(train, calibration, test)
    priors, models = fit(train, epochs=epochs)
    cp = predict(calibration, priors, models)
    tp = predict(test, priors, models)
    calibrator = LogisticRegression().fit(
        logits([p["score"] for p in cp]), [r.hazard for r in calibration]
    )
    raw = np.array([p["score"] for p in tp])
    calibrated = calibrator.predict_proba(logits(raw))[:, 1]
    y = np.array([r.hazard for r in test])
    reference = predict(train, priors, models)
    keys = list(reference[0]["evidence"])
    bank = np.array([[p["evidence"][k] for k in keys] for p in reference])
    scale = np.maximum(bank.std(0), 1e-6)
    for p, q in zip(tp, calibrated):
        p["calibrated_score"] = float(q)
        p["review"] = bool(p["review"] or abs(q - 0.5) < 0.2)
        vec = np.array([p["evidence"][k] for k in keys])
        distances = np.linalg.norm((bank - vec) / scale, axis=1)
        p["similar_training_objects"] = [
            {
                **{k: reference[i][k] for k in ("video_id", "frame_id", "object_id", "category")},
                "distance": float(distances[i]),
            }
            for i in np.argsort(distances, kind="stable")[:3]
        ]
    return {
        "scope": "experimental object-level scores; calibration not a safety guarantee",
        "split_videos": [len({r.video_id for r in s}) for s in (train, calibration, test)],
        "raw_brier": float(brier_score_loss(y, raw)),
        "calibrated_brier": float(brier_score_loss(y, calibrated)),
        "average_precision": float(average_precision_score(y, calibrated)),
        "f1": float(f1_score(y, calibrated >= 0.5)),
        "review_fraction": float(np.mean([p["review"] for p in tp])),
        "predictions": tp,
        "events": events(tp),
    }


def events(predictions, threshold=0.5):
    """Consecutive observed frames per track; input must be chronological."""
    tracks = defaultdict(list)
    for p in predictions:
        tracks[(p["video_id"], p["object_id"])].append(p)
    out = []
    for (video, obj), rows in tracks.items():
        run = []
        for p in rows + [None]:
            if p is not None and p["calibrated_score"] >= threshold:
                run.append(p)
                continue
            if run:
                out.append(
                    {
                        "video_id": video,
                        "object_id": obj,
                        "start_frame": run[0]["frame_id"],
                        "end_frame": run[-1]["frame_id"],
                        "observations": len(run),
                        "peak_score": max(x["calibrated_score"] for x in run),
                        "review": any(x["review"] for x in run),
                    }
                )
                run = []
    return out
