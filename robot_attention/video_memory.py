"""Offline video novelty with reference-only calibration and timestamped evidence."""

import cv2
import numpy as np

from .video import analyze
from .visual_memory import Memory, embed


def score_video(
    path, model, reference_images, calibration_images, *, stride=1, max_frames=300, quantile=0.95
):
    if not 0 < quantile < 1 or len(calibration_images) < 2:
        raise ValueError(
            "Calibration requires at least two independent normal images and a valid quantile"
        )
    memory = Memory(
        embed(model, reference_images), [f"reference-{i}" for i in range(len(reference_images))]
    )
    threshold = float(
        np.quantile(
            [memory.query(v, 1)[0]["distance"] for v in embed(model, calibration_images)], quantile
        )
    )
    report = analyze(path, stride=stride, max_frames=max_frames)
    cap = cv2.VideoCapture(str(path))
    images = []
    wanted = {f["frame"] for f in report["frames"]}
    try:
        for i in range(max(wanted) + 1):
            ok, im = cap.read()
            if not ok:
                raise ValueError("Video changed or could not be decoded twice")
            if i in wanted:
                images.append(im)
    finally:
        cap.release()
    vectors = np.concatenate([embed(model, images[i : i + 32]) for i in range(0, len(images), 32)])
    events = []
    current = None
    for frame, v in zip(report["frames"], vectors):
        matches = memory.query(v)
        score = matches[0]["distance"]
        flagged = score > threshold and not np.isclose(score, threshold, rtol=1e-6, atol=1e-7)
        frame.update(novelty=score, reference_matches=matches, review=flagged)
        if flagged:
            if current is None:
                current = {
                    "start_seconds": frame["seconds"],
                    "end_seconds": frame["seconds"],
                    "peak_novelty": score,
                    "frames": 0,
                }
            current["end_seconds"] = frame["seconds"]
            current["peak_novelty"] = max(current["peak_novelty"], score)
            current["frames"] += 1
        elif current is not None:
            events.append(current)
            current = None
    if current is not None:
        events.append(current)
    report.update(
        scope="Visual novelty relative to reference images; not confirmed hazards or safety decisions",
        threshold=threshold,
        calibration_quantile=quantile,
        events=events,
    )
    return report
