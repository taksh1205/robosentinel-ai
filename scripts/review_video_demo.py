"""Independent generated video test including MJPEG compression in calibration and test."""

import json
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from visual_memory_demo import samples

from robot_attention.outputs import results_dir
from robot_attention.review_model import fit
from robot_attention.review_video import analyze_review_video
from robot_attention.visual_memory import train


def video(path, images):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 64))
    if not writer.isOpened():
        raise RuntimeError("Video encoder unavailable")
    try:
        for im in images:
            writer.write(im)
    finally:
        writer.release()
    cap = cv2.VideoCapture(str(path))
    decoded = []
    try:
        while True:
            ok, im = cap.read()
            if not ok:
                break
            decoded.append(im)
    finally:
        cap.release()
    if len(decoded) != len(images):
        raise RuntimeError("Unexpected decode length")
    return decoded


def main():
    torch.set_num_threads(2)
    a, y = samples(801, 640)
    r, _ = samples(802, 320)
    c, _ = samples(803, 400)
    t, z = samples(804, 400)
    encoder, _ = train(a, y, epochs=60)
    classifier = fit(a, y)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        refs = video(tmp / "refs.avi", r[::2])
        cal = video(tmp / "cal.avi", c[::2])
        video(tmp / "test.avi", t)
        start = time.perf_counter()
        report = analyze_review_video(
            tmp / "test.avi", encoder, classifier, refs, cal, max_frames=400
        )
        elapsed = time.perf_counter() - start
    labels = np.asarray(z)
    frames = report["frames"]
    metrics = {}
    for name, values, flags in [
        (
            "novelty",
            [f["novelty"] for f in frames],
            ["novelty" in f["review_channels"] for f in frames],
        ),
        (
            "known_class",
            [f["known_class_logit"] for f in frames],
            ["known_class" in f["review_channels"] for f in frames],
        ),
        (
            "combined",
            [-min(f["novelty_pvalue"], f["known_class_pvalue"]) for f in frames],
            [f["review"] for f in frames],
        ),
    ]:
        flags = np.asarray(flags)
        metrics[name] = {
            "average_precision": float(average_precision_score(labels, values)),
            "roc_auc": float(roc_auc_score(labels, values)),
            "recall": float(flags[labels == 1].mean()),
            "normal_review_rate": float(flags[labels == 0].mean()),
        }
    report.update(
        benchmark={
            "scope": "Generated shapes with independent seeds and video compression; not real-world performance or temporal generalization.",
            "seeds": [801, 802, 803, 804],
            "metrics": metrics,
            "analysis_seconds_including_calibration": elapsed,
            "frames_per_second_including_calibration": len(frames) / elapsed,
        }
    )
    out = results_dir() / "review_video"
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(report["benchmark"])


if __name__ == "__main__":
    main()
