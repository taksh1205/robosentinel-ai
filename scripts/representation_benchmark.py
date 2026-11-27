"""Compare pixels, learned CNN and optional local DINOv2 on fixed synthetic splits."""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from visual_memory_demo import samples

from robot_attention.conformal import NormalCalibrator
from robot_attention.outputs import results_dir
from robot_attention.visual_memory import Memory, embed, train


def pixels(images):
    x = np.stack([cv2.resize(im, (16, 16)).reshape(-1) for im in images]).astype(float)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def evaluate(encode, reference, calibration, test, labels):
    start = time.perf_counter()
    ref = encode(reference)
    cal = encode(calibration)
    vec = encode(test)
    memory = Memory(ref, [str(i) for i in range(len(ref))])

    def score(vs):
        return [memory.query(v, 1)[0]["distance"] for v in vs]

    calibrator = NormalCalibrator(score(cal))
    scores = score(vec)
    flags = np.array([calibrator.review(s, 0.05) for s in scores])
    y = np.asarray(labels)
    return dict(
        average_precision=float(average_precision_score(y, scores)),
        roc_auc=float(roc_auc_score(y, scores)),
        normal_review_rate=float(flags[y == 0].mean()),
        anomaly_review_rate=float(flags[y == 1].mean()),
        seconds=time.perf_counter() - start,
        dimensions=ref.shape[1],
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dinov2")
    args = p.parse_args()
    torch.set_num_threads(2)
    a, y = samples(1, 160)
    r, _ = samples(101, 160)
    c, _ = samples(102, 160)
    t, z = samples(103, 160)
    model, _ = train(a, y, epochs=60)
    report = {
        "scope": "Generated shapes only; no real robot performance claims",
        "seeds": {"train": 1, "reference": 101, "calibration": 102, "test": 103},
        "reference_count": 80,
        "calibration_count": 80,
        "test_count": 160,
        "alpha": 0.05,
        "methods": {},
    }
    methods = {"pixels": pixels, "cnn": lambda images: embed(model, images)}
    if args.dinov2:
        from robot_attention.pretrained import DinoEncoder

        methods["dinov2"] = DinoEncoder(args.dinov2).encode
    for name, encode in methods.items():
        report["methods"][name] = evaluate(encode, r[::2], c[::2], t, z)
    out = results_dir() / "representation"
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
