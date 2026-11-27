"""Frozen synthetic distribution-shift stress test; no tuning on test scenarios."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from visual_memory_demo import samples

from robot_attention.conformal import NormalCalibrator
from robot_attention.outputs import results_dir
from robot_attention.review_model import fit, score
from robot_attention.visual_memory import Memory, embed, train


def shifted(seed, n, kind):
    images, labels = samples(seed, n)
    rng = np.random.default_rng(seed + 10000)
    for i, im in enumerate(images):
        if kind == "lighting":
            images[i] = np.clip(im.astype(float) * 0.45 + 35, 0, 255).astype(np.uint8)
        elif kind == "blur":
            images[i] = cv2.GaussianBlur(im, (7, 7), 2)
        elif kind == "unseen_triangle" and labels[i]:
            im = rng.integers(0, 50, (64, 64, 3), dtype=np.uint8)
            x, z = map(int, rng.integers(8, 45, 2))
            cv2.fillConvexPoly(
                im, np.array([[x, z + 12], [x + 6, z], [x + 12, z + 12]]), (180, 210, 150)
            )
            images[i] = im
    return images, labels


def main():
    torch.set_num_threads(2)
    a, y = samples(9101, 320)
    r, _ = samples(9102, 160)
    c, _ = samples(9103, 200)
    encoder, _ = train(a, y, epochs=30)
    classifier = fit(a, y, epochs=15)
    memory = Memory(embed(encoder, r[::2]), [str(i) for i in range(80)])

    def novelty(images):
        return np.array([memory.query(v, 1)[0]["distance"] for v in embed(encoder, images)])

    nc = NormalCalibrator(novelty(c[::2]))
    cc = NormalCalibrator(score(classifier, c[::2]))
    report = {
        "scope": "Frozen generated shape stress test; not robot footage. No test-set threshold adjustment.",
        "alpha": 0.05,
        "train_count": 320,
        "reference_count": 80,
        "calibration_count": 100,
        "scenarios": {},
    }
    for i, kind in enumerate(["in_distribution", "lighting", "blur", "unseen_triangle"]):
        t, z = shifted(9200 + i, 200, kind)
        labels = np.asarray(z)
        p = np.array([nc.pvalue(v) for v in novelty(t)])
        q = np.array([cc.pvalue(v) for v in score(classifier, t)])
        results = {}
        for name, s, flags in [
            ("novelty", -p, p <= 0.025),
            ("known_class", -q, q <= 0.025),
            ("combined", -np.minimum(p, q), np.minimum(p, q) <= 0.025),
        ]:
            results[name] = {
                "recall": float(flags[labels == 1].mean()),
                "normal_review_rate": float(flags[labels == 0].mean()),
                "average_precision": float(average_precision_score(labels, s)),
                "roc_auc": float(roc_auc_score(labels, s)),
            }
        report["scenarios"][kind] = results
    out = results_dir() / "shift"
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps(report, indent=2))


def mitigation():
    torch.set_num_threads(2)
    kinds = ["in_distribution", "lighting", "blur"]
    a = []
    y = []
    c = []
    for i, k in enumerate(kinds):
        images, labels = shifted(10100 + i, 160, k)
        a.extend(images)
        y.extend(labels)
        images, labels = shifted(10200 + i, 200, k)
        c.extend(images[::2])
    model = fit(a, y, epochs=20)
    cal = NormalCalibrator(score(model, c))
    results = {}
    for i, k in enumerate(kinds + ["unseen_triangle"]):
        t, z = shifted(10300 + i, 200, k)
        labels = np.asarray(z)
        raw = score(model, t)
        flags = np.array([cal.review(v, 0.025) for v in raw])
        results[k] = {
            "recall": float(flags[labels == 1].mean()),
            "normal_review_rate": float(flags[labels == 0].mean()),
            "average_precision": float(average_precision_score(labels, raw)),
            "roc_auc": float(roc_auc_score(labels, raw)),
        }
    path = results_dir() / "shift/report.json"
    report = json.loads(path.read_text())
    report["mitigation"] = {
        "scope": "Augmented supervised training and pooled normal calibration; different seeds from initial stress test, not a paired comparison. No per-domain or video-wide guarantee.",
        "training_count": len(a),
        "calibration_count": len(c),
        "channel_alpha": 0.025,
        "scenarios": results,
    }
    path.write_text(json.dumps(report, indent=2, allow_nan=False))
    print(results)


if __name__ == "__main__":
    main()
    mitigation()
