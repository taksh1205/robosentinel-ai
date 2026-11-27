"""Paired synthetic comparison and persisted robust video inference demo."""

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from review_video_demo import video
from shift_benchmark import shifted
from sklearn.metrics import average_precision_score, roc_auc_score

from robot_attention.bundle import load_bundle, save_bundle
from robot_attention.conformal import NormalCalibrator
from robot_attention.outputs import results_dir
from robot_attention.review_model import fit, score
from robot_attention.review_video import analyze_review_video
from robot_attention.visual_memory import train


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", type=Path)
    p.add_argument("--demo-video", type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    kinds = ["in_distribution", "lighting", "blur"]
    a = []
    y = []
    c = []
    refs = []
    for i, k in enumerate(kinds):
        x, z = shifted(14100 + i, 160, k)
        a += x
        y += z
        x, _ = shifted(14200 + i, 100, k)
        refs += x[::2]
        x, _ = shifted(14300 + i, 160, k)
        c += x[::2]
    # Match training sample counts; baseline gets independent clean images.
    clean, cy = shifted(14199, 480, "in_distribution")
    baseline = fit(clean, cy, epochs=15)
    robust = fit(a, y, epochs=15)
    encoder, _ = train(a, y, epochs=15)
    report = {
        "scope": "Generated shapes only. Same test images, pooled normal calibration, fixed alpha, epochs and training-set sizes. No real robot accuracy claim.",
        "scenarios": {},
        "alpha": 0.025,
        "training_counts": [480, 480],
        "calibration_count": len(c),
    }
    for i, k in enumerate(kinds + ["unseen_triangle"]):
        x, z = shifted(14400 + i, 200, k)
        z = np.asarray(z)
        report["scenarios"][k] = {}
        for name, m in [("baseline", baseline), ("robust", robust)]:
            raw = score(m, x)
            cal = NormalCalibrator(score(m, c))
            f = np.array([cal.review(s, 0.025) for s in raw])
            report["scenarios"][k][name] = {
                "recall": float(f[z == 1].mean()),
                "normal_review_rate": float(f[z == 0].mean()),
                "average_precision": float(average_precision_score(z, raw)),
                "roc_auc": float(roc_auc_score(z, raw)),
            }
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        b = args.bundle or t / "bundle.npz"
        v = args.demo_video or t / "demo.avi"
        b.parent.mkdir(parents=True, exist_ok=True)
        v.parent.mkdir(parents=True, exist_ok=True)
        refs = video(t / "ref.avi", refs)
        c = video(t / "cal.avi", c)
        save_bundle(b, encoder, robust, refs, c)
        x, z = shifted(14500, 80, "lighting")
        video(v, x)
        loaded = load_bundle(b)
        start = time.perf_counter()
        r = analyze_review_video(v, *loaded, max_frames=80)
        z = np.asarray(z)
        f = np.array([i["review"] for i in r["frames"]])
        report["persisted_video"] = {
            "frames": len(f),
            "recall": float(f[z == 1].mean()),
            "normal_review_rate": float(f[z == 0].mean()),
            "seconds": time.perf_counter() - start,
        }
    out = results_dir() / "paired"
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
