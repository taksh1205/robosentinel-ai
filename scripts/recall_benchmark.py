"""Frozen fresh synthetic splits; compare review at equal nominal normal-review budget."""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from visual_memory_demo import samples

from robot_attention.conformal import NormalCalibrator
from robot_attention.outputs import results_dir
from robot_attention.review_model import fit, score
from robot_attention.visual_memory import Memory, embed, train


def metrics(calibration, test, labels):
    y = np.asarray(labels)
    s = np.asarray(test)
    c = NormalCalibrator(calibration)
    return {
        "average_precision": float(average_precision_score(y, s)),
        "roc_auc": float(roc_auc_score(y, s)),
        "operating_points": {
            str(a): {
                "normal_review_rate": float(np.mean([c.review(v, a) for v in s[y == 0]])),
                "anomaly_recall": float(np.mean([c.review(v, a) for v in s[y == 1]])),
            }
            for a in (0.05, 0.10, 0.20)
        },
    }


def main():
    torch.set_num_threads(2)
    a, y = samples(301, 640)
    r, _ = samples(302, 320)
    c, _ = samples(303, 400)
    t, z = samples(304, 400)
    old, head = train(a, y, epochs=60)
    memory = Memory(embed(old, r[::2]), [str(i) for i in range(160)])

    def novelty(images):
        return [memory.query(v, 1)[0]["distance"] for v in embed(old, images)]

    def logits(images):
        from robot_attention.visual_memory import tensor

        with torch.inference_mode():
            p = head(old(tensor(images)))
            return (p[:, 1] - p[:, 0]).numpy()

    model = fit(a, y)
    methods = {
        "nearest_normal": novelty,
        "original_supervised_head": logits,
        "translation_invariant_supervised": lambda x: score(model, x),
    }
    report = {
        "scope": "Synthetic shape classification only; supervised models see labeled anomaly shapes during training. Not zero-shot or real-world validation.",
        "seeds": {"train": 301, "reference": 302, "calibration": 303, "test": 304},
        "counts": {"train": 640, "reference_normal": 160, "calibration_normal": 200, "test": 400},
        "methods": {},
    }
    for name, fn in methods.items():
        start = time.perf_counter()
        report["methods"][name] = metrics(fn(c[::2]), fn(t), z)
        report["methods"][name]["inference_seconds"] = time.perf_counter() - start
    out = results_dir() / "recall"
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
