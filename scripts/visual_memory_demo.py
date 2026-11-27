"""Synthetic pixel experiment with separate random seeds per split."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from robot_attention.outputs import results_dir
from robot_attention.visual_memory import Memory, embed, train


def samples(seed, n):
    rng = np.random.default_rng(seed)
    images = []
    labels = []
    for i in range(n):
        y = i % 2
        im = rng.integers(0, 50, (64, 64, 3), dtype=np.uint8)
        x = int(rng.integers(8, 45))
        z = int(rng.integers(8, 45))
        color = tuple(int(v) for v in rng.integers(120, 240, 3))
        if y:
            cv2.rectangle(im, (x, z), (x + 12, z + 12), color, -1)
        else:
            cv2.circle(im, (x + 6, z + 6), 7, color, -1)
        images.append(im)
        labels.append(y)
    return images, labels


def main():
    torch.set_num_threads(2)
    a, y = samples(1, 160)
    b, t = samples(2, 80)
    model, head = train(a, y, epochs=60)
    av = embed(model, a)
    bv = embed(model, b)
    memory = Memory(av[::2], [f"train-{i}" for i in range(0, len(a), 2)])
    matches = [memory.query(v) for v in bv]
    scores = [m[0]["distance"] for m in matches]
    r = {
        "scope": "Synthetic shape discrimination; not robot anomaly accuracy",
        "train_images": len(a),
        "test_images": len(b),
        "average_precision": average_precision_score(t, scores),
        "roc_auc": roc_auc_score(t, scores),
        "examples": [{"label": int(t[i]), "neighbors": matches[i]} for i in range(6)],
    }
    out = results_dir() / "visual_memory"
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(r, indent=2))
    print(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()
