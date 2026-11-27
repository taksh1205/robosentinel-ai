import csv

import cv2
import numpy as np
import pytest
import torch

from robot_attention.external_eval import evaluate, read_manifest
from robot_attention.review_model import fit, score


def test_review_net():
    torch.set_num_threads(2)
    images = [np.full((32, 32, 3), i * 50, np.uint8) for i in range(4)]
    model = fit(images, [0, 1, 0, 1], epochs=1)
    out = score(model, images)
    assert out.shape == (4,) and np.isfinite(out).all()
    with pytest.raises(ValueError):
        fit(images, [0] * 4, epochs=1)


def fixture(tmp_path):
    rows = [
        ("a.png", "a", "reference", "0"),
        ("b.png", "b", "calibration", "0"),
        ("c.png", "c", "test", "0"),
        ("d.png", "c", "test", "1"),
    ]
    for i, row in enumerate(rows):
        cv2.imwrite(str(tmp_path / row[0]), np.full((8, 8, 3), 255 if i == 3 else 0, np.uint8))
    return rows


def write(tmp_path, rows):
    p = tmp_path / "manifest.csv"
    with p.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "group", "split", "label"])
        w.writerows(rows)
    return p


def test_external_eval(tmp_path):
    rows = fixture(tmp_path)
    parsed = read_manifest(write(tmp_path, rows), tmp_path)
    r = evaluate(parsed, lambda ims: np.array([[im.mean()] for im in ims]), alpha=0.5)
    assert r["roc_auc"] == 1 and r["anomaly_recall"] == 1 and r["normal_review_rate"] == 0
    assert r["group_counts"]["test"] == 1


@pytest.mark.parametrize(
    "kind", ["leak", "duplicate", "invalid_label", "missing_class", "absolute", "escape"]
)
def test_manifest_rejects(tmp_path, kind):
    rows = fixture(tmp_path)
    if kind == "leak":
        rows[1] = ("b.png", "a", "calibration", "0")
    elif kind == "duplicate":
        rows[1] = ("a.png", "b", "calibration", "0")
    elif kind == "invalid_label":
        rows[1] = ("b.png", "b", "calibration", "1")
    elif kind == "missing_class":
        rows[3] = ("d.png", "c", "test", "0")
    elif kind == "absolute":
        rows[0] = (str(tmp_path / "a.png"), "a", "reference", "0")
    else:
        outside = tmp_path.parent / "outside.png"
        cv2.imwrite(str(outside), np.zeros((8, 8, 3), np.uint8))
        rows[0] = ("../outside.png", "a", "reference", "0")
    with pytest.raises(ValueError):
        read_manifest(write(tmp_path, rows), tmp_path)
