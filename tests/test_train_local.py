import csv

import cv2
import numpy as np
import pytest
import torch

from robot_attention.bundle import load_bundle
from robot_attention.train_local import train_local


def fixture(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    rows = []
    for i, (split, label) in enumerate(
        [
            ("train", 0),
            ("train", 1),
            ("reference", 0),
            ("calibration", 0),
            ("calibration", 0),
            ("calibration", 0),
            ("test", 0),
            ("test", 1),
        ]
    ):
        name = f"{i}.png"
        cv2.imwrite(str(root / name), np.full((16, 16, 3), i * 20, np.uint8))
        rows.append([name, split, split, label])
    return root, rows


def manifest(tmp_path, rows):
    p = tmp_path / "manifest.csv"
    with p.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "group", "split", "label"])
        w.writerows(rows)
    return p


def test_train_local(tmp_path):
    torch.set_num_threads(2)
    root, rows = fixture(tmp_path)
    p = tmp_path / "model.npz"
    r = train_local(manifest(tmp_path, rows), root, p, epochs=1, alpha=0.5)
    assert r["split_counts"] == {"train": 2, "reference": 1, "calibration": 3, "test": 2}
    assert sum(r["confusion_counts"].values()) == 2
    assert len(load_bundle(p)[3]) == 3


@pytest.mark.parametrize("kind", ["leak", "duplicate", "calibration"])
def test_training_rejects(tmp_path, kind):
    root, rows = fixture(tmp_path)
    if kind == "leak":
        rows[-1][1] = "train"
    elif kind == "duplicate":
        (root / rows[-1][0]).write_bytes((root / rows[0][0]).read_bytes())
    else:
        rows = rows[:3] + rows[-2:] + [rows[3]]
    with pytest.raises(ValueError):
        train_local(manifest(tmp_path, rows), root, tmp_path / "model.npz", epochs=1, alpha=0.5)
