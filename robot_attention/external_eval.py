"""Manifest-driven evaluation of authorized local image data with group isolation."""

import csv
from pathlib import Path

import cv2
import numpy as np

from .conformal import NormalCalibrator
from .visual_memory import Memory

REQUIRED = {"path", "group", "split", "label"}


def read_manifest(manifest, root, *, training=False):
    root = Path(root).resolve(strict=True)
    rows = []
    groups = {}
    paths = set()
    identities = set()
    splits = {"reference", "calibration", "test"} | ({"train"} if training else set())
    with open(manifest, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if not REQUIRED.issubset(reader.fieldnames or []):
            raise ValueError("Manifest requires path, group, split, label")
        for row in reader:
            group = row["group"].strip()
            split = row["split"].strip()
            raw = Path(row["path"])
            if not group or split not in splits or row["label"] not in {"0", "1"}:
                raise ValueError("Invalid manifest row")
            if raw.is_absolute():
                raise ValueError("Paths must be relative to data root")
            path = (root / raw).resolve(strict=True)
            if not path.is_relative_to(root) or not path.is_file():
                raise ValueError("Path escapes data root or is not a file")
            if split in {"reference", "calibration"} and row["label"] != "0":
                raise ValueError("Reference/calibration must contain only normal observations")
            if group in groups and groups[group] != split:
                raise ValueError("Group leakage across splits")
            stat = path.stat()
            identity = (stat.st_dev, stat.st_ino)
            if path in paths or identity in identities:
                raise ValueError("Duplicate image path")
            groups[group] = split
            paths.add(path)
            identities.add(identity)
            rows.append((path, group, split, int(row["label"])))
    if not all(any(r[2] == s for r in rows) for s in splits):
        raise ValueError("All requested splits required")
    if {r[3] for r in rows if r[2] == "test"} != {0, 1}:
        raise ValueError("Test must contain both labels")
    if training and {r[3] for r in rows if r[2] == "train"} != {0, 1}:
        raise ValueError("Train must contain both labels")
    return rows


def evaluate(rows, encode, alpha=0.05):
    from sklearn.metrics import average_precision_score, roc_auc_score

    def vectors(split):
        selected = [r for r in rows if r[2] == split]
        chunks = []
        for offset in range(0, len(selected), 16):
            images = []
            for path, *_ in selected[offset : offset + 16]:
                im = cv2.imread(str(path))
                if im is None:
                    raise ValueError("Cannot decode manifest image")
                images.append(im)
            v = np.asarray(encode(images), dtype=float)
            if v.ndim != 2 or len(v) != len(images) or not np.isfinite(v).all():
                raise ValueError("Invalid encoder output")
            chunks.append(v)
        return selected, np.concatenate(chunks)

    ref, r = vectors("reference")
    cal, c = vectors("calibration")
    test, t = vectors("test")
    memory = Memory(r, [str(i) for i in range(len(r))])

    def scores(vs):
        return np.array([memory.query(v, 1)[0]["distance"] for v in vs])

    calibrator = NormalCalibrator(scores(c))
    s = scores(t)
    labels = np.array([row[3] for row in test])
    flags = np.array([calibrator.review(v, alpha) for v in s])
    return {
        "scope": "Caller-supplied data; group split validated, semantic labels and provenance not independently verified. Correlated frames invalidate naive image-level exchangeability guarantees.",
        "alpha": alpha,
        "split_counts": {
            name: len(part)
            for name, part in [("reference", ref), ("calibration", cal), ("test", test)]
        },
        "group_counts": {
            name: len(set(r[1] for r in part))
            for name, part in [("reference", ref), ("calibration", cal), ("test", test)]
        },
        "average_precision": float(average_precision_score(labels, s)),
        "roc_auc": float(roc_auc_score(labels, s)),
        "anomaly_recall": float(flags[labels == 1].mean()),
        "normal_review_rate": float(flags[labels == 0].mean()),
        "confusion_counts": {
            "true_positive": int((flags & (labels == 1)).sum()),
            "false_positive": int((flags & (labels == 0)).sum()),
            "true_negative": int((~flags & (labels == 0)).sum()),
            "false_negative": int((~flags & (labels == 1)).sum()),
        },
    }
