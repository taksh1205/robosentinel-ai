"""Train and evaluate CPU review models on four disjoint authorized image splits."""

import hashlib

import cv2
import numpy as np

from .bundle import save_bundle
from .conformal import NormalCalibrator
from .external_eval import read_manifest
from .review_model import fit, score
from .visual_memory import Memory, embed, train


def train_local(manifest, root, bundle, *, epochs=15, alpha=0.05, seed=7, max_images=2000):
    import math

    from sklearn.metrics import average_precision_score, roc_auc_score

    if not 0 < alpha < 1 or epochs < 1 or max_images < 1:
        raise ValueError("Invalid training configuration")
    rows = read_manifest(manifest, root, training=True)
    if len(rows) > max_images:
        raise ValueError("Image budget exceeded")
    data = {s: [] for s in ("train", "reference", "calibration", "test")}
    labels = {s: [] for s in data}
    seen = set()
    for path, _group, split, label in rows:
        if path.stat().st_size > 20 * 1024**2:
            raise ValueError("Image file too large")
        digest = hashlib.sha256(path.read_bytes()).digest()
        if digest in seen:
            raise ValueError("Duplicate image content")
        seen.add(digest)
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError("Cannot decode manifest image")
        data[split].append(cv2.resize(image, (64, 64)))
        labels[split].append(label)
    if len(data["calibration"]) < math.ceil(2 / alpha) - 1:
        raise ValueError("Insufficient normal calibration images")
    encoder, _ = train(data["train"], labels["train"], epochs=epochs, seed=seed)
    classifier = fit(data["train"], labels["train"], epochs=epochs, seed=seed)
    ref = embed(encoder, data["reference"])
    memory = Memory(ref, [str(i) for i in range(len(ref))])

    def novelty(images):
        return [memory.query(v, 1)[0]["distance"] for v in embed(encoder, images)]

    nc = NormalCalibrator(novelty(data["calibration"]))
    cc = NormalCalibrator(score(classifier, data["calibration"]))
    p = np.array([nc.pvalue(v) for v in novelty(data["test"])])
    q = np.array([cc.pvalue(v) for v in score(classifier, data["test"])])
    z = np.array(labels["test"])
    flags = np.minimum(p, q) <= alpha / 2
    report = {
        "scope": "Caller-authorized images; groups and exact file duplicates checked, labels and near duplicates not independently verified. No video-wide calibration guarantee.",
        "split_counts": {k: len(v) for k, v in data.items()},
        "group_counts": {k: len({r[1] for r in rows if r[2] == k}) for k in data},
        "seed": seed,
        "epochs": epochs,
        "alpha": alpha,
        "average_precision": float(average_precision_score(z, -np.minimum(p, q))),
        "roc_auc": float(roc_auc_score(z, -np.minimum(p, q))),
        "anomaly_recall": float(flags[z == 1].mean()),
        "normal_review_rate": float(flags[z == 0].mean()),
        "confusion_counts": {
            "true_positive": int((flags & (z == 1)).sum()),
            "false_positive": int((flags & (z == 0)).sum()),
            "true_negative": int((~flags & (z == 0)).sum()),
            "false_negative": int((~flags & (z == 1)).sum()),
        },
    }
    save_bundle(bundle, encoder, classifier, data["reference"], data["calibration"])
    return report
