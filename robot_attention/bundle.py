"""Versioned pickle-free model persistence for offline review."""

import zipfile
from pathlib import Path

import numpy as np
import torch

from .review_model import ReviewNet
from .visual_memory import Encoder


def save_bundle(path, encoder, classifier, references, calibration):
    arrays = {
        "version": np.array(1),
        "references": np.asarray(references),
        "calibration": np.asarray(calibration),
    }
    for prefix, model in [("encoder", encoder), ("classifier", classifier)]:
        arrays.update(
            {prefix + "." + k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
        )
    with open(path, "wb") as f:
        np.savez_compressed(f, **arrays)


def load_bundle(path):
    # Bound archive expansion before NumPy reads arrays; use trusted local files only.
    if Path(path).stat().st_size > 64 * 1024**2:
        raise ValueError("Bundle exceeds size limit")
    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()
        if (
            len(members) > 64
            or len({m.filename for m in members}) != len(members)
            or sum(m.file_size for m in members) > 128 * 1024**2
        ):
            raise ValueError("Bundle exceeds archive limits")
    with np.load(path, allow_pickle=False) as data:
        e, m = Encoder(), ReviewNet()
        expected = {"version", "references", "calibration"} | {
            p + "." + k
            for p, model in [("encoder", e), ("classifier", m)]
            for k in model.state_dict()
        }
        if (
            set(data.files) != expected
            or data["version"].shape != ()
            or data["version"].item() != 1
        ):
            raise ValueError("Unsupported bundle schema")
        for prefix, model in [("encoder", e), ("classifier", m)]:
            state = {}
            for k, v in model.state_dict().items():
                a = data[prefix + "." + k]
                if (
                    a.shape != tuple(v.shape)
                    or a.dtype != v.numpy().dtype
                    or not np.isfinite(a).all()
                ):
                    raise ValueError("Invalid parameter: " + k)
                state[k] = torch.from_numpy(a.copy())
            model.load_state_dict(state, strict=True)
            model.eval()
        refs, cal = data["references"], data["calibration"]
        for a in (refs, cal):
            if a.dtype != np.uint8 or a.ndim != 4 or a.shape[-1] != 3 or not all(a.shape):
                raise ValueError("Invalid reference images")
    return e, m, list(refs), list(cal)
