"""Train local CNN review models; keep private data and bundle outside the repository."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

from robot_attention.train_local import train_local


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "root", "bundle", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--max-images", type=int, default=2000)
    a = p.parse_args()
    torch.set_num_threads(2)
    if (
        a.bundle.resolve() == a.output.resolve()
        or any(q.resolve().is_relative_to(a.root.resolve()) for q in (a.bundle, a.output))
        or a.manifest.resolve() in (a.bundle.resolve(), a.output.resolve())
    ):
        p.error("Outputs must be distinct and outside the data directory")
    for q in (a.bundle, a.output):
        q.parent.mkdir(parents=True, exist_ok=True)
    report = train_local(
        a.manifest, a.root, a.bundle, epochs=a.epochs, alpha=a.alpha, max_images=a.max_images
    )
    a.output.write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
