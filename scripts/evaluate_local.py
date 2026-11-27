"""Evaluate caller-authorized data locally; no media or image identifiers in report."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from robot_attention.external_eval import evaluate, read_manifest


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True)
    p.add_argument("--root", required=True)
    p.add_argument("--dinov2", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    rows = read_manifest(a.manifest, a.root)
    if not 0 < a.alpha < 1:
        p.error("alpha must be between zero and one")
    from robot_attention.pretrained import DinoEncoder

    report = evaluate(rows, DinoEncoder(a.dinov2, a.device).encode, a.alpha)
    Path(a.output).write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
