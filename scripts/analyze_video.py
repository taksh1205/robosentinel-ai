"""Analyze a local video with a previously trained review bundle."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

from robot_attention.bundle import load_bundle
from robot_attention.review_video import analyze_review_video


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("video", type=Path)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--max-frames", type=int, default=300)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--alpha", type=float, default=0.05)
    a = p.parse_args()
    torch.set_num_threads(2)
    if a.output.resolve() in (a.video.resolve(), a.bundle.resolve()):
        p.error("Output must not overwrite inputs")
    r = analyze_review_video(
        a.video, *load_bundle(a.bundle), alpha=a.alpha, stride=a.stride, max_frames=a.max_frames
    )
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(r, indent=2, allow_nan=False))
    print(f"Analyzed {len(r['frames'])} frames; {len(r['events'])} review events")


if __name__ == "__main__":
    main()
