"""Extract a configurable video into 5-second window folders without hardcoded user paths."""

from __future__ import annotations

import argparse
from pathlib import Path


def extract(video: Path, output: Path, target_fps: float = 1.0, window_seconds: float = 5.0):
    import cv2

    if target_fps <= 0 or window_seconds <= 0:
        raise ValueError("FPS and window length must be positive")
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        cap.release()
        raise ValueError("Video FPS unavailable")
    interval = max(1, round(fps / target_fps))
    output.mkdir(parents=True, exist_ok=True)
    count = 0
    written = 0
    try:
        while True:
            success, frame = cap.read()
            if not success:
                break
            if count % interval == 0:
                seconds = count / fps
                folder = output / f"window_{int(seconds // window_seconds):03d}"
                folder.mkdir(parents=True, exist_ok=True)
                path = folder / f"frame_{count:07d}.jpg"
                if not cv2.imwrite(str(path), frame):
                    raise OSError(f"Could not write {path}")
                written += 1
            count += 1
    finally:
        cap.release()
    return written


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fps", type=float, default=1.0)
    parser.add_argument("--window-seconds", type=float, default=5.0)
    args = parser.parse_args()
    print(f"Wrote {extract(args.video, args.output, args.fps, args.window_seconds)} frames")


if __name__ == "__main__":
    main()
