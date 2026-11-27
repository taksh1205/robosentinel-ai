#!/usr/bin/env python3
"""
Build a clean anomaly-vs-normal frame dataset from specified videos using timestamp ranges.

Usage:
    python3 scripts/build_anomaly_dataset.py

Writes frames to:
    robot_anomaly_project/dataset/frames/normal
    robot_anomaly_project/dataset/frames/anomaly

Also writes segments metadata to:
    robot_anomaly_project/dataset/segments_metadata.json

"""
from pathlib import Path
import json
import argparse
import logging
import sys
from typing import List, Dict, Any

try:
    import cv2
except Exception as e:
    cv2 = None


def parse_hhmmss(s: str) -> int:
    parts = s.strip().split(":")
    parts = [int(p) for p in parts]
    if len(parts) == 1:
        return parts[0]
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    if len(parts) == 3:
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    raise ValueError(f"Invalid time format: {s}")


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def extract_segment_frames(video_path: Path, start_sec: int, end_sec: int, fps_extract: int, out_dir: Path, prefix: str) -> List[str]:
    """Extract frames at 1fps (or fps_extract) for seconds in [start_sec, end_sec)
    Returns list of saved relative paths (as strings).
    """
    saved_paths = []
    if not video_path.exists():
        logging.warning(f"Video missing, skipping: {video_path}")
        return saved_paths

    if cv2 is None:
        raise RuntimeError("OpenCV (cv2) is not available in the running Python environment.")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        logging.warning(f"Could not open video: {video_path}")
        return saved_paths

    # We will set the position by milliseconds for each second
    for sec in range(start_sec, end_sec):
        # For each second, extract `fps_extract` frames evenly (default 1 -> at that second)
        for i in range(fps_extract):
            # timestamp in milliseconds; choose middle of the subframe interval
            msec = int((sec + (i / max(1, fps_extract))) * 1000)
            cap.set(cv2.CAP_PROP_POS_MSEC, msec)
            ret, frame = cap.read()
            if not ret or frame is None:
                logging.debug(f"Failed to read frame at {sec}s (msec={msec}) in {video_path}")
                continue

            name = f"{prefix}_{sec:05d}.jpg"
            out_path = out_dir / name
            try:
                cv2.imwrite(str(out_path), frame)
                saved_paths.append(str(out_path))
            except Exception as e:
                logging.warning(f"Failed to save frame {out_path}: {e}")

    cap.release()
    return saved_paths


def build_dataset(base_dir: Path, fps_extract: int = 1) -> Dict[str, Any]:
    videos_dir = base_dir / "videos"
    dataset_frames_dir = base_dir / "dataset" / "frames"
    normal_dir = dataset_frames_dir / "normal"
    anomaly_dir = dataset_frames_dir / "anomaly"

    ensure_dir(normal_dir)
    ensure_dir(anomaly_dir)

    # Define timestamp ranges per video (start inclusive, end exclusive)
    segments = {
        "video5.mp4": [
            ("00:00", "00:13", "normal"),
            ("00:13", "00:16", "anomaly"),
        ],
        "video6.mp4": [
            ("00:00", "00:06", "anomaly"),
            ("00:08", "00:10", "anomaly"),
            ("00:13", "00:15", "anomaly"),
            ("00:20", "00:26", "anomaly"),
            ("00:29", "00:32", "anomaly"),
            ("00:35", "00:40", "anomaly"),
            ("00:49", "00:57", "anomaly"),
            ("00:59", "01:07", "anomaly"),
        ],
        "video7.mp4": [
            ("00:00", "00:10", "normal"),
            ("00:11", "00:19", "anomaly"),
            ("00:25", "00:30", "anomaly"),
            ("00:45", "00:50", "anomaly"),
            ("00:57", "01:03", "anomaly"),
            ("01:44", "01:56", "anomaly"),
            ("02:22", "02:26", "anomaly"),
        ],
    }

    metadata = []
    counts = {"normal": 0, "anomaly": 0}

    for video_name, segs in segments.items():
        video_path = videos_dir / video_name
        if not video_path.exists():
            logging.warning(f"Video not found, skipping: {video_path}")
            continue

        for start_ts, end_ts, label in segs:
            start_sec = parse_hhmmss(start_ts)
            end_sec = parse_hhmmss(end_ts)
            out_dir = normal_dir if label == "normal" else anomaly_dir
            # prefix for filenames: video6_anomaly
            prefix = f"{video_name.replace('.mp4','')}_{label}"

            saved = extract_segment_frames(video_path, start_sec, end_sec, fps_extract, out_dir, prefix)

            # Convert saved absolute paths to relative paths under base_dir for metadata readability
            rel_paths = [str(Path(p).relative_to(base_dir)) for p in saved]

            metadata_entry = {
                "video": video_name,
                "start_time": start_ts,
                "end_time": end_ts,
                "label": label,
                "output_frame_paths": rel_paths,
            }
            metadata.append(metadata_entry)

            counts[label] += len(saved)

    # Write metadata file
    meta_path = base_dir / "dataset" / "segments_metadata.json"
    ensure_dir(meta_path.parent)
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)

    return {"metadata_path": str(meta_path), "counts": counts, "entries": len(metadata)}


def main(argv: List[str] = None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_dir", default=None, help="Path to robot_anomaly_project (auto-detected if not provided)")
    parser.add_argument("--fps", type=int, default=1, help="Frames per second to extract (default 1)")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    # Determine base dir (two levels up from script: scripts/ -> robot_anomaly_project)
    if args.base_dir:
        base_dir = Path(args.base_dir)
    else:
        base_dir = Path(__file__).resolve().parent.parent

    logging.info(f"Using base_dir={base_dir}")

    result = build_dataset(base_dir, fps_extract=args.fps)

    logging.info(f"Wrote metadata: {result['metadata_path']}")
    logging.info(f"Saved frames: normal={result['counts'].get('normal',0)}, anomaly={result['counts'].get('anomaly',0)}")
    logging.info(f"Metadata entries: {result['entries']}")


if __name__ == "__main__":
    main()
