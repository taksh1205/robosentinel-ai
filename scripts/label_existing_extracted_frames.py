#!/usr/bin/env python3
"""
Copy and label existing extracted frames from extracted_frames/robot_video5-7 into
dataset/frames/normal and dataset/frames/anomaly according to a provided anomaly list.

Run:
    python3 scripts/label_existing_extracted_frames.py

This script will:
- create output folders if missing
- copy files (do not move)
- rename outputs to clear names like:
    robot_video6_window_010_frame_002_anomaly.jpg
- skip missing source files with a warning
- save metadata json listing source, output, label
- print summary counts
"""
from pathlib import Path
import shutil
import json
import logging
import argparse
from typing import Dict, List


ANOMALY_MAP: Dict[str, List[str]] = {
    "robot_video5": [
        "window_002/frame_003.jpg",
        "window_002/frame_004.jpg",
        "window_003/frame_000.jpg",
        "window_003/frame_001.jpg",
    ],
    "robot_video6": [
        "window_000/frame_000.jpg",
        "window_000/frame_001.jpg",
        "window_000/frame_002.jpg",
        "window_000/frame_003.jpg",
        "window_000/frame_004.jpg",
        "window_001/frame_000.jpg",
        "window_001/frame_001.jpg",
        "window_001/frame_003.jpg",
        "window_001/frame_004.jpg",
        "window_002/frame_000.jpg",
        "window_002/frame_003.jpg",
        "window_002/frame_004.jpg",
        "window_003/frame_000.jpg",
        "window_004/frame_000.jpg",
        "window_004/frame_001.jpg",
        "window_004/frame_002.jpg",
        "window_004/frame_003.jpg",
        "window_004/frame_004.jpg",
        "window_005/frame_000.jpg",
        "window_005/frame_001.jpg",
        "window_005/frame_004.jpg",
        "window_006/frame_000.jpg",
        "window_006/frame_001.jpg",
        "window_006/frame_002.jpg",
        "window_007/frame_000.jpg",
        "window_007/frame_001.jpg",
        "window_007/frame_002.jpg",
        "window_007/frame_003.jpg",
        "window_007/frame_004.jpg",
        "window_008/frame_000.jpg",
        "window_009/frame_004.jpg",
        "window_010/frame_000.jpg",
        "window_010/frame_001.jpg",
        "window_010/frame_002.jpg",
        "window_010/frame_003.jpg",
        "window_010/frame_004.jpg",
        "window_011/frame_000.jpg",
        "window_011/frame_001.jpg",
        "window_011/frame_002.jpg",
        "window_011/frame_004.jpg",
        "window_012/frame_000.jpg",
        "window_012/frame_001.jpg",
        "window_012/frame_002.jpg",
        "window_012/frame_003.jpg",
        "window_012/frame_004.jpg",
        "window_013/frame_000.jpg",
        "window_013/frame_001.jpg",
        "window_013/frame_002.jpg",
    ],
    "robot_video7": [
        "window_002/frame_001.jpg",
        "window_002/frame_002.jpg",
        "window_002/frame_003.jpg",
        "window_002/frame_004.jpg",
        "window_003/frame_000.jpg",
        "window_003/frame_001.jpg",
        "window_003/frame_002.jpg",
        "window_003/frame_003.jpg",
        "window_003/frame_004.jpg",
        "window_005/frame_000.jpg",
        "window_005/frame_001.jpg",
        "window_005/frame_002.jpg",
        "window_005/frame_003.jpg",
        "window_005/frame_004.jpg",
        "window_006/frame_000.jpg",
        "window_009/frame_000.jpg",
        "window_009/frame_001.jpg",
        "window_009/frame_002.jpg",
        "window_009/frame_003.jpg",
        "window_009/frame_004.jpg",
        "window_010/frame_000.jpg",
        "window_011/frame_002.jpg",
        "window_011/frame_003.jpg",
        "window_011/frame_004.jpg",
        "window_012/frame_000.jpg",
        "window_012/frame_001.jpg",
        "window_012/frame_002.jpg",
        "window_012/frame_003.jpg",
        "window_020/frame_004.jpg",
        "window_021/frame_000.jpg",
        "window_021/frame_001.jpg",
        "window_021/frame_002.jpg",
        "window_021/frame_003.jpg",
        "window_021/frame_004.jpg",
        "window_022/frame_000.jpg",
        "window_022/frame_001.jpg",
        "window_022/frame_002.jpg",
        "window_022/frame_003.jpg",
        "window_022/frame_004.jpg",
        "window_023/frame_000.jpg",
        "window_023/frame_001.jpg",
        "window_028/frame_002.jpg",
        "window_028/frame_003.jpg",
        "window_028/frame_004.jpg",
        "window_029/frame_000.jpg",
        "window_029/frame_001.jpg",
    ],
}


def pad_num(n: int, width: int = 3) -> str:
    return str(n).zfill(width)


def label_frames(base_dir: Path) -> Dict[str, int]:
    extracted = base_dir / "extracted_frames"
    out_base = base_dir / "dataset" / "frames"
    out_anom = out_base / "anomaly"
    out_norm = out_base / "normal"

    out_anom.mkdir(parents=True, exist_ok=True)
    out_norm.mkdir(parents=True, exist_ok=True)

    videos = ["robot_video5", "robot_video6", "robot_video7"]

    metadata = []
    counts = {"anomaly": 0, "normal": 0}

    for vid in videos:
        vid_dir = extracted / vid
        if not vid_dir.exists():
            logging.warning(f"Missing extracted frames directory: {vid_dir}, skipping video")
            continue

        # Build anomaly set for quick lookup
        anomaly_set = set(ANOMALY_MAP.get(vid, []))

        # Walk window folders
        for window_dir in sorted(vid_dir.glob("window_*")):
            if not window_dir.is_dir():
                continue
            window_name = window_dir.name  # e.g., window_002

            for frame_file in sorted(window_dir.glob("frame_*.jpg")):
                rel_path = f"{window_name}/{frame_file.name}"
                label = "anomaly" if rel_path in anomaly_set else "normal"

                # Build output filename: robot_video6_window_010_frame_002_anomaly.jpg
                video_short = vid
                # extract numeric parts
                try:
                    win_num = int(window_name.split("_")[1])
                except Exception:
                    win_num = 0
                try:
                    frame_num = int(frame_file.name.split("_")[1].split(".")[0])
                except Exception:
                    frame_num = 0

                out_name = f"{video_short}_window_{pad_num(win_num,3)}_frame_{pad_num(frame_num,3)}_{label}.jpg"
                out_path = (out_anom if label == "anomaly" else out_norm) / out_name

                if not frame_file.exists():
                    logging.warning(f"Source frame missing: {frame_file}, expected to be {rel_path}")
                    continue

                try:
                    shutil.copy2(frame_file, out_path)
                    counts[label] += 1
                    metadata.append({
                        "source": str(frame_file.relative_to(base_dir)),
                        "output": str(out_path.relative_to(base_dir)),
                        "label": label,
                    })
                except Exception as e:
                    logging.warning(f"Failed to copy {frame_file} -> {out_path}: {e}")

    # Write metadata JSON
    meta_path = base_dir / "dataset" / "frames_metadata.json"
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    with open(meta_path, "w") as mf:
        json.dump(metadata, mf, indent=2)

    logging.info(f"Wrote metadata to {meta_path}")
    logging.info(f"Counts: anomaly={counts['anomaly']}, normal={counts['normal']}")
    return counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default=None, help="Path to robot_anomaly_project (auto-detected)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.base:
        base_dir = Path(args.base)
    else:
        base_dir = Path(__file__).resolve().parent.parent

    logging.info(f"Labeling frames using base dir: {base_dir}")
    counts = label_frames(base_dir)
    print(f"Finished. anomaly={counts.get('anomaly',0)}, normal={counts.get('normal',0)}")


if __name__ == "__main__":
    main()
