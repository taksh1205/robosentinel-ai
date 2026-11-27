"""Turn licensed frame windows and authorized labels into a LLaVA-format manifest.

This is a *data preparation* utility, not model evaluation or model inference.
Never run it on footage or labels you have no permission to use.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

FIELDS = (
    "window_id",
    "raining",
    "snow",
    "broken_road",
    "curb_present",
    "obstacle_present",
    "on_grass",
    "stuck",
    "label",
    "notes",
)


def build_manifest(frames: Path, labels: Path) -> list[dict]:
    if not frames.is_dir():
        raise ValueError(f"Missing frames directory: {frames}")
    if not labels.is_file():
        raise ValueError(f"Missing labels CSV: {labels}")
    items = []
    with labels.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        missing = set(FIELDS) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing CSV columns: {', '.join(sorted(missing))}")
        for row in reader:
            window = int(row["window_id"])
            label = int(row["label"])
            if window < 0 or label not in (0, 1):
                raise ValueError("Invalid window_id or label")
            directory = frames / f"window_{window:03d}"
            for image in sorted(directory.glob("*.jpg")) if directory.is_dir() else []:
                features = "\n".join(f"- {field}: {row[field]}" for field in FIELDS[1:8])
                text = f"<image>\nBinary features:\n{features}\n\nIs the robot in an anomaly state?"
                prefix = (
                    "Yes. The robot is in an anomaly state."
                    if label
                    else "No. The robot is not in an anomaly state."
                )
                items.append(
                    {
                        "id": f"window_{window:03d}_{image.stem}",
                        "image": str(image.resolve()),
                        "conversations": [
                            {"from": "human", "value": text},
                            {"from": "gpt", "value": f"{prefix} Context: {row['notes'].strip()}."},
                        ],
                    }
                )
    return items


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = build_manifest(args.frames, args.labels)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"Wrote {len(data)} labeled frames to {args.output}")


if __name__ == "__main__":
    main()
