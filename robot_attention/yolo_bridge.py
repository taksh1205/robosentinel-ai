"""Convert externally generated YOLO boxes to object-attention observations.

YOLO labels: class_index x_center y_center width height, normalized to [0,1].
This converter assumes a class name and a robot bounding box are already provided.
It does not run YOLO, track robots, estimate world distance, or infer anomalies.
"""

from __future__ import annotations

from .core import Observation


def parse_yolo_labels(
    text: str, class_names: list[str]
) -> list[tuple[str, float, float, float, float]]:
    parsed = []
    for line_no, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"line {line_no}: expected five YOLO fields")
        try:
            class_idx = int(parts[0])
            x, y, w, h = (float(v) for v in parts[1:])
        except ValueError as e:
            raise ValueError(f"line {line_no}: invalid YOLO field") from e
        if class_idx < 0 or class_idx >= len(class_names):
            raise ValueError(f"line {line_no}: class index not in vocabulary")
        if not all(0 <= v <= 1 for v in (x, y, w, h)) or w <= 0 or h <= 0:
            raise ValueError(f"line {line_no}: invalid bbox coordinates")
        if x - w / 2 < -1e-9 or x + w / 2 > 1 + 1e-9 or y - h / 2 < -1e-9 or y + h / 2 > 1 + 1e-9:
            raise ValueError(f"line {line_no}: bbox crosses image boundary")
        parsed.append((class_names[class_idx], x, y, w, h))
    return parsed


def observations_from_yolo(
    *,
    text: str,
    class_names: list[str],
    video_id: str,
    frame_id: str,
    context: str,
    robot_center: tuple[float, float],
) -> list[Observation]:
    x0, y0 = robot_center
    return [
        Observation(
            frame_id=frame_id,
            object_id=f"yolo_{i:03d}",
            category=category,
            context=context,
            x=x,
            y=y,
            robot_x=x0,
            robot_y=y0,
            video_id=video_id,
        )
        for i, (category, x, y, _, _) in enumerate(parse_yolo_labels(text, class_names))
    ]
