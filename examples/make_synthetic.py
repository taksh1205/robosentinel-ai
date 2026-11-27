"""Generate clearly synthetic objects and labels for public offline testing."""

import json
from pathlib import Path


def rows(video, train):
    objects = [
        ("pedestrian", 0.52, 0.53, "intersection", True),
        ("tree", 0.93, 0.20, "intersection", False),
        ("curb", 0.46, 0.60, "sidewalk", True),
        ("sign", 0.82, 0.89, "sidewalk", False),
        ("scooter", 0.62, 0.55, "intersection", True),
        ("tree", 0.85, 0.85, "sidewalk", False),
        ("pedestrian", 0.61, 0.62, "sidewalk", False),
        ("curb", 0.75, 0.64, "intersection", False),
    ]
    return [
        dict(
            video_id=video,
            frame_id=f"frame-{i // 4}",
            object_id=f"o{i:02d}",
            category=cat,
            x=min(1.0, x + (0.02 if not train and i % 2 == 0 else 0.0)),
            y=y,
            robot_x=0.5,
            robot_y=0.5,
            context=ctx,
            hazard=hazard,
        )
        for i, (cat, x, y, ctx, hazard) in enumerate(objects)
    ]


def main():
    target = Path(__file__).parent
    for name, data in [
        ("synthetic_train.json", rows("synthetic-training-video", True)),
        ("synthetic_test.json", rows("synthetic-test-video", False)),
    ]:
        (target / name).write_text(json.dumps(data, indent=2) + "\n")
    print("Generated synthetic train/test fixture JSON (not research performance evidence)")


if __name__ == "__main__":
    main()
