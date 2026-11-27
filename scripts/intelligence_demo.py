"""Independent generated video groups, with ambiguous cases and category shifts."""

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from robot_attention.core import Observation
from robot_attention.intelligence import experiment
from robot_attention.outputs import results_dir


def generate(prefix, seed, n):
    rng = random.Random(seed)
    rows = []
    for v in range(n):
        for j in range(5):
            category = rng.choice(
                ["pedestrian", "bicycle", "tree", "box"]
                if prefix != "test"
                else ["pedestrian", "bicycle", "tree", "box", "scooter"]
            )
            x = rng.uniform(0.1, 0.9)
            velocity = rng.uniform(-0.05, 0.05)
            for f in range(8):
                pos = max(0, min(1, x + velocity * f))
                y = rng.uniform(0.45, 0.85)
                hazard = abs(pos - 0.5) < 0.18 and y < 0.72 and category != "tree"
                if rng.random() < 0.08:
                    hazard = not hazard
                rows.append(
                    Observation(
                        str(f),
                        str(j),
                        category,
                        "sidewalk",
                        pos,
                        y,
                        0.5,
                        0.5,
                        hazard,
                        f"{prefix}-{v}",
                    )
                )
    return rows


if __name__ == "__main__":
    r = experiment(generate("train", 17, 16), generate("cal", 28, 6), generate("test", 39, 8))
    r["dataset"] = "generated trajectories, not camera detections"
    out = results_dir() / "intelligence"
    out.mkdir(exist_ok=True)
    (out / "report.json").write_text(json.dumps(r, indent=2))
    print({k: v for k, v in r.items() if k not in ("predictions", "events")})
