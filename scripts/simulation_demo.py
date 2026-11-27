"""Reproducible held-out toy navigation policy comparison."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from robot_attention.outputs import results_dir
from robot_attention.simulation import benchmark, train_q

if __name__ == "__main__":
    report = {
        "scope": "Hypothetical discrete corridor; no physical or Gazebo validation",
        "training_episodes": 1000,
        "test_episodes": 200,
        "policies": benchmark(train_q()),
    }
    target = results_dir() / "simulation/report.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
