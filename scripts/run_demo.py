"""Reproducible offline demo; stage selection permits bounded execution and resumption."""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from robot_attention.outputs import DEFAULT, PUBLISHED, write_environment  # noqa: E402

STAGES = (
    "neural_demo",
    "intelligence_demo",
    "visual_memory_demo",
    "video_memory_demo",
    "evidence_demo",
    "simulation_demo",
    "representation_benchmark",
    "recall_benchmark",
    "review_video_demo",
    "shift_benchmark",
    "paired_benchmark",
    "workbench",
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=STAGES, action="append")
    p.add_argument(
        "--publish",
        action="store_true",
        help="Write to results/ (the published evidence) instead of build/results/",
    )
    args = p.parse_args()
    out = PUBLISHED if args.publish else DEFAULT
    env = {**os.environ, "ROBOSENTINEL_RESULTS": str(out)}
    print(f"Writing reports to {out.relative_to(ROOT)}/", flush=True)
    for name in args.stage or STAGES:
        start = time.perf_counter()
        print(f"Running {name}", flush=True)
        script = ROOT / "scripts" / f"{name}.py"
        subprocess.run([sys.executable, str(script)], cwd=ROOT, env=env, check=True)
        print(f"Passed {name}: {time.perf_counter() - start:.2f}s", flush=True)
    print(f"Environment recorded in {write_environment(out).relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
