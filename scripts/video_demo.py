import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from robot_attention.video import YoloDetector, analyze

p = argparse.ArgumentParser()
p.add_argument("video")
p.add_argument("--weights")
p.add_argument("--stride", type=int, default=1)
p.add_argument("--output", default="video_report.json")
a = p.parse_args()
r = analyze(a.video, YoloDetector(a.weights) if a.weights else None, a.stride)
Path(a.output).write_text(json.dumps(r, indent=2))
print(f"Analyzed {len(r['frames'])} frames: {a.output}")
