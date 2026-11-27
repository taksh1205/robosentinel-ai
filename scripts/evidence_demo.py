"""Produce an inspectable review queue from the integrated video experiment."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from robot_attention.evidence import review_evidence
from robot_attention.outputs import results_dir

if __name__ == "__main__":
    source = results_dir() / "video_memory/report.json"
    report = json.loads(source.read_text())
    # The experiment may wrap the raw video report.
    if "frames" not in report or not isinstance(report["frames"], list):
        report = next(
            v for v in report.values() if isinstance(v, dict) and isinstance(v.get("frames"), list)
        )
    rows = review_evidence(report)
    target = results_dir() / "evidence/report.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps({"scope": "Research review only", "queue": rows}, indent=2) + "\n")
    print(
        f"{len(rows)} frames; {sum(r['priority'] == 2 for r in rows)} corroborated review signals"
    )
