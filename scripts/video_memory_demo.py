"""End-to-end generated video demonstration with independent image splits."""

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from visual_memory_demo import samples

from robot_attention.outputs import results_dir
from robot_attention.video_memory import score_video
from robot_attention.visual_memory import train


def main():
    torch.set_num_threads(2)
    a, y = samples(1, 160)
    ref, _ = samples(3, 80)
    cal, _ = samples(4, 80)
    b, t = samples(5, 80)
    model, _ = train(a, y, epochs=60)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "demo.avi"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 64))
        if not writer.isOpened():
            raise RuntimeError("Video encoder unavailable")
        try:
            for im in b:
                writer.write(im)
        finally:
            writer.release()
        r = score_video(path, model, ref[::2], cal[::2])
    scores = [f["novelty"] for f in r["frames"]]
    r["benchmark"] = {
        "scope": "Generated shapes, not real-world hazards",
        "average_precision": average_precision_score(t, scores),
        "roc_auc": roc_auc_score(t, scores),
        "frames": len(scores),
        "review_frames": sum(f["review"] for f in r["frames"]),
    }
    out = results_dir() / "video_memory"
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(r, indent=2))
    print(r["benchmark"])


if __name__ == "__main__":
    main()
