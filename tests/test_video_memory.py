import cv2
import numpy as np
import pytest

from robot_attention.video_memory import score_video
from robot_attention.visual_memory import Encoder


def test_video_memory(tmp_path):
    p = tmp_path / "test.avi"
    w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"MJPG"), 10, (32, 32))
    assert w.isOpened()
    a = np.zeros((32, 32, 3), dtype=np.uint8)
    b = np.full_like(a, 255)
    for im in [a, b, b, a]:
        w.write(im)
    w.release()
    r = score_video(p, Encoder().eval(), [a], [a, a])
    assert len(r["frames"]) == 4
    assert [f["review"] for f in r["frames"]] == [False, True, True, False]
    assert r["events"][0]["frames"] == 2
    assert r["frames"][1]["reference_matches"][0]["id"] == "reference-0"


def test_invalid_calibration():
    with pytest.raises(ValueError):
        score_video("missing", None, [], [])
