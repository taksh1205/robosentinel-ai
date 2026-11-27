import cv2
import numpy as np
import pytest
import torch

from robot_attention.review_model import ReviewNet
from robot_attention.review_video import analyze_review_video
from robot_attention.visual_memory import Encoder


def test_video_review(tmp_path):
    torch.set_num_threads(2)
    p = tmp_path / "test.avi"
    writer = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"MJPG"), 10, (32, 32))
    assert writer.isOpened()
    for i in range(7):
        writer.write(np.full((32, 32, 3), i * 30, np.uint8))
    writer.release()
    refs = [np.zeros((32, 32, 3), np.uint8)]
    cal = refs * 39
    r = analyze_review_video(
        p, Encoder().eval(), ReviewNet().eval(), refs, cal, stride=2, max_frames=3, batch_size=2
    )
    assert [f["frame"] for f in r["frames"]] == [0, 2, 4]
    assert all(
        f["review"] == bool(f["review_channels"]) and 0 < f["known_class_pvalue"] <= 1
        for f in r["frames"]
    )
    assert all(f["reference_matches"][0]["id"] == "reference-0" for f in r["frames"])
    assert r["channel_alpha"] == 0.025


def test_insufficient_calibration():
    with pytest.raises(ValueError, match="Insufficient"):
        analyze_review_video("missing", None, None, [], [0] * 38)


def test_invalid_budget():
    with pytest.raises(ValueError, match="Invalid"):
        analyze_review_video("missing", None, None, [], [], alpha=0)
