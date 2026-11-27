import pytest

cv2 = pytest.importorskip("cv2")
import numpy as np

from robot_attention.video import Tracker, analyze


def test_video(tmp_path):
    p = tmp_path / "test.avi"
    writer = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"MJPG"), 10, (160, 120))
    assert writer.isOpened()
    for i in range(12):
        frame = np.zeros((120, 160, 3), np.uint8)
        cv2.rectangle(frame, (10 + i * 5, 40), (40 + i * 5, 70), (255, 255, 255), -1)
        writer.write(frame)
    writer.release()
    r = analyze(p)
    assert len(r["frames"]) == 12 and r["frames"][0]["objects"] == []
    assert any(f["objects"] for f in r["frames"][1:])
    assert r["frames"][-1]["seconds"] == 1.1


def test_tracker():
    t = Tracker()
    a = t.update([("box", (10, 10, 20, 20), 0.9)], 0, 100, 100)
    b = t.update([("box", (12, 10, 20, 20), 0.8)], 1, 100, 100)
    assert a[0]["track_id"] == b[0]["track_id"]
    assert b[0]["displacement"] == pytest.approx(0.02)
    c = t.update([("box", (12, 10, 20, 20), 0.8)], 5, 100, 100)
    assert c[0]["track_id"] != b[0]["track_id"]


def test_invalid(tmp_path):
    with pytest.raises(ValueError):
        analyze(tmp_path / "missing.avi")
