import pytest

pytest.importorskip("torch")
from robot_attention.intelligence import events, experiment, validate_splits
from scripts.intelligence_demo import generate


def test_overlap():
    a = generate("a", 1, 2)
    with pytest.raises(ValueError):
        validate_splits(a, a)


def test_calibration_retrieval():
    r = experiment(generate("train", 1, 2), generate("cal", 2, 2), generate("test", 3, 2), epochs=3)
    assert 0 <= r["calibrated_brier"] <= 1
    assert all(
        x["video_id"].startswith("train")
        for p in r["predictions"]
        for x in p["similar_training_objects"]
    )
    assert all(0 <= p["calibrated_score"] <= 1 for p in r["predictions"])


def test_event_break():
    rows = [
        dict(video_id="v", object_id="o", frame_id=str(i), calibrated_score=s, review=False)
        for i, s in enumerate([0.8, 0.9, 0.1, 0.8])
    ]
    assert [e["observations"] for e in events(rows)] == [2, 1]
