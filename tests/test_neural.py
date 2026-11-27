import pytest

pytest.importorskip("torch")
from dataclasses import replace
from pathlib import Path

from robot_attention.evaluate import load_observations
from robot_attention.neural import evaluate, fit, predict
from robot_attention.scenarios import scenario, sdf

ROOT = Path(__file__).resolve().parents[1]


def data():
    return [load_observations(ROOT / "examples" / f"synthetic_{s}.json") for s in ("train", "test")]


def test_leakage():
    a, b = data()
    with pytest.raises(ValueError):
        evaluate(a, a)


def test_prediction_label_independence():
    a, b = data()
    p, m = fit(a, epochs=5)
    assert predict(b, p, m) == predict([replace(o, hazard=not o.hazard) for o in b], p, m)


def test_unknown_review():
    a, b = data()
    p, m = fit(a, epochs=5)
    assert predict([replace(b[0], category="unseen")], p, m)[0]["review"]


def test_export():
    a, b = data()
    p, m = fit(a, epochs=5)
    s = scenario(predict(b, p, m)[0])
    assert s["review_required"] and "<sdf" in sdf(s)
