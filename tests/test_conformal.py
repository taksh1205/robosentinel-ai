import numpy as np
import pytest

from robot_attention.conformal import NormalCalibrator
from robot_attention.pretrained import DinoEncoder


def test_finite_sample_and_ties():
    c = NormalCalibrator([1, 2, 2, 3])
    assert c.pvalue(2) == 0.8
    assert c.pvalue(4) == 0.2
    assert not c.review(4, 0.05)


def test_monotonic():
    c = NormalCalibrator(np.arange(100))
    assert c.pvalue(100) < c.pvalue(50)
    assert c.review(100)


@pytest.mark.parametrize("bad", [[], [float("nan")], [[1]]])
def test_invalid(bad):
    with pytest.raises(ValueError):
        NormalCalibrator(bad)


def test_missing_local_model(tmp_path):
    with pytest.raises(ValueError):
        DinoEncoder(tmp_path / "missing")
