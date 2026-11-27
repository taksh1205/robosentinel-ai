import numpy as np
import pytest

from robot_attention.visual_memory import Encoder, Memory, embed


def test_memory_order():
    m = Memory([[0, 0], [1, 1]], ["a", "b"])
    assert m.query([1, 1])[0] == {"id": "b", "distance": 0.0}


def test_memory_invalid():
    with pytest.raises(ValueError):
        Memory([[0], [1]], ["a", "a"])
    with pytest.raises(ValueError):
        Memory([[0]], ["a"]).query([float("nan")])


def test_encoder():
    x = embed(Encoder().eval(), [np.zeros((32, 32, 3), dtype=np.uint8)])
    assert x.shape == (1, 32)
    assert np.isfinite(x).all()
