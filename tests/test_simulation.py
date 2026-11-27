import numpy as np
import pytest

from robot_attention.simulation import Corridor, benchmark, train_q


def test_collision_and_terminal():
    e = Corridor(1, length=1)
    e.masks[0] = 2
    nxt, r, done, collision = e.step(0)
    assert nxt is None and done and collision and r == -5
    with pytest.raises(ValueError):
        e.step(0)


def test_reproducible_learning():
    assert np.array_equal(train_q(20), train_q(20))


def test_policy_comparison():
    r = benchmark(train_q(100), range(10000, 10010))
    assert set(r) == {"stay", "random", "greedy_safe", "q_learning"}
    assert all(v["steps"] == 200 and 0 <= v["collision_rate"] <= 1 for v in r.values())
    assert r["greedy_safe"]["collision_rate"] <= r["stay"]["collision_rate"]
