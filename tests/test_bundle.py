import numpy as np
import pytest

from robot_attention.bundle import load_bundle, save_bundle
from robot_attention.review_model import ReviewNet, score
from robot_attention.visual_memory import Encoder, embed


def test_bundle_roundtrip(tmp_path):
    e, m = Encoder().eval(), ReviewNet().eval()
    x = [np.zeros((32, 32, 3), np.uint8)]
    p = tmp_path / "model.npz"
    save_bundle(p, e, m, x, x * 39)
    e2, m2, r, c = load_bundle(p)
    np.testing.assert_array_equal(embed(e, x), embed(e2, r))
    np.testing.assert_array_equal(score(m, x), score(m2, r))
    assert len(c) == 39


def test_bundle_rejects_schema(tmp_path):
    p = tmp_path / "bad.npz"
    np.savez(p, version=2)
    with pytest.raises(ValueError):
        load_bundle(p)


def test_bundle_rejects_nonfinite(tmp_path):
    p = tmp_path / "bad.npz"
    e = Encoder()
    next(e.parameters()).data.fill_(float("nan"))
    x = [np.zeros((32, 32, 3), np.uint8)]
    save_bundle(p, e, ReviewNet(), x, x)
    with pytest.raises(ValueError, match="Invalid parameter"):
        load_bundle(p)


def test_paired_dashboard():
    import importlib.util
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("workbench", root / "scripts/workbench.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    html = module.render(root / "results")
    assert 'id="pairedrows"' in html and 'id="persistmetrics"' in html
