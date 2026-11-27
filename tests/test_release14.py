import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_shift_evidence():
    r = json.loads((ROOT / "results/shift/report.json").read_text())
    assert set(r["scenarios"]) == {"in_distribution", "lighting", "blur", "unseen_triangle"}
    for s in r["scenarios"].values():
        for m in s.values():
            assert all(0 <= x <= 1 for x in m.values())
    assert r["mitigation"]["calibration_count"] == 300


def test_workbench_dual_channel():
    spec = importlib.util.spec_from_file_location("workbench", ROOT / "scripts/workbench.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    html = mod.render(ROOT / "results")
    assert 'id="dualrows"' in html and 'id="shiftrows"' in html and "known_class_pvalue" in html
