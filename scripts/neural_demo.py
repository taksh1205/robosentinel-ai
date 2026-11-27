"""Run on the existing synthetic fixture, not the private research corpus."""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from robot_attention.evaluate import ablate, load_observations
from robot_attention.neural import evaluate
from robot_attention.outputs import results_dir
from robot_attention.scenarios import scenario, sdf

root = Path(__file__).resolve().parents[1]
train = load_observations(root / "examples/synthetic_train.json")
test = load_observations(root / "examples/synthetic_test.json")
t = time.perf_counter()
report = evaluate(train, test)
report["elapsed_seconds"] = time.perf_counter() - t
report["scope"] = "synthetic smoke test only"
report["attention_baseline"] = ablate(train, test)
report["review_queue"] = sorted(
    report["predictions"], key=lambda p: (not p["review"], abs(p["score"] - 0.5))
)
out = results_dir() / "neural_demo"
out.mkdir(exist_ok=True)
(out / "report.json").write_text(json.dumps(report, indent=2))
s = scenario(max(report["predictions"], key=lambda p: p["score"]))
(out / "scenario.json").write_text(json.dumps(s, indent=2))
(out / "scenario.sdf").write_text(sdf(s))
print(
    json.dumps(
        {
            k: report[k]
            for k in ("scope", "precision", "recall", "f1", "average_precision", "elapsed_seconds")
        },
        indent=2,
    )
)
