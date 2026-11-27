"""Run deterministic attention ablations on permitted annotation JSON files."""

import argparse
import json
from pathlib import Path

from .evaluate import ablate, load_observations


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--test", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--top-k", type=int, default=2)
    a = p.parse_args()
    result = ablate(load_observations(a.train), load_observations(a.test), top_k=a.top_k)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(result['variants'])} ablation results to {a.output}")


if __name__ == "__main__":
    main()
