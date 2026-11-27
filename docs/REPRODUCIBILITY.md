# Reproducing the public release

## Required (no private inputs)

Tested with Python 3.11+ stdlib, from repository root:

```bash
python -m unittest discover -s tests -v
python scripts/check_python_syntax.py
python scripts/release_audit.py
python examples/make_synthetic.py
python -m robot_attention.cli --train examples/synthetic_train.json --test examples/synthetic_test.json --top-k 2 --output examples/synthetic_ablation.json
```

CI performs those commands on every push and pull request, and both workflows pass on GitHub Actions.

## Reruns and environment sensitivity

`python scripts/run_demo.py` writes every report to `build/results/` (git-ignored) and records
the environment in `build/results/ENVIRONMENT.json`, so a rerun never rewrites the published
evidence. `python scripts/run_demo.py --publish` refreshes `results/` deliberately.

These experiments are small and synthetic, so some metrics depend on the CPU numeric library.
The same code and seeds are deterministic on one machine, but can differ across machines: for
example, a review-video average precision of 0.855 on one host and 0.720 on an AVX-512 host.
The paired robustness benchmark quoted in the README reproduced identically on both. Compare
reruns only against a report produced in the same environment, recorded in `ENVIRONMENT.json`.

## Model-dependent historical research (not executed in public validation)

The source-only package includes archival scripts for LLaVA OneVision + PEFT, YOLO, object extraction and candidate alias scoring. The original documentation describes `lmms-lab/LLaVA-OneVision-1.5-4B-Base` plus a local adapter. Older handwritten scripts may have project-specific paths and changing APIs; inspect and adapt them before executing. The base model and the corresponding adapter are both required; no claim is made that installing requirements alone reproduces the original run. `requirements-research.txt` lists the historical dependency families without promising exact environment reconstruction.

**No public research data**: obtain authorization, verify media licensing, ensure approved annotation handling, and configure model inputs locally. Keep all media, weights, traces with identifiers and secrets outside Git. For reproducible future research, record version/pinned SHA for dependencies, tokenizer, model and adapter; GPU and driver versions; annotation hashes; video-level split; and exact evaluation commands.

## YOLO metadata bridge

The bridge accepts one text annotation per frame with five fields per line: `class_index x_center y_center width height`. Coordinates must be normalized to `[0,1]`. Supply class names and a separately obtained robot-center coordinate and context. It is a **parser**, not a detector and not a depth estimator.
