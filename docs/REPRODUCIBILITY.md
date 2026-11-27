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

CI performs those commands on every push and pull request. A CI configuration file is not evidence of GitHub-hosted execution until an actual run completes.

## Model-dependent historical research (not executed in public validation)

The source-only package includes archival scripts for LLaVA OneVision + PEFT, YOLO, object extraction and candidate alias scoring. The original documentation describes `lmms-lab/LLaVA-OneVision-1.5-4B-Base` plus a local adapter. Older handwritten scripts may have project-specific paths and changing APIs; inspect and adapt them before executing. The base model and the corresponding adapter are both required; no claim is made that installing requirements alone reproduces the original run. `requirements-research.txt` lists the historical dependency families without promising exact environment reconstruction.

**No public research data**: obtain authorization, verify media licensing, ensure approved annotation handling, and configure model inputs locally. Keep all media, weights, traces with identifiers and secrets outside Git. For reproducible future research, record version/pinned SHA for dependencies, tokenizer, model and adapter; GPU and driver versions; annotation hashes; video-level split; and exact evaluation commands.

## YOLO metadata bridge

The bridge accepts one text annotation per frame with five fields per line: `class_index x_center y_center width height`. Coordinates must be normalized to `[0,1]`. Supply class names and a separately obtained robot-center coordinate and context. It is a **parser**, not a detector and not a depth estimator.
