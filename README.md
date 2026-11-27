<div align="center">

# Robot Anomaly Detection — RoboSentinel AI

**An AI research platform that turns robot video into inspectable evidence for human review — combining learned dynamic attention, neural visual memory, temporal intelligence and calibrated anomaly scores.**

![Release v1.6](https://img.shields.io/badge/release-v1.6-0D9488)
![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![Local tests](https://img.shields.io/badge/local%20tests-70%20passed-238636)
[![Source CI](https://github.com/taksh1205/robosentinel-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/taksh1205/robosentinel-ai/actions/workflows/ci.yml)
[![Neural CI](https://github.com/taksh1205/robosentinel-ai/actions/workflows/neural.yml/badge.svg)](https://github.com/taksh1205/robosentinel-ai/actions/workflows/neural.yml)

![RoboSentinel research workbench showing a measured neural novelty timeline and review evidence from generated video](docs/images/workbench.png)

<sub>Actual offline workbench rendered from the bundled v1.5 experiment results. Generated video only; not a validated robot safety system.</sub>

</div>

**[Live workbench](https://taksh1205.github.io/robosentinel-ai/)** · [Research origin](#research-origin) · [Results](#results-v16) · [Architecture](#architecture) · [Quick start](#quick-start) · [Evaluation](#experimental-evidence) · [Code map](#repository-map)

## Why RoboSentinel?

A robot perception pipeline needs more than a binary anomaly label: reviewers need to know **when** something unusual occurred, **what evidence** triggered the score and **when the model may be wrong**. RoboSentinel is an offline computer vision research platform that combines learned visual embeddings, nearest-normal retrieval, supervised CNN review, motion tracking and statistical calibration. It returns timestamped evidence rather than controlling a robot or issuing safety-critical warnings.

## Research origin

This repository preserves the original undergraduate research implementation inspired by Dr. Victor Benjamin's *LLM-Enhanced Dynamic Attention Mechanism for Robot Video Anomaly Detection*, including spatial/contextual attention experiments and historical YOLO/LLaVA-OneVision research scripts. RoboSentinel is the subsequent portfolio engineering extension, not an independent replication of the full research manuscript. See [research provenance](docs/RESEARCH_PROVENANCE.md) for the boundaries between historical research, implemented code and newly measured experiments.

## Results (v1.6)

| Experiment | Measured result | Evidence |
|---|---|---|
| Local regression suite | **70 tests + 4 subtests passed** | [Release validation](docs/RELEASE_VALIDATION_v1.6.txt) |
| End-to-end demonstration | **12/12 stages** in one uninterrupted CPU run (about 1 minute), locally and in CI | [Release validation](docs/RELEASE_VALIDATION_v1.6.txt) |
| Saved-model video inference | **40/40 represented anomalies reviewed; 2/40 normal frames reviewed** | [Paired benchmark](results/paired/report.json) |
| Paired lighting stress test | Normal-image review **13% → 12%**, both recall 100% | [Paired benchmark](results/paired/report.json) |
| Paired blur stress test | Normal-image review **0% → 6%**, both recall 100% | [Paired benchmark](results/paired/report.json) |
| Unfamiliar anomaly shapes | **0% recall** for both supervised classifiers at the fixed threshold | [Paired benchmark](results/paired/report.json) |
| Saved model and local manifest training | Independent train/reload/inference smoke checks passed | [Model card](docs/MODEL_CARD_v1.5.md) |

All new performance measurements use generated inputs. The failure cases are deliberately retained. Pretrained DINOv2, live vision-language inference, LoRA training, Gazebo and real-world robot performance have not been verified in this release.

## Architecture

```mermaid
flowchart LR
    T[Group-disjoint training images] --> N[Train visual encoder and review CNN]
    R[Independent normal references] --> B[Local model bundle]
    C[Independent normal calibration] --> B
    N --> B
    V[Input video] --> D[Bounded single-pass decoding]
    B --> L[Reload models and reference data]
    D --> E[Neural embeddings]
    D --> S[Known-class CNN logits]
    D --> M[Motion tracking]
    L --> E
    L --> S
    E --> P[Nearest-normal distance and calibration]
    S --> Q[Normal-score calibration]
    P --> F[Two-channel review budget]
    Q --> F
    M --> J[Timestamped evidence JSON]
    F --> J
```

The novelty and known-class channels allocate half of a nominal review budget to each using conformal p-values. Guarantees require exchangeable normal samples; correlated video frames and distribution shifts invalidate video-wide or per-domain claims. Motion regions are not semantic detections. The original object-attention ablation is a separate research track, not a verified connection to a live VLM.

## Quick start

Python 3.11+; CPU execution, no model downloads or API keys required for the tested workflow.

```bash
python -m venv .venv
source .venv/bin/activate  # macOS/Linux
pip install torch numpy scikit-learn opencv-python-headless pytest
python -m pytest -q
```

Train on generated data, save a bundle, and run video inference in a separate process:

```bash
python scripts/paired_benchmark.py --bundle /tmp/review.npz --demo-video /tmp/review.avi
python scripts/analyze_video.py /tmp/review.avi --bundle /tmp/review.npz \
  --output /tmp/review.json --max-frames 80
```

The CLI outputs frame IDs, timestamps, motion tracks, neural novelty scores, supervised logits, calibrated p-values, reference matches and grouped review events. A demonstration bundle trained on synthetic shapes is not appropriate for real robot footage.

Browse the published workbench [online](https://taksh1205.github.io/robosentinel-ai/), or regenerate every report locally:

```bash
python scripts/run_demo.py            # writes build/results/ and records the environment
python scripts/run_demo.py --publish  # deliberately refresh the published results/
```

Reruns go to `build/results/` (git-ignored), so they never overwrite the published evidence;
open `build/results/workbench.html` in a browser. Some of these small synthetic experiments
vary with the CPU numeric library (for example AVX2 vs AVX-512 kernels), so compare a rerun
only against reports from the same environment. The paired benchmark in the results table
reproduced identically across machines. See [reproducibility](docs/REPRODUCIBILITY.md).

Run individual stages with `--stage paired_benchmark` or another named stage (see `--help`). The workbench includes filterable frame evidence, novelty timelines, paired robustness results and a simplified reinforcement learning policy comparison. It does not upload or analyze new videos directly; use the CLI for that.

## Train on authorized local data

Provide a CSV with `path,group,split,label` columns. Use relative paths, independent source-video/session group IDs and four disjoint splits (`train`, `reference`, `calibration`, `test`). Train/test require both binary labels, while reference/calibration must contain only normal labels (0). At the default alpha=.05, at least 39 normal calibration images are required.

```bash
python scripts/train_local.py --manifest /local/manifest.csv --root /local/images \
  --bundle /local/models/review.npz --output /local/models/evaluation.json
python scripts/analyze_video.py /local/video.avi --bundle /local/models/review.npz \
  --output /local/models/video-report.json
```

The trainer checks group overlap, duplicate paths/inodes, exact file-content duplicates and image limits. It trains two CPU models, evaluates a held-out test split and exports aggregate metrics and a reusable model bundle. It does not detect near-duplicates or verify annotations. Use the same `--alpha` when comparing evaluation and inference. Keep private data, bundles and reports outside this repository. This workflow has been exercised using generated fixtures only.

## Experimental evidence

All performance results below use generated inputs, not actual robot footage.

### Paired robustness comparison

Both classifiers use 480 training images, 15 epochs, identical optimization settings, the same 240 normal calibration images, and identical held-out test inputs (200 per scenario). The augmented classifier uses lighting and blur examples during training; the clean-trained classifier uses clean examples only.

| Scenario | Clean recall | Augmented recall | Clean normal review | Augmented normal review |
|---|---:|---:|---:|---:|
| Standard | 100% | 100% | 0% | 0% |
| Lighting shift | 100% | 100% | 13% | 12% |
| Blur | 100% | 100% | 0% | 6% |
| Unfamiliar triangle | 0% | 0% | 0% | 0% |

At the fixed per-channel alpha=.025, both classifiers miss unfamiliar triangles despite perfect average precision on this fixture. The distinction between ranking and operating-point performance is important. Augmentation reduces lighting reviews slightly but worsens blur reviews, so it does not establish universal superiority. See `results/paired/report.json`.

### Saved-model video experiment

The augmented CNN and encoder are saved and reloaded, then used on a separate compressed generated lighting-shift video. The dual-channel system detects all 40 represented synthetic anomalies and flags 2 of 40 normal frames (5%). See `results/paired/report.json`.

### Additional research experiments

| Experiment | Evidence |
|---|---|
| Three spatial attention signals and five ablations | `examples/`, `robot_attention/core.py` |
| Learned object-level ensemble and calibration | `results/intelligence/report.json` |
| Neural vs raw-pixel visual representation | `results/representation/report.json` |
| Neural video retrieval and review | `results/video_memory/report.json`, `results/review_video/report.json` |
| Stress-test failure modes | `results/shift/report.json` |
| Tabular Q-learning vs three policies in a toy corridor | `results/simulation/report.json` |

The simulation is discrete, hypothetical and not connected to a physical robot or verified Gazebo environment.

## Repository map

| Path | Purpose |
|---|---|
| `robot_attention/` | Attention, neural learning, video, calibration, retrieval and model persistence |
| `scripts/train_local.py` | Local-data training and held-out evaluation CLI |
| `scripts/analyze_video.py` | Independent video inference CLI |
| `scripts/paired_benchmark.py` | Matched synthetic robustness experiment |
| `scripts/run_demo.py` | Reproducible experiment runner |
| `scripts/workbench.py` | Offline interactive HTML report generator |
| `tests/` | Regression and input validation tests |
| `results/` | Generated evidence and historical research summary artifacts |
| `docs/` | Research provenance, model card, limitations and verification |
| `.github/workflows/` | Lint, source audit, neural regression and workbench publishing on GitHub Actions |

## Model and data policy

Model bundles use numeric NPZ arrays, not pickle. The loader validates schema, parameter shapes/dtypes, finite values and bounded archive size. This is not a hardened untrusted-file sandbox or artifact signature; use trusted local bundles. Bundles contain reference/calibration images and can carry private data. The source-only audit rejects weight archives and common media formats. It is not a comprehensive security, privacy or licensing audit.

Optional local pretrained DINOv2 support is documented in the [development history](docs/DEVELOPMENT_HISTORY.md). Actual DINOv2 inference, VLM inference, LoRA fine-tuning and Gazebo execution remain unverified. No pretrained weights or private footage are distributed. External evaluation requires authorized data and group-disjoint annotations.

## Documentation and attribution

- [Model card](docs/MODEL_CARD_v1.5.md) — intended use, evaluation, privacy and failure modes.
- [Release validation](docs/RELEASE_VALIDATION_v1.6.txt) — executed checks and remaining blockers.
- [Research provenance](docs/RESEARCH_PROVENANCE.md) — original research and follow-on engineering distinction.
- [Development history](docs/DEVELOPMENT_HISTORY.md) — original attention methodology, earlier experiments and stage commands.
- [Source and data policy](docs/SOURCE_AND_DATA_POLICY.md) — publication constraints.
- [Changelog](CHANGELOG.md) — release progression.

The original research direction is Dr. Victor Benjamin's *LLM-Enhanced Dynamic Attention Mechanism for Robot Video Anomaly Detection*. This portfolio represents a student research component and subsequent experimental engineering, not the full study or a reproduction of its reported results. Source publication permission was confirmed by the student author; private research footage, labels, manuscripts and weights are excluded. No third-party rights or software license are implied.
