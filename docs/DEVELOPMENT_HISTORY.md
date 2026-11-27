# Original research and development history

**Undergraduate AI research · Python / PyTorch / YOLO / LLaVA-OneVision / PEFT · explainable attention · reproducible evaluation**

A source-only engineering portfolio built from autonomous-delivery-robot perception research. The project investigates how object detections, spatial context, and vision-language reasoning can help researchers identify anomalous navigation behavior in crowd-sourced robot footage. It also documents model failure modes instead of obscuring them behind a single accuracy number.

> **Status:** Tested **source-only attention and preprocessing baseline**, with original LLaVA-OneVision experiments preserved. **Not** a validated real-time collision warning system; **not** a reproduction of the lab's Gazebo or reinforcement-learning experiments. No participant data, private footage, original detection weights, or adapters are distributed.

## Research question and origin

The original research direction is **Dr. Victor Benjamin's “LLM-Enhanced Dynamic Attention Mechanism for Robot Video Anomaly Detection.”** The proposal combines crowd-recorded robot events, CODE/Visual-Spatial Attention Theory, multimodal models and three complementary attention signals. It discusses downstream simulation generation and reinforcement learning. This repository represents a student research *component* of that agenda, not the professor's full study or its reported results.

Original architecture and code artifacts investigated **YOLOv5** for bounding boxes, **LLaVA-OneVision** with a **PEFT adapter** for scene reasoning and deterministic candidate-label scoring, with depth estimation and environmental context explored in the wider research. LLaVA is used for semantic understanding; object localization belongs to the detector. The research notes document binary versus semantic failures, including class/alias bias.

## What is implemented here

| Component | Behavior | Verification |
|---|---|---|
| Original robot research scripts | Archived inference, data preparation and semantic-label scoring | Syntax only; model/data-dependent execution unverified |
| Portable frame/manifest tools | Reusable data preparation with no contributor-specific paths | Synthetic unit tests |
| YOLO detection adapter | Validates normalized YOLO boxes and converts them to object observations | Unit tests |
| Three attention features | Relevance to robot image center, category prevalence lift, scene-context prevalence lift | Unit tests and synthetic ablation |
| Video-separated evaluation | Fits priors on training video IDs; rejects overlap with evaluation videos | Unit tests |
| Five attention variants | No attention / relevance / group / context / full | Deterministic source-only demo |
| Security/data hygiene | Scoped check for videos, weights, images, keys, and restricted labels | Local source scan |

### Architecture

```mermaid
flowchart LR
  V[Authorized robot video] --> F[Frame extraction]
  F --> Y[YOLOv5 bounding boxes]
  Y --> N[Normalized object observations]
  N --> A{Three attention signals}
  T[(Training-video annotations)] --> P[Training-only category/context priors]
  P --> A
  A --> R[Ranked objects and ablation analysis]
  F --> M[LLaVA-OneVision + PEFT semantic scoring]
  R -. Future validated integration .-> M
  M --> E[Binary anomaly and semantic-label research]
  E -. Not implemented in this release .-> G[Gazebo / RL simulation]
```

The diagram distinguishes the existing **model-dependent research scripts** from the new **standalone attention evaluation**. A dotted connection is a future integration, **not** a functioning end-to-end link.

## Attention mechanisms and interpretation

The original paper identifies: **relevance-driven**, **group-focused**, and **context-modulated** attention. The new `robot_attention/` implementation gives researchers inspectable feature calculations from *already detected objects*:

- **Relevance:** `1 / (1 + Euclidean image-center distance)` with both centers normalized to `[0,1]`. It describes image geometry only, not physical meters or collision probability.
- **Group:** smoothed prevalence lift `P(category | labeled hazard) / P(category)` derived from *training observations only*. This is a normalized adaptation of the proposal's frequency-based motivation, **not an exact reproduction** of its unnormalized count equation.
- **Context:** smoothed prevalence lift `P(context | category) / P(context)`, also trained only on training observations. It is a descriptive frequency proxy, not proof that a category is hazardous in a specific environment.

The demonstration's combined score multiplies enabled signals. The combination and smoothing are engineering choices for a testable baseline, **not** published performance results. All five variants are evaluated with identical input observations and top-k settings.

## One-minute reproducible demonstration

Python **3.11+**, no GPU, model download, accounts or cloud access needed:

```bash
python -m unittest discover -s tests -v
python scripts/check_python_syntax.py
python scripts/release_audit.py
python examples/make_synthetic.py
python -m robot_attention.cli \
  --train examples/synthetic_train.json \
  --test examples/synthetic_test.json \
  --top-k 2 \
  --output examples/synthetic_ablation.json
```

The JSON contains **precision@k** and **recall@k** for selecting manually labeled hazardous *objects*. These are **not** anomaly detection accuracy, and synthetic results must never be quoted as empirical research findings. The evaluator rejects overlapping video identifiers to prevent near-duplicate frames from leaking across training and test.

### Input contract

Each row is an object annotation with `video_id`, `frame_id`, `object_id`, `category`, `context`, `x`, `y`, `robot_x`, `robot_y`, and `hazard` (`true/false`). All center coordinates are image-normalized. The `hazard` field is a supervised label used only to fit priors on the **training** set and to score predictions on the **test** set; it is never accessed by the prediction function.

For existing YOLO `.txt` detections, `robot_attention.yolo_bridge` validates lines of `class_index x_center y_center width height`. You must supply the class vocabulary, robot center, and scene context separately. A human-approved definition of *hazardous object* is needed before evaluating real footage.

## Findings from the original model experiments

The supplied research documentation records an early **five-frame smoke test** followed by a **targeted ten-frame** semantic-classification set. The best recorded semantic accuracy was **2/10 (20%)**. Raw log-probability alias scoring favored short phrases and collapsed toward `car_collision`; length normalization reduced token-count bias but did not resolve semantic-label collapse. See [original results](original/RESULTS_SUMMARY.md) and [limitations](original/LIMITATIONS_AND_NEXT_STEPS.md).

**Do not confuse** semantic-label accuracy, binary anomaly recall, object-triage precision@k, and findings from Dr. Benjamin's original proposal. The paper reports separate study-level outcomes (including an attention ablation F1 of 0.85), which **cannot be attributed to this student's runnable source** without reproducing its datasets, training protocol and evaluation. The 5,000+ frame and ~85% figures used in historical résumé descriptions are **not independently verified by the included source-only archive**.

## Directory guide

```text
robot_attention/             Pure-Python three-signal attention, YOLO bridge, evaluator and CLI
examples/                    Synthetic (non-research) fixtures and deterministic ablations
tests/                       Offline unit tests, boundary/security regressions
scripts/                     Original exploratory work and portable preparation utilities
docs/original/               Unmodified research narratives and reported experiment summaries
docs/                        Proposal mapping, evaluation protocol, honest release limitations
models_info/                 Adapter metadata only (no model weights)
results/                     Historic aggregate experiment summary only
.github/workflows/           Clean Python source-only CI checks
```

## Real model reproducibility

Original inference entrypoint: [`scripts/semantic_detector_clean.py`](../scripts/semantic_detector_clean.py). The archival scripts require **compatible dependencies, a permitted frame corpus and the corresponding LLaVA-OneVision base and PEFT adapter weights**. These are deliberately not included. Review [original model notes](original/FETCH_MODELS.md) and [reproduction guide](REPRODUCIBILITY.md) before attempting any model evaluation.

The original scripts are preserved for audit; they should not be characterized as an install-and-run full project. They may depend on particular Hugging Face APIs/hardware and must be configured and tested in an authorized research environment. Original model inference, full-dataset evaluation, Gazebo generation and RL training were **not performed** for this public release.

## Responsible release and research boundaries

This repository deliberately excludes raw robot footage, extracted frames, annotated labels, model binaries, adapter weights, private research records, and project-proposal manuscript text. Any external dataset or research model must be separately licensed and authorized. The project is for **research assistance and interpretability**, not safety certification or robot control.

For technical scope, see [research-to-code mapping](RESEARCH_PROVENANCE.md), [evaluation protocol](EVALUATION_PROTOCOL.md), [verified checks](VERIFICATION.md), and [known limitations](LIMITATIONS.md).

**Author:** Taksh Pathak · Undergraduate Research Assistant, Arizona State University. Original research direction: Dr. Victor Benjamin. This is a portfolio presentation of the student's research contributions and follow-on source-only engineering work.

## RoboSentinel AI — experimental neural extension

The independent extension adds trainable PyTorch attention fusion, a causal track-distance feature, ensemble disagreement, review prioritization and hypothetical SDF export. See [extension documentation](NEURAL_EXTENSION.md) for commands, evidence and limitations. Run `python scripts/neural_demo.py` after installing `requirements-neural.txt`; the optional Streamlit workbench reads its generated report. This is a synthetic research prototype, not a validated autonomous safety system.

## v0.5 — video-disjoint intelligence experiment

Run `python scripts/intelligence_demo.py` after installing `requirements-neural.txt`.
The report in `results/intelligence/report.json` includes held-out object scores,
logistic calibration, nearest training examples in standardized attention-feature
space, review flags and contiguous observed-track events. This is not DINOv2
retrieval or pixel-level tracking. Input observations must be chronological and
carry stable track IDs. Missing frames are not explicitly modeled.

Generated trajectories use 16 training, 6 calibration and 8 test videos with
label noise and an unseen category. Measured F1 is 0.6984, average precision
0.7994; Brier score changes from 0.1411 to 0.1449 (calibration worsened on this
fixture). Review fraction is 0.4156. These are synthetic results, not real-world
accuracy or evidence of safety. No pretrained vision models were executed.

## v0.6 video adapter

Run `pip install -r requirements-video.txt` then `python scripts/video_demo.py path/to/video.mp4 --output video_report.json`. Default frame differencing detects motion regions, not semantic hazards. Optional `pip install ultralytics` and `--weights path/to/local.pt` enable a YOLO adapter (not verified here). Reports include timestamps, image-plane boxes, track IDs and displacement; tracking is greedy centroid matching, not ByteTrack. No metric depth or safety decisions are inferred.

## v0.7 — learned visual memory

Run `python scripts/visual_memory_demo.py` to train a compact convolutional encoder on generated images and rank held-out images by distance to a normal-image embedding bank. The experiment uses separate generation seeds, supervised shape labels, and a training-only reference bank. Results are in `results/visual_memory/report.json`. This is a synthetic representation-learning experiment, not a pretrained DINOv2 model or a validated robot hazard detector. The original video pipeline remains separate; end-to-end neural video fusion is not yet verified.

## v0.8 — Integrated video visual memory

Run `python scripts/video_memory_demo.py` after installing neural and video requirements. The pipeline trains the existing CNN, builds a normal reference bank, estimates a novelty threshold on a separate normal calibration split, decodes an actual generated AVI, retrieves nearest reference embeddings and groups consecutive flagged samples into timestamped review events. Output: `results/video_memory/report.json`. The API `robot_attention.video_memory.score_video` also accepts a local video and caller-provided trained encoder and independent reference/calibration images. The caller is responsible for avoiding dataset leakage. Motion tracks are contextual observations, not fused hazard predictions. The decoder makes two passes; use immutable local inputs. Thresholds are empirical novelty quantiles, not calibrated hazard probabilities.

Measured generated-shape experiment: 80 frames, 13 flagged, AP 0.6093, ROC-AUC 0.6425. These modest results do not establish real-world accuracy or improvement over v0.7 (different evaluation split and video compression). All 35 tests passed locally. Pretrained inference, dashboard execution and physical robot validation remain unverified.

## v0.9 — Evidence-grounded review queue

Run `python scripts/evidence_demo.py` after the video-memory demo. The review queue combines neural novelty with image-plane track displacement and retains frame and track provenance. Priority 2 means both signals fired, priority 1 means one fired, and priority 0 means neither fired. These are heuristic review priorities, not hazard probabilities. The displacement threshold (0.02 normalized image units per sampled observation) is a fixed experimental default, not a learned or validated safety threshold. The generated 80-frame report contains nine priority-2 observations. No VLM or metric depth inference was executed.

## v1.0 — Offline research workbench and policy learning

**Quick start (Python environment with PyTorch, NumPy, scikit-learn and OpenCV):**

```bash
pip install -r requirements-neural.txt -r requirements-video.txt
python scripts/run_demo.py
python -m pytest -q
```

Open the published `results/workbench.html` (or your rerun's `build/results/workbench.html`) in a browser. It is self-contained and requires no server, API key or external JavaScript. Explore the neural novelty timeline, filter review priority, inspect frame/track evidence and compare hypothetical navigation policies. The seven-stage demo regenerates all extension experiment reports. The older optional Streamlit dashboard is retained but not required.

The new tabular Q-learning experiment uses 1,000 training episodes and 200 disjoint test seeds, 20 steps per episode. Test collision rates: stay 42.925%, random 42.425%, greedy immediate obstacle avoidance 8.05%, Q-learning 6.45%. The simulator exposes the next obstacle row and uses discrete lanes; it is not learned from video, is not a DQN or Gazebo experiment, and does not establish physical safety. The comparison is intentionally limited to this toy environment.

Local validation: 43 tests and four subtests passed; 29 scripts compiled; full seven-stage demo executed; Chromium HTML-content smoke test verified 80 review rows, nine priority-2 rows, filtering, evidence inspection, four policy rows and no JavaScript errors. Local file URL navigation was blocked by the test environment, so browser content injection was used. Pretrained vision-language inference, LoRA fine-tuning, real-world validation and hosted GitHub CI remain unverified. No public data or model license clearance is implied by the scoped asset scan.

## v1.1 — Representation benchmark and calibrated review

Run `python scripts/representation_benchmark.py` for a fixed four-split comparison of raw pixels and the trained CNN, including average precision, ROC-AUC, review rates and runtime. The normal-only reference and calibration splits are independent of training and test. At alpha=0.05 the finite-sample conformal p-value is a novelty ranking, not a hazard probability; its marginal false-review guarantee requires exchangeability of normal calibration and test observations and does not extend to correlated video frames or distribution shifts.

Optional local DINOv2: install `requirements-pretrained.txt` alongside the existing neural/video dependencies, obtain authorized Hugging Face-format DINOv2 safetensors and processor/config files in a local directory, then run `python scripts/representation_benchmark.py --dinov2 /path/to/model`. This adapter is local-only, rejects remote code and requires safetensors. Actual pretrained inference has not been verified in this environment. The conformal benchmark is separate from the existing video quantile threshold, which now tolerates floating-point roundoff at equality.

On the frozen generated-shape test, pixel AP=0.5329 and CNN AP=0.6534; ROC-AUC=0.5044 and 0.6239 respectively. Both reviewed 5% of normal images; CNN reviewed only 12.5% of anomalous images at this operating point (pixels 8.75%). These weak recall results preclude safety claims. See `results/representation/report.json`. No real-world data or model weights are bundled.

## v1.2 — Supervised review and external evaluation

`python scripts/recall_benchmark.py` compares the existing nearest-normal method, its original supervised classification head, and a new CNN with global mean/max pooling. All three use the same fresh generated train/reference/calibration/test splits (seeds 301–304, 640 training images and 400 test images). At nominal alpha=.05, recall/observed normal review rates are respectively 66.5%/3%, 66%/3.5%, and 100%/4%. This is an easy binary synthetic shape task with known labeled anomaly categories, **not** a real-world accuracy result or proof of unseen-anomaly detection. The v1.1 benchmark used different splits and training sizes, so its 12.5% recall is not a controlled before/after comparison. The original novelty model remains unchanged. The new supervised scorer is a separate benchmark/API, not yet used by the existing video pipeline.

To evaluate DINOv2 on authorized local images, install the pretrained requirements and prepare a CSV with `path,group,split,label` columns. Use paths relative to the data root, group IDs identifying independent source videos or sessions, splits `reference`, `calibration`, and `test`, and binary labels (0 normal, 1 anomaly). Reference/calibration must be normal only. Both labels must appear in test. Keep groups disjoint. The CLI checks path containment, duplicate paths/inodes, groups and labels; it cannot detect renamed copies or mislabeled groups. Keep your private data and manifest outside the public repository.

```bash
python scripts/evaluate_local.py --manifest /local/manifest.csv --root /local/images --dinov2 /local/dinov2 --output /local/report.json
```

The report contains aggregate metrics only. Pretrained DINOv2 inference could not be executed locally (Transformers absent and Hugging Face DNS resolution failed). The evaluator is tested with a deterministic test encoder, not DINOv2 weights. Real robot footage, VLM execution, VLM LoRA fine-tuning, Gazebo and hosted CI remain unverified. No deployment or safety claim is made.

## v1.3 — Integrated dual-channel video review

```mermaid
flowchart LR
  V[Local video] --> D[Single-pass bounded decoding]
  D --> T[Motion tracking]
  D --> N[Neural reference memory]
  D --> C[Supervised review CNN]
  N --> P[Normal-only calibration]
  C --> P
  P --> R[Shared review budget]
  T --> R
  R --> E[Frame evidence and review events]
```

Run `python scripts/run_demo.py --stage review_video_demo` from the repository root after installing `requirements-neural.txt` and `requirements-video.txt`. The combined report is written to `results/review_video/report.json`. The original video pipeline and dashboard remain available; the dashboard still displays the original novelty report. The new API `robot_attention.review_video.analyze_review_video` accepts trained CPU models and independent normal reference/calibration images. It is an offline review aid, not a robot controller.

On 400 generated MJPEG frames (200 per class), the new supervised CNN and combined pipeline each recalled 100% of represented synthetic anomalies; normal-review rates were 1% and 1.5%, respectively. Novelty alone recalled 16% at its allocated 2.5% nominal budget. Combined review uses two conformal p-values with a Bonferroni allocation of the nominal 5% budget, assuming exchangeable normal observations. No video-wide guarantee or real-world performance is claimed. The synthetic frames are independent generated shapes, not realistic continuous robot trajectories. The combined method did not improve recall over the supervised CNN on this fixture.

All ten demo stages were verified across separate invocations. `python scripts/run_demo.py` runs every stage; use repeated `--stage` flags to resume selected stages if a host time limit interrupts a run. Full uninterrupted execution was not verified. Pretrained DINOv2/VLM execution and LoRA remain unverified: Transformers/PEFT and model weights were unavailable and Hugging Face DNS resolution failed. Authorized real-world data and Gazebo are still required for external validation.

## v1.4 — Distribution-shift evaluation and integrated workbench

Run `python scripts/shift_benchmark.py` followed by `python scripts/workbench.py`.
The frozen stress test compares novelty, known-class and combined review on four generated scenarios. The mitigation is a separate supervised experiment with augmented training and pooled normal calibration; it is not yet the default video model. Different seeds are used for the mitigation test, so the comparison is descriptive, not paired. The original classifier flagged 100% of normal lighting-shift and blurred images; the augmented classifier flagged 13% and 1%, respectively, while retaining 100% recall on those generated classes. Unseen triangle recall was only 56%. A pooled calibration budget does not guarantee per-domain or video-level false-positive control. No real-world safety claim is made.

The workbench displays the dual-channel video report, filterable frame evidence and distribution-shift results. Open `results/workbench.html` locally. The full runner includes the shift benchmark, and all twelve stages complete in one uninterrupted run (v1.6, locally and in CI). Individual stages can be selected with `--stage`.

Verification: 62 tests and four subtests, 34 script compilations, source-only audit, new benchmark and Chromium interaction checks passed. Existing v1.3 results are preserved, not represented as newly rerun. Transformers/PEFT and local pretrained weights are unavailable; DINOv2, VLM, LoRA, Gazebo and authorized robot-footage evaluation remain unverified. No GitHub publication is claimed.
