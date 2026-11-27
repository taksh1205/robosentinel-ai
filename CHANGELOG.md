# Changelog

## v1.6 — Engineering maintenance

- Format and lint all maintained code with ruff (enforced in CI). Archival LLaVA/YOLO research scripts are excluded and byte-for-byte unchanged.
- Reruns write to `build/results/` (git-ignored) and record `ENVIRONMENT.json`; `run_demo.py --publish` refreshes the published `results/` deliberately.
- Document measured cross-environment variation: the paired benchmark reproduces identically, while some small synthetic experiments differ by CPU kernel family and PyTorch version.
- Pin CI to ubuntu-24.04; add lint/format and source-manifest checks; neural CI uploads its reports and environment.
- Add a GitHub Pages workflow that publishes the interactive workbench.
- Add `scripts/source_manifest.py` to regenerate and verify `SOURCE_MANIFEST.json`.
- Move superseded validation records to `docs/history/`; fix ten broken relative links in the development history.
- Correct stale statements that hosted CI had not run; both workflows pass on GitHub Actions.

## v1.5 — Reusable offline inference

- Add pickle-free versioned model bundles, shape/dtype checks and archive size bounds.
- Add manifest-driven local supervised training and held-out evaluation, with exact file-content duplicate and group leakage checks.
- Add independent video inference CLI and connect augmentation-trained models to the existing dual-channel pipeline.
- Add equal-sized paired robustness comparison, including negative unfamiliar-category results.
- Add CI commands, privacy guidance and model card.
- Preserve previous experiments and tests; pretrained and real-world validation remain open. 

## v0.3 — Proposal-aligned research portfolio hardening (November 2026)

- Recovered the original project proposal's relevance-driven, group-focused and context-modulated attention formulation and documented attribution to Dr. Victor Benjamin.
- Preserved the source-only LLaVA-OneVision/PEFT and YOLO research scripts without rewriting historical evidence.
- Added auditable, pure-Python object-attention signals with explicit normalization and smoothing decisions; these are **new follow-on engineering**, not claimed reproduction of paper results.
- Added YOLO text-label bridge, object-level ablation evaluator, video-disjoint split guard, synthetic test fixtures, and reproducible CLI.
- Added automated unit tests, source-only asset checks and CI workflow.
- Replaced ambiguous ~85% claims with direct evidence distinctions: proposal ablation F1 versus archived semantic results versus synthetic engineering demonstration.
- Added methodology, limitations, source attribution and release verification documentation.

## Earlier reviewed source package

- Curated original LLaVA semantic anomaly scripts, historical summary artifacts, portable preprocessing and basic synthetic tests.

## v0.4 experimental extension
- Preserve v0.3 source and tests; add learned attention fusion, review queue, scenario export and optional report dashboard.
- 24 tests passed locally (including original 20); synthetic demo executed. Real-video and GPU verification pending.

## v0.5
- Added video-disjoint calibration experiment, attention-feature retrieval and track event aggregation.
- Added noisy synthetic trajectories with held-out category and three regression tests.
- Recorded calibration degradation rather than claiming improvement.

## v0.6
- Added bounded video decoding, motion baseline, centroid tracking, optional local YOLO adapter and regression tests.

## v0.7
- Added trainable pixel encoder, normalized embeddings and nearest-normal retrieval.
- Added seeded synthetic image benchmark and three regression tests.
- Preserved v0.6 functionality; 33 tests passed locally.

## v0.8
- Connect CNN visual memory to decoded video, independent normal calibration, timestamped review events and reference retrieval.
- Add end-to-end generated AVI benchmark and two regression tests (35 passing locally).

## v0.9
- Added evidence-grounded review ranking, provenance and invalid-score regression tests.
- Executed full pytest suite: 40 passed, 4 subtests passed. Generated 80-frame review queue.

## v1.0
- Added reproducible tabular Q-learning and three policy baselines in a hypothetical discrete corridor.
- Added self-contained interactive HTML workbench and unified seven-stage demo.
- Removed generated AVI from distribution; retained numerical evidence.
- Verified 43 tests, four subtests, 29 script compilation checks and browser interactions locally.
- No claims of pretrained inference, Gazebo, LoRA, or real-world safety validation.

## v1.1
- Added independent representation comparison, finite-sample novelty calibration and optional local DINOv2 adapter.
- Fixed numerical threshold equality in video novelty scoring.
- Added six regression cases and integrated benchmark into demo and CI.

## v1.2
- Add supervised CNN with global pooling and frozen same-split comparison against existing novelty and classification scores.
- Add group-isolated external image evaluation CLI with validation and aggregate-only output.
- Include the new benchmark in the offline demo and CI configuration.
- Preserve legacy models and tests; pretrained weights and authorized real data remain external prerequisites.

## v1.3
- Integrate supervised CNN and reference novelty in a single-pass bounded video workflow; independent normal calibration and explicit shared review budget.
- Add independent compressed-video benchmark and three regression tests (60 tests and four subtests passed).
- Add selectable, timed demo stages; all ten stages passed across separate invocations, not one uninterrupted run.
- Pretrained inference, LoRA, real-world validation and Gazebo remain unverified.

## v1.4 — Robustness and workbench integration

- Added frozen synthetic lighting, blur and unseen-category stress tests, plus a separate augmented-training mitigation experiment.
- Integrated dual-channel frame evidence and robustness comparison into the offline workbench.
- Added two regression checks and included the stress benchmark in the demo runner and neural CI configuration.
- Preserved all prior tests and results; 62 tests and four subtests passed. Chromium interaction checks passed. Foundation-model execution and real-world validation remain blocked.
