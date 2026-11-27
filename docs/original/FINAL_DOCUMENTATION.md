# FINAL DOCUMENTATION

This document is the comprehensive, research-quality narrative for the Robot Anomaly Detection project (LLaVA-OneVision-1.5). It explains the background, objectives, implementation details, experiments, debugging process, outputs, and recommendations. It is written to be read by a professor or a reviewer with technical knowledge.

-- Table of contents
1. Project background and goals
2. Why semantic anomaly detection matters
3. Data collection and preprocessing
4. Model architecture and adapter use
5. Image-token alignment
6. Deterministic logits-based scoring
7. Stage A (binary) and Stage B (semantic) logic
8. Alias design and scoring modes
9. Experiment chronology and results
10. Issues encountered and debugging chronology
11. Reproducibility & environment
12. Limitations and future work
13. Appendices: commands, file map, notable outputs

---

## 1. Project background and goals

The project aims to detect anomalous events in robot navigation video frames and assign semantic anomaly labels in a deterministic, reproducible manner. The key research goal is to replace brittle free-text generation with a stable, logits-based scoring pipeline that produces numeric evidence (log-probabilities) per candidate semantic label. This allows for interpretable thresholds and calibration.

Key constraints and design choices:
- Use `lmms-lab/LLaVA-OneVision-1.5-4B-Base` as the base model for vision+language.
- Load the processor from the base model only (to avoid processor-adapter mismatch).
- Use a PEFT adapter for task-specific tuning and load it into the base model for inference.
- Reuse the established image-token alignment method from `run_frame_anomaly_detection.py` for consistent input construction.
- Ensure determinism: use next-token log-probabilities rather than sampling.

## 2. Why semantic anomaly detection matters

Detecting anomalies (and classifying their semantic type) helps robotic systems recover from failures, log incident types for maintenance, and improve safety. Evaluating semantic labels provides deeper insight beyond a binary anomaly alarm and supports downstream blame attribution, recovery protocol selection, and dataset curation.

## 3. Data collection and preprocessing

- Raw videos were collected and stored in the repository root (e.g., `Robot video.mp4`).
- Frames were extracted into `robot_anomaly_project/extracted_frames/` following a structured layout: `robot_videoX/window_Y/frame_Z.jpg`. These frames map to specific timestamps/windows used for ground-truthing.
- A targeted 10-frame ground-truth set was prepared for fast iteration (list included in `semantic_detector_clean.py` targeted-mode mapping).
- Training manifests / compiled labels are available as `compiled_data.csv`, `merged_data.csv`, and `data.xlsx`.

Notes on frame extraction: see `frames.py` for the extraction tool and `README.md` for example usage.

## 4. Model architecture and adapter use

- Base model: `lmms-lab/LLaVA-OneVision-1.5-4B-Base` (processor loaded from this model).
- Adapter: a PEFT adapter trained on task data was stored at `robot_anomaly_project/outputs/anomaly_run_quick_test` and loaded into the base model at inference.
- Rationale: PEFT adapters permit lightweight fine-tuning for domain-specific tasks while keeping the heavy base model unchanged. This enables multiple adapters to be swapped in and out with minimal storage overhead.

## 5. Image-token alignment

Consistent image-token alignment is essential to ensure that token positions for image placeholders match how the base model expects them. The canonical steps used (from `run_frame_anomaly_detection.py`) are:

1. Use the base processor: `proc_out = processor(text=[''], images=[img], return_tensors='pt')`.
2. Extract `image_grid_thw` to compute `n_patches` (product of grid dims).
3. Determine `merge_size` via `processor.image_processor.merge_size` or `model.config.vision_config.spatial_merge_size`.
4. Compute `use_n = ceil(n_patches / merge_size)` — number of image tokens to include.
5. Build prompt text with `DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN * use_n + DEFAULT_IM_END_TOKEN + visible_text`.
6. Tokenize the prompt and merge `proc_out.pixel_values` into the model inputs.

This process ensures consistent token positions for candidate alias scoring.

## 6. Deterministic logits-based scoring

For each candidate phrase, the inference pipeline computes the sum of the logged conditional probabilities of the candidate tokens (relative to the prompt+image context). This is performed by:

1. Tokenize the candidate phrase (no special tokens added).
2. Concatenate `base_prompt_ids + candidate_ids` and run a forward pass.
3. For the candidate token positions, compute `log_softmax` over logits and extract the token log-probabilities.
4. Sum these log-probabilities: `semantic_score_raw`.
5. Optionally compute `semantic_score_normalized = semantic_score_raw / token_count`.

Advantages: deterministic, interpretable (log-prob sums), reproducible.

Limitations: raw sums favor short candidates; tokenization quirks and model priors can bias results.

## 7. Stage A and Stage B pipeline

- Stage A (binary): Compute `score_normal` (best normal alias) and `score_anomaly` (best alias across non-normal classes). Determine `delta = score_anomaly - score_normal`. If `delta` > threshold (configurable), classify as anomaly; else normal.
- Stage B (semantic): If anomaly, for each semantic class compute the best alias score (by metric chosen), then select the class with the highest score. Record `winning_alias_or_prompt` and both raw/normalized scores in outputs.

## 8. Alias design and scoring modes

Alias map: a mapping from semantic labels to multiple natural-language aliases. Example:
- `car_collision`: "car collision", "vehicle collision", "car turn collision"
- `stairs_fall`: "stairs", "stair fall", "robot falls on stairs"

Scoring modes implemented and tested:
- `raw_sum`: sum of token log-probabilities.
- `length_normalized`: `raw_sum / token_count`.
- Planned modes: `class_prompt_normalized` (score full-sentence prompts), `object_keyword_normalized` (short keywords).

## 9. Experiment chronology and main results

1. Implemented canonical runner `semantic_detector_clean.py` and validated with a 5-frame smoke test.
2. Ran a targeted-10 baseline (no alias): found poor anomaly recall.
3. Implemented alias-based scoring (raw_sum): anomaly detection improved, but semantic labels collapsed to a favored alias (short-phrase bias).
4. Implemented length_normalized scoring: short-phrase bias reduced, but collapse persisted to a different favored alias. Semantic accuracy on targeted-10: 2/10.

Key observation: binary anomaly detection is robust on curated frames; semantic classification needs additional calibration or supervised training for reliable per-class assignments.

## 10. Issues encountered and debugging chronology

- `semantic_short_run.py` became corrupted after many iterative edits — to prevent further corruption, a new canonical script `semantic_detector_clean.py` was created.
- A syntax indentation error was introduced during alias-normalized edits; it was located and fixed after `py_compile` flagged it.
- Warnings about `bitsandbytes` lacking GPU support and PEFT tied embeddings were logged — informational but not fatal.

## 11. Reproducibility & environment

Use the virtual environment available at `/RESEARCH_DATA_NOT_INCLUDED`. Required packages include `transformers`, `torch`, `peft`, `pillow`, `pandas`. See `SETUP.md` for exact commands and versions.

## 12. Limitations and future work

- Semantic collapse due to adapter/model priors and alias-tokenization issues is the primary limitation.
- Future work includes ablation across alias styles and prompts, collecting a small labeled calibration set to train a shallow classifier on vision features, and possibly re-training or re-tuning the adapter with balanced data.

## 13. Appendices
- Example commands, per-run output paths, and the targeted 10 list are included in the repository. See `PROJECT_SUMMARY.md` and `RESULTS_SUMMARY.md` for concise tables and metrics.
