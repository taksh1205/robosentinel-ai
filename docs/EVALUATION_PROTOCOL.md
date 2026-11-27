# Evaluation design and failure analysis

## Core question

Given externally produced, validated object boxes and an approved annotation taxonomy, can attention features improve the **ranking of hazardous objects for review** compared with unweighted selection? This is *object triage*, not collision prediction or video anomaly detection.

## Data and splits

- Annotate objects with `video_id`, `frame_id`, `object_id`, `category`, `context`, normalized center geometry and a reviewed binary `hazard` label.
- Split at **source video level** before fitting any frequency priors; do not split adjacent frames independently.
- Fit category and context priors on the training split only. The evaluator hard-fails if any `video_id` appears in both train and test.
- Record exact annotated object counts, positives, and which contexts/categories appear in train/test. Score every held-out video once.
- Tune top-k, smoothing, thresholds and prompt patterns only on training/validation—not on the final held-out test set.
- Prefer independently reviewed multiple annotators and measure agreement before treating labels as ground truth. Define what constitutes a hazard, relevance, navigation error and semantic class.

## Controlled attention ablations

Compare five choices on identical objects: no attention, relevance only, group only, context only and all three. Report selected objects, true-positive counts, precision@k and recall@k. A frame without labeled hazards contributes no positive cases; if an entire set has none, recall is recorded as **undefined**, not silently 0 or 1. Fixed `object_id` tie-breaking ensures deterministic results.

A synthetic fixture is provided to test implementation mechanics, but **must not** be cited as a new scientific benchmark. Future evaluation should report confidence intervals grouped by video, model and dataset provenance, not only frame counts.

## Semantic-stage research

The original LLaVA OneVision scoring experiment uses next-token log probability of alias candidates. Compare raw log-prob sums and token-length normalization, with semantic-class per-alias results, class distribution, confidence/calibration checks and a confusion matrix; in addition, report binary anomaly precision/recall separately. Avoid selecting a preferred class on the evaluation set and then reporting that result on the same data as unbiased accuracy.

**Known historical problem:** semantic label collapse and alias-length effects, with best documented 2/10 accuracy on a small curated set. Additional candidate-phrase normalization is a hypothesis, not a verified fix.

## Excluded / unverified

This package does not evaluate video-incident detection accuracy, depth-estimation fidelity, camera pose, physical distances, fine-tuning gains, YOLO detector quality, Gazebo generation, navigation success or real-time latency. All such claims require the respective licensed data, trained weights and measured experiments.
