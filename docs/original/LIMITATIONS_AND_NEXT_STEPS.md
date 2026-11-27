# Limitations and Next Steps

This document summarizes the known limitations of the current work and concrete next steps for future improvement.

Limitations
- Semantic label collapse: The semantic labeling stage often collapses to a small set of favored aliases. This happens under multiple scoring modes and is likely caused by adapter/base-model priors, alias tokenization effects, and scoring metric sensitivity.
- Limited labeled validation: Current targeted evaluation uses a small 10-frame set for rapid iteration. This is insufficient to claim generalization across the dataset.
- Heuristic scoring calibration: The current scoring uses raw-sum or simple length-normalized metrics without learned calibration or per-class offsets.
- Environment constraints: The current environment runs on CPU in this workspace and bitsandbytes lacks GPU support, which limits large-scale testing speed.

Next steps (researcher actions)
1. Run the planned 4-mode ablation on the targeted-10 set (raw_sum, length_normalized, class_prompt_normalized, object_keyword_normalized) and produce `semantic_ablation_summary.csv`.
2. Expand the validation dataset to 30–100 frames balanced across classes for robust evaluation.
3. Perform prompt engineering and tokenization-aware alias variants (leading space vs no leading space) to reduce collapse.
4. If ablation fails, build a small calibration dataset and train a lightweight classifier on vision embeddings (extract embeddings from model and train an MLP).
5. Consider re-training or re-tuning the adapter with balanced class examples and contrastive objectives.

Operational next steps (packaging)
- Create `adapter_manifest.json` with precise file names and checksums for adapter artifacts or include the compressed adapter archive separately if size allows.
- Prepare `sample_frames/` and strip notebook outputs before zipping.

Contact
- For help implementing the calibration classifier or re-training the adapter, reach out to the project maintainer.
