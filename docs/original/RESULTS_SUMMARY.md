# Results Summary

This file summarizes the most important runs and observed metrics.

Runs and locations
- 5-frame smoke: `outputs/semantic_detector_clean_out/results.json`, `results.csv`
- Targeted-10 baseline: `outputs/semantic_detector_targeted_10/results.json`, `results.csv`
- Targeted-10 alias (raw): `outputs/semantic_detector_alias_targeted_10/results.json`, `results.csv`
- Targeted-10 alias (length_normalized): `outputs/semantic_detector_alias_norm_targeted_10/results.json`, `results.csv`

Key metrics (targeted-10)
- Semantic accuracy: 2 / 10 = 20% (best observed so far)
- Binary anomaly detection: recall significantly improved from baseline to alias-based runs

Summary of behaviors
- Raw-sum alias scoring favored short phrases and caused collapse into `car_collision` labels in some runs.
- Length normalization reduced short-phrase bias but the model still favored a different dominant alias (e.g., `fire_truck_conflict`).

Recommendation: run a 4-mode ablation (raw_sum, length_normalized, class_prompt_normalized, object_keyword_normalized) on the targeted-10 set and then run a 30-frame test in the best mode before final submission.
