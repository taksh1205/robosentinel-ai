# Project Summary

This document summarizes the project goals, datasets, key experiments, and final outcomes in concise form for a technical reviewer.

Project goal
- Build a deterministic per-frame anomaly detection system and assign semantic anomaly labels using a LLaVA-OneVision base model with a local PEFT adapter.

Key components
- Data: extracted frames in `robot_anomaly_project/extracted_frames`.
- Model: `lmms-lab/LLaVA-OneVision-1.5-4B-Base` + local adapter at `robot_anomaly_project/outputs/anomaly_run_quick_test`.
- Canonical runner: `robot_anomaly_project/scripts/semantic_detector_clean.py`.
- Outputs: `robot_anomaly_project/outputs/*` with JSON and CSV per run.

Major experiments
- 5-frame smoke test: validated pipeline and alignment.
- Targeted-10 tests: baseline → alias raw → alias length_normalized; semantic accuracy peaked at 2/10 while anomaly detection improved.

Notable findings
- Deterministic logit scoring is reproducible and interpretable.
- Alias-based scoring improved anomaly recall but semantic labels suffered collapse due to model priors and tokenization bias.

Where to find things
- Scripts: `robot_anomaly_project/scripts/`
- Data manifests: `compiled_data.csv`, `merged_data.csv`, `data.xlsx`
- Outputs: `robot_anomaly_project/outputs/`
