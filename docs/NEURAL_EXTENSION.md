# RoboSentinel AI — experimental neural extension

This independent extension preserves the v0.3 research source. Three independently initialized MLPs learn fusion of the existing attention signals and a causal image-distance change proxy. Object IDs must be stable tracks and input must be chronological; no tracker is implemented here. Ensemble spread and unknown categories are review heuristics, not calibrated uncertainty. The evidence fields are input features, not causal explanations or saliency. The SDF export is a hypothetical static obstacle, not a recovered scene or verified Gazebo world. No physical robot control is supported.

## Run

    pip install -r requirements-neural.txt
    python -m pytest -q
    python scripts/neural_demo.py
    streamlit run dashboard.py

The demo writes JSON predictions, review queue, five original ranking ablations, and hypothetical scenario JSON/SDF. The tiny original synthetic fixture produced precision, recall, F1 and AP of 1.0 in this environment; this is only a smoke test and does not establish generalization. Ranking metrics and binary classification metrics are different tasks and cannot be compared directly. No private data, GPU model inference, real-video benchmark, calibration, embedding retrieval, fine-tuning, reinforcement learning or Gazebo execution was performed. Streamlit was not installed in the verification environment, so the dashboard was not launched. Existing historical model scripts are preserved, not newly validated.
