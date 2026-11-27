# Research origin, provenance, and attribution

## Exact original source recovered

**Dr. Victor Benjamin**, *LLM-Enhanced Dynamic Attention Mechanism for Robot Video Anomaly Detection* (original project paper supplied in the research history). The manuscript is intentionally **not included** in the public code archive. It develops a design-science framework for crowd-sourced delivery-robot videos and CODE/Visual-Spatial Attention Theory.

The paper's attention mechanisms (pp. 8–9) are:

1. **Relevance-driven**: inverse robot/object distance. The paper presents `1 / (1 + distance(object, robot))`.
2. **Group-focused**: anomaly-associated object category frequency relative to overall category frequency; it motivates emphasizing categories common in anomaly data.
3. **Context-modulated**: relative category frequency in an environment or scene context.

The paper also reports its own simulated navigation experiments and attention ablations (including a full-pipeline F1 of 0.85 in Table 2, p. 12). **Those are results from the original manuscript**, not experiments reproduced or verified in this repository. It describes Gazebo world generation and reinforcement-learning evaluation that are **not implemented by these public student scripts**.

## Student research artifact lineage

The original supplied submission archive `Taksh_Robot_Anomaly_Project_Submission: 2.zip` included `Scripts/`, `Documentation/`, `Models_Info/`, `Manifests_and_Labels/`, `Important_Outputs/`, and `Exploratory_Notebooks/`. This public release starts from the earlier **source-only** portfolio package, preserving the original script files and research narrative while excluding restricted materials. The complete raw submission ZIP is **not** committed.

In earlier project discussions, the robot pipeline used a custom YOLOv5 detector (`best.pt`) for robot bounding boxes and YOLOv5s (`yolov5s.pt`) for scene objects. LLaVA-OneVision was the scene/semantic reasoning component: **it is not a source of frame-accurate bounding boxes**. Exploratory work also involved depth estimation, attention variants and fine-tuning. Those historical experiments are not recreated by the new pure-Python attention scoring module.

The source archive's documented LLaVA-OneVision+PEFT pipeline performs binary anomaly/normal and semantic-class alias scoring. It records a limited 2/10 best semantic-label result. The new `robot_attention` code is a separate **transparent, theory-inspired prototype** intended to expose features and ablations without redistributing protected datasets or pretending to run a transformer.

## Explicit separation of what is measured

| Source | Measurement | Responsible interpretation |
|---|---|---|
| Benjamin research manuscript | Simulated ablation metrics; full attention F1 0.85 in Table 2 | Lab/paper result; cannot be claimed as independently reproduced student code |
| Student research notes | 2/10 semantic accuracy on a targeted set; class collapse | Historical reported experiment; inaccessible model/frames prevent fresh verification |
| `results/logits_manifest_eval_summary.csv` | Threshold sweep with 3 true positives plus false positives | Historical aggregate; small sample, do not generalize |
| Public `examples/` | Deterministic object-ranking precision@k and recall@k | Synthetic unit/demo result, not real robot safety performance |

## Permission and data governance

The user confirmed lab permission to publish source code while excluding research datasets and model weights. The release nonetheless excludes third-party manuscript content, video frames, participant/annotator records and large model artifacts. Publication approval does **not** imply that public footage or provider models can be redistributed. External dependencies and research materials retain their respective terms.
