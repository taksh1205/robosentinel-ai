# Known limitations, evidence boundaries and follow-up work

1. **No proprietary data or weights.** Full LLaVA/PEFT experiments cannot run from this ZIP alone. See `docs/original/FETCH_MODELS.md` for intended provenance.
2. **Image-space distance is not physical distance.** The attention prototype consumes normalized bounding-box centers and does not infer actual meters, speed, trajectory or likelihood of collision.
3. **No integrated model pipeline.** YOLO label conversion and attention scores work offline; the existing LLaVA semantic scripts and attention prototype are not wired into a measured end-to-end inference pipeline.
4. **Unverified model performance.** The reported historical ten-frame semantic accuracy is 20%; the original proposal's F1 0.85 is a different study, not an independently verified output of the public scripts.
5. **Small synthetic fixtures are only smoke evidence.** Neither accuracy nor robustness generalizes to real conditions without a rights-cleared, labeled, video-separated dataset.
6. **Context ratios are frequency proxies.** The proposed group/context prevalence lifts may be biased by annotation frequency and domain shift, and do not represent calibrated safety risk.
7. **Simulator and reinforcement learning remain outside scope.** No Gazebo scenes or policy training are provided.
8. **Source-only scan is scoped.** The release script catches obvious asset extensions and common key signatures; it is not a legal, privacy or dependency-vulnerability audit.

## Responsible next milestones

- Reconcile label taxonomy and measurement protocols with the research supervisor.
- Evaluate on authorized videos split by source and time; report per-class/confusion matrix and bootstrap uncertainty by video.
- Reproduce actual LLaVA+adapter scoring with immutable environment/weights digests; measure short-phrase alias bias and compare four prespecified scoring modes.
- Where evidence warrants it, compare different normalized attention combinations and integrate detector outputs into the semantic scorer.
- Keep robotics simulation and policy training as an **explicit future research** component until measured.
