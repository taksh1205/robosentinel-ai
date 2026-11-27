# Model card: RoboSentinel offline review bundle

## Intended use
Research demonstration and human review of visual novelty. Not a collision warning system, robot controller, or validated safety tool.

## Architecture and training
A 32-dimensional normalized CNN encoder with nearest-normal reference retrieval and a separate CNN with global mean/max pooling for binary supervised review. The paired experiment trains clean-only and augmented classifiers with equal sample counts (480), 15 epochs and identical optimizer settings. The augmented model sees generated lighting and blur transformations. Test scenarios have independent seeds (14400–14403); training uses 14100–14102 and 14199; reference and calibration use separate seeds (14200–14202 and 14300–14302). Both classifiers use the same pooled normal calibration images. This is a single seeded comparison, not a multi-seed estimate of causal effects.

## Evidence
`results/paired/report.json` contains the paired results. Both classifiers miss unfamiliar triangles at the fixed threshold even though ranking AP is 1.0. Augmentation reduces lighting false reviews by one percentage point and increases blur false reviews by six. The combined video workflow was separately checked on 80 compressed generated frames (seed 14500); recall 100%, normal review 5%. No real-world validation, zero-shot performance, per-domain false-review guarantee or temporal generalization is established. Motion regions are not semantic object detections.

## Persistence and privacy
The NPZ archive uses numeric arrays without pickle, validates parameter keys, shapes, dtypes and finite values, and bounds archive size. It is not an authenticated artifact or hardened untrusted-file sandbox. Use trusted local bundles only. Reference and calibration images are retained in the archive, so it can contain sensitive information. Do not commit it. The public source audit rejects NPZ files. Video reports may contain sensitive observations and must be reviewed before sharing.

## Reproducibility and limitations
The CLI runs on CPU without downloading models. Hardware-dependent runtime varies. The pretrained DINOv2 adapter and historical LLaVA/PEFT scripts are not verified with actual model weights; real robot footage and Gazebo remain unavailable. Both GitHub Actions workflows (source checks and neural regression) run on every push and pass. No model license or institutional release authorization is implied by the source audit.

## Local-data training

`train_local.py` accepts four disjoint manifest splits and trains both models locally. It rejects exact duplicate file content and cross-split group overlap, requires normal-only reference/calibration sets and evaluates only after fitting. It cannot detect visually similar or re-encoded duplicates. It resizes images to 64×64 and uses CPU inference; the default 2,000-image cap limits this experimental workflow. The local training API has been verified only on generated fixtures.
