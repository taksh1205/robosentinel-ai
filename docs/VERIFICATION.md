# Release verification — v0.3

**Scope:** Public, source-only engineering release based on the previously reviewed 34-file Robot Anomaly package. No protected frames, videos, original label manifest, adapters or pretrained weights included.

## Tests actually executed in preparation

| Gate | Result | Qualification |
|---|---|---|
| ZIP/source archive inspection | PASS | Previous 34-file source ZIP passed CRC check; original full 724-entry submission was inspected for research narrative but not repackaged |
| Public Python syntax | PASS | `python scripts/check_python_syntax.py` compiled archival scripts |
| Unit tests | PASS | 20 passing stdlib tests, including 15 attention tests, 3 YOLO bridge tests, and 2 preprocessing tests |
| Data split integrity | PASS | Same-video train/test overlap deliberately rejected in unit test |
| Synthetic attention ablation | PASS | Five named variants ran from synthetic JSON fixture; results cannot be generalized |
| Scoped public-asset scan | PASS | No prohibited research media or model-weight extensions in release tree |
| GitHub-hosted CI | PASS | Source-only checks and neural regression both pass on GitHub Actions (ubuntu-24.04) |
| Original LLaVA-OneVision and PEFT model inference | BLOCKED | Required base model, adapter, GPU environment and licensed footage absent |
| Original YOLO detector inference | BLOCKED | Original model weights and footage absent |
| Real-world accuracy validation | BLOCKED | Required independent reviewed labels and representative test corpus absent |
| Gazebo/RL simulation | NOT IMPLEMENTED | Project proposal milestone; no runnable pipeline shipped here |

## Specific scientific caution

The original research proposal reports performance for its own research runs, and the supplied student documentation reports 2/10 semantic-label accuracy in a limited experiment. Neither is recreated by the source-only release. The source-only synthetic ablation tests **algorithm mechanics**, not measured robot safety performance.

## Reproduction commands

```bash
python -m unittest discover -s tests -v
python scripts/check_python_syntax.py
python scripts/release_audit.py
python examples/make_synthetic.py
python -m robot_attention.cli --train examples/synthetic_train.json --test examples/synthetic_test.json --output examples/synthetic_ablation.json
```
