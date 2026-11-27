# Fetch Models & Adapter

This document explains which large model files are intentionally excluded from the submission and how to obtain them.

Base model (not included)
- Model ID: `lmms-lab/LLaVA-OneVision-1.5-4B-Base` (Hugging Face)
- Reason excluded: large model weights are not included to keep the submission compact. The model can be downloaded from Hugging Face with `transformers` APIs; provide credentials if required.

Adapter checkpoint (local)
- Path in repo (if present): `robot_anomaly_project/outputs/anomaly_run_quick_test`
- This adapter contains task-specific weights trained locally. If the checkpoint is large, it is not included; instead we provide an `adapter_manifest.json` describing the files. To use the adapter, download the checkpoint folder and pass it to `--adapter`.

How to fetch (example)
1. Install `git-lfs` if necessary.
2. If the base model is private, use `huggingface-cli login`.
3. Use `transformers`/`huggingface_hub` to download:

```python
from transformers import AutoProcessor, AutoModelForCausalLM
processor = AutoProcessor.from_pretrained('lmms-lab/LLaVA-OneVision-1.5-4B-Base')
model = AutoModelForCausalLM.from_pretrained('lmms-lab/LLaVA-OneVision-1.5-4B-Base')
```

Adapter usage
```bash
# point --adapter to the adapter folder containing peft checkpoint files
--adapter /path/to/anomaly_run_quick_test
```

Approximate sizes (estimates)
- Base model: several GB (depends on format)
- Adapter: MBs to a few hundred MB (depends on format)
