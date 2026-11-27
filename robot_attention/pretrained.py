"""Optional local-only DINOv2 encoder; no downloads or remote code."""

from pathlib import Path

import numpy as np


class DinoEncoder:
    def __init__(self, directory, device="cpu"):
        path = Path(directory)
        if not path.is_dir():
            raise ValueError("Supply an existing local model directory")
        import torch
        from transformers import AutoImageProcessor, AutoModel

        self.torch = torch
        self.device = device
        self.processor = AutoImageProcessor.from_pretrained(
            str(path), local_files_only=True, trust_remote_code=False
        )
        self.model = (
            AutoModel.from_pretrained(
                str(path), local_files_only=True, trust_remote_code=False, use_safetensors=True
            )
            .to(device)
            .eval()
        )
        if self.model.config.model_type != "dinov2":
            raise ValueError("Expected DINOv2 model")

    def encode(self, images, batch_size=16):
        if not images or batch_size < 1:
            raise ValueError("Empty input or invalid batch size")
        outputs = []
        with self.torch.inference_mode():
            for start in range(0, len(images), batch_size):
                rgb = [
                    np.ascontiguousarray(im[:, :, ::-1])
                    for im in images[start : start + batch_size]
                ]
                inputs = self.processor(images=rgb, return_tensors="pt").to(self.device)
                vectors = self.model(**inputs).last_hidden_state[:, 0]
                outputs.append(self.torch.nn.functional.normalize(vectors, dim=1).cpu().numpy())
        return np.concatenate(outputs)
