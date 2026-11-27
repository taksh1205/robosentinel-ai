"""Supervised review scoring; scores are not real-world hazard probabilities."""

import numpy as np
import torch
from torch import nn

from .visual_memory import tensor


class ReviewNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 24, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(24, 32, 3, padding=1),
            nn.ReLU(),
        )
        self.head = nn.Linear(64, 2)

    def forward(self, x):
        h = self.features(x)
        return self.head(torch.cat([h.mean((2, 3)), h.amax((2, 3))], dim=1))


def fit(images, labels, epochs=25, seed=7):
    torch.manual_seed(seed)
    x = tensor(images)
    y = torch.as_tensor(labels, dtype=torch.long)
    if y.ndim != 1 or len(y) != len(x) or set(y.tolist()) != {0, 1} or epochs < 1:
        raise ValueError("Expected both classes and positive epochs")
    model = ReviewNet()
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    gen = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        for ids in torch.randperm(len(x), generator=gen).split(64):
            opt.zero_grad()
            loss = nn.functional.cross_entropy(model(x[ids]), y[ids])
            loss.backward()
            opt.step()
    return model.eval()


@torch.inference_mode()
def score(model, images):
    x = tensor(images)
    outputs = []
    for b in x.split(64):
        p = model(b)
        outputs.append((p[:, 1] - p[:, 0]).cpu().numpy())
    return np.concatenate(outputs)
