"""Trainable visual representation and nearest-normal novelty, not safety inference."""

import cv2
import numpy as np
import torch
from torch import nn


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(512, 32),
        )

    def forward(self, x):
        return self.net(x)


def tensor(images):
    if not images:
        raise ValueError("Empty image collection")
    return (
        torch.from_numpy(
            np.stack([cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), (32, 32)) for im in images])
        )
        .permute(0, 3, 1, 2)
        .float()
        / 255
    )


def train(images, labels, epochs=30, seed=7):
    torch.manual_seed(seed)
    x = tensor(images)
    y = torch.tensor(labels, dtype=torch.long)
    if len(y) != len(x) or set(y.tolist()) != {0, 1}:
        raise ValueError("Both binary classes required")
    model = Encoder()
    head = nn.Linear(32, 2)
    opt = torch.optim.Adam(list(model.parameters()) + list(head.parameters()), lr=0.003)
    for _ in range(epochs):
        opt.zero_grad()
        loss = nn.functional.cross_entropy(head(model(x)), y)
        loss.backward()
        opt.step()
    return model.eval(), head.eval()


@torch.no_grad()
def embed(model, images):
    return nn.functional.normalize(model(tensor(images)), dim=1).numpy()


class Memory:
    def __init__(self, vectors, ids):
        self.vectors = np.asarray(vectors)
        self.ids = list(ids)
        if (
            self.vectors.ndim != 2
            or len(self.vectors) != len(self.ids)
            or not self.ids
            or len(set(self.ids)) != len(self.ids)
            or not np.isfinite(self.vectors).all()
        ):
            raise ValueError("Invalid memory")

    def query(self, vector, k=3):
        v = np.asarray(vector)
        if v.shape != self.vectors.shape[1:] or not np.isfinite(v).all() or k < 1:
            raise ValueError("Invalid query")
        d = np.linalg.norm(self.vectors - v, axis=1)
        return [
            {"id": self.ids[i], "distance": float(d[i])} for i in np.argsort(d, kind="stable")[:k]
        ]
