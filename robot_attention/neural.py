"""Experimental learned attention fusion; scores are not certified safety probabilities."""

import math

import torch
from torch import nn

from .core import ReferenceCounts, score_observation


class Fusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(6, 24), nn.ReLU(), nn.Linear(24, 12), nn.ReLU(), nn.Linear(12, 1)
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def features(o, priors, previous=None):
    s = score_observation(o, priors)
    delta = (
        0.0
        if previous is None
        else math.hypot(previous.x - previous.robot_x, previous.y - previous.robot_y)
        - s["image_center_distance"]
    )
    return [
        s["relevance"],
        math.log(s["group_lift"]),
        math.log(s["context_lift"]),
        delta,
        float(previous is not None),
        s["image_center_distance"],
    ]


def matrix(rows, priors):
    # Caller supplies chronological frames; never share state across videos.
    prev = {}
    out = []
    for o in rows:
        k = (o.video_id, o.object_id)
        out.append(features(o, priors, prev.get(k)))
        prev[k] = o
    return torch.tensor(out, dtype=torch.float32)


def fit(rows, seed=42, epochs=100):
    if not rows or len({o.hazard for o in rows}) != 2:
        raise ValueError("Both classes required")
    torch.manual_seed(seed)
    priors = ReferenceCounts.fit(rows)
    x = matrix(rows, priors)
    y = torch.tensor([float(o.hazard) for o in rows])
    models = []
    for _ in range(3):
        model = Fusion()
        opt = torch.optim.Adam(model.parameters(), lr=0.01)
        for _epoch in range(epochs):
            opt.zero_grad()
            loss = nn.functional.binary_cross_entropy_with_logits(model(x), y)
            loss.backward()
            opt.step()
        models.append(model.eval())
    return priors, models


@torch.no_grad()
def predict(rows, priors, models):
    if not rows:
        return []
    x = matrix(rows, priors)
    p = torch.stack([m(x).sigmoid() for m in models])
    mean = p.mean(0)
    spread = p.std(0, unbiased=False)
    result = []
    for i, o in enumerate(rows):
        score = float(mean[i])
        uncertainty = float(spread[i])
        unknown = o.category not in priors.categories or o.context not in priors.contexts
        result.append(
            dict(
                video_id=o.video_id,
                frame_id=o.frame_id,
                object_id=o.object_id,
                category=o.category,
                score=score,
                ensemble_disagreement=uncertainty,
                review=unknown or uncertainty > 0.15 or abs(score - 0.5) < 0.15,
                evidence=dict(
                    zip(
                        [
                            "relevance",
                            "group_log_lift",
                            "context_log_lift",
                            "approach_proxy",
                            "has_previous",
                            "image_distance",
                        ],
                        x[i].tolist(),
                    )
                ),
            )
        )
    return result


def evaluate(train, test):
    if (
        not train
        or not test
        or any(not o.video_id for o in train + test)
        or {o.video_id for o in train} & {o.video_id for o in test}
    ):
        raise ValueError("Nonempty disjoint video splits required")
    priors, models = fit(train)
    predictions = predict(test, priors, models)
    from sklearn.metrics import average_precision_score, precision_recall_fscore_support

    y = [o.hazard for o in test]
    scores = [p["score"] for p in predictions]
    p, r, f, _ = precision_recall_fscore_support(
        y, [s >= 0.5 for s in scores], average="binary", zero_division=0
    )
    return dict(
        precision=float(p),
        recall=float(r),
        f1=float(f),
        average_precision=float(average_precision_score(y, scores)) if any(y) else None,
        predictions=predictions,
    )
