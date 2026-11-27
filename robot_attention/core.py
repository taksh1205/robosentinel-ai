"""Theory-inspired object attention built from externally supplied detection boxes.

Reference: Dr. Victor Benjamin, *LLM-Enhanced Dynamic Attention Mechanism for
Robot Video Anomaly Detection*, pp. 8–9. The paper specifies distance, category
frequency and context frequency signals. This demonstrator uses normalized,
smoothed prevalence ratios for category and context instead of copying the
paper's unnormalized count formulas; it is NOT a reproduction of its results.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass


@dataclass(frozen=True)
class Observation:
    frame_id: str
    object_id: str
    category: str
    context: str
    x: float  # normalized detector bbox center; NOT a ground-plane coordinate
    y: float
    robot_x: float
    robot_y: float
    hazard: bool = False  # research label; excluded from prediction
    video_id: str = ""

    def __post_init__(self):
        if not self.frame_id or not self.object_id or not self.category or not self.context:
            raise ValueError("IDs, category and context must be nonempty")
        for val in (self.x, self.y, self.robot_x, self.robot_y):
            if not math.isfinite(val) or not 0 <= val <= 1:
                raise ValueError("normalized image centers must be finite within [0,1]")


@dataclass(frozen=True)
class ReferenceCounts:
    """Learn from TRAINING observations only; no test labels in the priors."""

    total: int
    anomaly_total: int
    categories: dict[str, int]
    anomaly_categories: dict[str, int]
    contexts: dict[str, int]
    category_contexts: dict[tuple[str, str], int]

    @classmethod
    def fit(cls, training: list[Observation]) -> ReferenceCounts:
        if not training:
            raise ValueError("training observations required")
        return cls(
            total=len(training),
            anomaly_total=sum(o.hazard for o in training),
            categories=dict(Counter(o.category for o in training)),
            anomaly_categories=dict(Counter(o.category for o in training if o.hazard)),
            contexts=dict(Counter(o.context for o in training)),
            category_contexts=dict(Counter((o.category, o.context) for o in training)),
        )


def score_observation(
    obs: Observation,
    priors: ReferenceCounts,
    *,
    relevance: bool = True,
    group: bool = True,
    context: bool = True,
    alpha: float = 1.0,
) -> dict[str, float]:
    """Return interpretable attention signals with optional ablations.

    Relevance uses normalized IMAGE center distance, **not** metric distance,
    true collision probability or depth. Category and context ratios are
    smoothed prevalence-lift proxies, not calibrated risks. These quantities
    are research features and must not be interpreted as robot safety decisions.
    """
    if alpha <= 0 or not math.isfinite(alpha):
        raise ValueError("alpha must be positive and finite")
    if priors.total <= 0:
        raise ValueError("empty reference counts")
    distance = math.hypot(obs.x - obs.robot_x, obs.y - obs.robot_y)
    rel = 1.0 / (1.0 + distance)
    vocab = max(1, len(priors.categories) + 1)
    cat = priors.categories.get(obs.category, 0)
    hazardous = priors.anomaly_categories.get(obs.category, 0)
    p_cat_anom = (hazardous + alpha) / (priors.anomaly_total + alpha * vocab)
    p_cat_global = (cat + alpha) / (priors.total + alpha * vocab)
    group_lift = p_cat_anom / p_cat_global
    ctx_count = priors.contexts.get(obs.context, 0)
    joint = priors.category_contexts.get((obs.category, obs.context), 0)
    # P(context | category) / P(context) using explicit smoothing.
    ctx_vocab = max(1, len(priors.contexts) + 1)
    p_ctx_given_cat = (joint + alpha) / (cat + alpha * ctx_vocab)
    p_ctx_global = (ctx_count + alpha) / (priors.total + alpha * ctx_vocab)
    ctx_lift = p_ctx_given_cat / p_ctx_global
    result = (
        (rel if relevance else 1.0)
        * (group_lift if group else 1.0)
        * (ctx_lift if context else 1.0)
    )
    return {
        "image_center_distance": distance,
        "relevance": rel,
        "group_lift": group_lift,
        "context_lift": ctx_lift,
        "attention_score": result,
    }


def select_objects(
    observations: list[Observation], priors: ReferenceCounts, *, top_k: int = 2, **flags
) -> list[tuple[Observation, dict]]:
    if top_k < 1:
        raise ValueError("top_k must be >= 1")
    ranked = [(o, score_observation(o, priors, **flags)) for o in observations]
    return sorted(ranked, key=lambda z: (-z[1]["attention_score"], z[0].object_id))[:top_k]
