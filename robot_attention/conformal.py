"""Finite-sample normal-reference novelty calibration, not hazard probability."""

import numpy as np


class NormalCalibrator:
    def __init__(self, scores):
        self.scores = np.sort(np.asarray(scores, dtype=float))
        if self.scores.ndim != 1 or not len(self.scores) or not np.isfinite(self.scores).all():
            raise ValueError("Expected finite nonempty calibration scores")

    def pvalue(self, score):
        if not np.isfinite(score):
            raise ValueError("Nonfinite score")
        return float(
            (1 + len(self.scores) - np.searchsorted(self.scores, score, side="left"))
            / (len(self.scores) + 1)
        )

    def review(self, score, alpha=0.05):
        if not 0 < alpha < 1:
            raise ValueError("Invalid alpha")
        return self.pvalue(score) <= alpha
