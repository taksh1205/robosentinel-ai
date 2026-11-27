"""Inspectable attention baselines for autonomous-robot scene triage.

Pure Python, source-only demonstration. No language-model or Gazebo inference is claimed.
"""

from .core import Observation, ReferenceCounts, score_observation, select_objects
from .yolo_bridge import observations_from_yolo

__all__ = [
    "Observation",
    "ReferenceCounts",
    "score_observation",
    "select_objects",
    "observations_from_yolo",
]
