"""Where experiment reports are written, and what environment produced them.

Reruns go to ``build/results`` (git-ignored) by default, so running the demo never rewrites
the published evidence in ``results/``. Set ``ROBOSENTINEL_RESULTS=results`` (or run
``scripts/run_demo.py --publish``) to refresh the published copy deliberately.

These small synthetic experiments are sensitive to the CPU numeric library: the same code and
seeds can give different metrics on different hardware or PyTorch builds, while each machine
is self-consistent. Every published run therefore records its environment.
"""

from __future__ import annotations

import json
import os
import platform
import sys
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PUBLISHED = ROOT / "results"
DEFAULT = ROOT / "build" / "results"


def results_dir() -> Path:
    """Directory for this run's reports (absolute; relative values resolve from the repo root)."""
    configured = os.environ.get("ROBOSENTINEL_RESULTS")
    path = Path(configured) if configured else DEFAULT
    path = path if path.is_absolute() else ROOT / path
    path.mkdir(parents=True, exist_ok=True)  # scripts create their own subfolders under it
    return path


def environment() -> dict:
    """Versions and platform details that can change numeric results."""
    packages = {}
    for name in ("torch", "numpy", "scikit-learn", "opencv-python-headless", "opencv-python"):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or None,
        "packages": packages,
    }
    try:
        import torch

        info["torch_threads"] = torch.get_num_threads()
        # The SIMD kernel family (e.g. AVX2 vs AVX512) is the usual cause of cross-machine drift.
        info["torch_cpu_capability"] = torch.backends.cpu.get_cpu_capability()
    except Exception:  # torch is optional for the source-only checks
        pass
    return info


def write_environment(directory: Path | None = None) -> Path:
    target = (directory or results_dir()) / "ENVIRONMENT.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(environment(), indent=2) + "\n")
    return target
