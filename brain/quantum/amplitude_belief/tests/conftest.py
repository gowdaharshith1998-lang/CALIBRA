"""
Pytest wiring for amplitude_belief package tests.

This repository is not installed as a Python package via `pyproject.toml`,
so tests add the repo root to `sys.path` to allow importing `brain.*`.

Citations (plain text):
- Busemeyer & Bruza (2012), Quantum Models of Cognition and Decision.
- Pothos & Busemeyer (2022), Quantum cognition: a review and prospects.
- Aerts (quantum-like cognition / quantum-like Bayesian work on contextuality).
"""

from __future__ import annotations

import sys
from pathlib import Path


def _ensure_repo_root_on_syspath() -> None:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "brain").is_dir():
            sys.path.insert(0, str(parent))
            return
    raise RuntimeError("Could not locate repo root containing 'brain/'")


_ensure_repo_root_on_syspath()

