"""
Pytest wiring for tensor package tests.

This repository is not installed as a Python package in `pyproject.toml`,
so tests need a small, local sys.path adjustment to import `brain.*`.

Citations (plain text):
- Orús (2014), A practical introduction to tensor networks: Matrix product states and projected entangled pair states.
- Schollwöck (2011), The density-matrix renormalization group in the age of matrix product states.
- Stoudenmire & Schwab (2016), Supervised learning with tensor networks.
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

