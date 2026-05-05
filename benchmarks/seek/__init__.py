"""SeekBench evaluation (Phase 6.7).

This package is intentionally self-contained and mirrors the structure of
`benchmarks/kalshi/`:
  - dataset_loader: acquisition + parsing
  - runner: baseline vs calibra arms with strict concurrency=5 rule
  - scorer: three sub-scores + combined score
"""

from __future__ import annotations

