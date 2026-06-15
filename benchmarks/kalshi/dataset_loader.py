"""KalshiBench dataset loader.

Phase 6.6 spec reference URL: `https://huggingface.co/datasets/kalshi/KalshiBench`.
During implementation (May 2026), that URL returned 401 in this environment.
We implement a fallback to the public `2084Collective/kalshibench-v2` dataset.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class KalshiExample:
    """One yes/no prediction market question with ground truth."""

    id: str
    question: str
    description: str
    outcome: int  # 1 for YES, 0 for NO
    category: str = "unknown"
    source_repo: str = ""


class DatasetUnavailable(RuntimeError):
    pass


def _to_outcome(v: Any) -> int:
    if isinstance(v, bool):
        return 1 if v else 0
    s = str(v).strip().lower()
    if s in {"yes", "y", "true", "1"}:
        return 1
    if s in {"no", "n", "false", "0"}:
        return 0
    raise ValueError(f"Unrecognized ground_truth value: {v!r}")


def _row_get(row: Any, key: str, default: str = "") -> str:
    try:
        v = row.get(key)  # datasets row-like
    except AttributeError:
        v = row[key] if key in row else None  # dict-like
    if v is None:
        return default
    return str(v)


def _iter_examples(ds: Iterable[dict[str, Any]], *, source_repo: str) -> list[KalshiExample]:
    out: list[KalshiExample] = []
    for row in ds:
        q = _row_get(row, "question", default="").strip()
        if not q:
            continue
        desc = _row_get(row, "description", default="").strip()
        cat = _row_get(row, "category", default="unknown").strip() or "unknown"
        rid = (
            _row_get(row, "id", default="").strip()
            or _row_get(row, "series_ticker", default="").strip()
        )
        if not rid:
            rid = f"row_{len(out)}"
        gt = row.get("ground_truth", None) if hasattr(row, "get") else row.get("ground_truth")
        outcome = _to_outcome(gt)
        out.append(
            KalshiExample(
                id=rid,
                question=q,
                description=desc,
                category=cat,
                outcome=outcome,
                source_repo=source_repo,
            )
        )
    return out


def load_kalshibench(
    *,
    split: str = "train",
    limit: int | None = 300,
    seed: int = 42,
    prefer_repo: str = "kalshi/KalshiBench",
    fallback_repo: str = "2084Collective/kalshibench-v2",
) -> list[KalshiExample]:
    """Load KalshiBench examples from HuggingFace.

    If the preferred repo is gated/unavailable, falls back to a public mirror.

    Args:
        split: HF split name (default "train").
        limit: max number of examples to return; None = all.
        seed: shuffle seed before limiting.
        prefer_repo: primary HF dataset repo.
        fallback_repo: fallback HF dataset repo.
    """
    try:
        from datasets import load_dataset  # type: ignore
    except Exception as e:  # pragma: no cover
        raise DatasetUnavailable(
            "HuggingFace `datasets` is not installed; cannot load KalshiBench."
        ) from e

    last_err: Exception | None = None
    for repo in (prefer_repo, fallback_repo):
        try:
            ds = load_dataset(repo, split=split)  # type: ignore[misc]
            rows = list(ds)  # materialize for deterministic shuffle
            # Deterministic shuffle
            import random

            rng = random.Random(seed)
            rng.shuffle(rows)
            exs = _iter_examples(rows, source_repo=repo)
            if limit is not None:
                exs = exs[:limit]
            return exs
        except Exception as e:  # pragma: no cover
            last_err = e
            continue

    raise DatasetUnavailable(
        f"Failed to load KalshiBench from {prefer_repo!r} or {fallback_repo!r}: {last_err}"
    )
