"""SeekBench dataset loader (Phase 6.7).

Spec reference originally cited `https://github.com/SeekBench/SeekBench`, but
that org/repo returned 404 (May 2026). We attempt a best-effort fallback to the
public repo found via web search:

  - `SHAO-Jiaqi757/SeekBench`

This loader is network-optional:
  - If a local `--dataset` JSON/JSONL path is provided, we use it.
  - Otherwise, we attempt to clone a repo into a cache dir and locate a
    JSON/JSONL dataset within it.

Unit tests avoid network access by using local temp files.
"""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SeekExample:
    id: str
    question: str
    answer: str
    evidence: list[str]
    domain: str = "unknown"
    source_repo: str = ""


class DatasetUnavailable(RuntimeError):
    pass


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text().splitlines():
        s = line.strip()
        if not s:
            continue
        rows.append(json.loads(s))
    return rows


def _read_json(path: Path) -> list[dict[str, Any]]:
    obj = json.loads(path.read_text())
    if isinstance(obj, list):
        return obj
    if isinstance(obj, dict) and "data" in obj and isinstance(obj["data"], list):
        return obj["data"]
    raise ValueError("Unsupported JSON structure: expected list or {data: [...]} payload")


def _row_get(row: dict[str, Any], key: str, default: str = "") -> str:
    v = row.get(key, default)
    if v is None:
        return default
    return str(v)


def _to_list(v: Any) -> list[str]:
    if v is None:
        return []
    if isinstance(v, list):
        return [str(x) for x in v if str(x).strip()]
    if isinstance(v, str):
        s = v.strip()
        if not s:
            return []
        # some datasets store evidence as a single blob
        return [s]
    return [str(v)]


def _iter_examples(rows: Iterable[dict[str, Any]], *, source_repo: str) -> list[SeekExample]:
    out: list[SeekExample] = []
    for row in rows:
        q = _row_get(row, "question", "").strip() or _row_get(row, "query", "").strip()
        if not q:
            continue
        a = _row_get(row, "answer", "").strip() or _row_get(row, "ground_truth", "").strip()
        evid = (
            _to_list(row.get("evidence"))
            or _to_list(row.get("gold_evidence"))
            or _to_list(row.get("references"))
        )
        dom = (
            _row_get(row, "domain", "").strip()
            or _row_get(row, "category", "").strip()
            or "unknown"
        )
        rid = _row_get(row, "id", "").strip() or _row_get(row, "qid", "").strip()
        if not rid:
            rid = f"row_{len(out)}"
        out.append(
            SeekExample(
                id=rid,
                question=q,
                answer=a,
                evidence=evid,
                domain=dom,
                source_repo=source_repo,
            )
        )
    return out


def _clone_repo(repo: str, *, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and (dest / ".git").exists():
        # best-effort update, but don't fail if offline
        try:
            subprocess.run(["git", "-C", str(dest), "fetch", "--depth", "1"], check=False)
        except Exception:
            return
        return
    subprocess.run(
        ["git", "clone", "--depth", "1", f"https://github.com/{repo}.git", str(dest)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def _guess_dataset_files(repo_dir: Path) -> list[Path]:
    # Heuristic search without `find/grep` in shell. Keep it tiny + deterministic.
    candidates: list[Path] = []
    for rel in (
        "data",
        "dataset",
        "datasets",
        "benchmark",
        "",
    ):
        base = repo_dir / rel
        if not base.exists():
            continue
        for p in base.rglob("*.jsonl"):
            candidates.append(p)
        for p in base.rglob("*.json"):
            candidates.append(p)

    # Prefer files that look like the core dataset.
    def score(p: Path) -> tuple[int, int]:
        name = p.name.lower()
        pri = 0
        if "seek" in name:
            pri += 3
        if "bench" in name:
            pri += 2
        if "test" in name or "sample" in name:
            pri -= 2
        return (pri, -len(str(p)))

    candidates = sorted(set(candidates), key=score, reverse=True)
    return candidates[:10]


def load_seekbench(
    *,
    dataset_path: Path | None = None,
    limit: int | None = 500,
    seed: int = 42,
    prefer_repo: str = "SeekBench/SeekBench",
    fallback_repo: str = "SHAO-Jiaqi757/SeekBench",
) -> list[SeekExample]:
    """Load SeekBench examples.

    Args:
        dataset_path: optional local dataset path (json/jsonl). If provided, no network.
        limit: max examples to return after deterministic shuffle; None = all.
        seed: shuffle seed.
        prefer_repo: primary repo from spec (may be moved / 404).
        fallback_repo: discovered public repo (May 2026).
    """
    import random

    if dataset_path is not None:
        if not dataset_path.exists():
            raise DatasetUnavailable(f"Dataset path not found: {dataset_path}")
        rows = (
            _read_jsonl(dataset_path)
            if dataset_path.suffix.lower() == ".jsonl"
            else _read_json(dataset_path)
        )
        exs = _iter_examples(rows, source_repo=str(dataset_path))
        rng = random.Random(seed)
        rng.shuffle(exs)
        return exs if limit is None else exs[:limit]

    cache_root = Path(
        os.environ.get("CALIBRA_DATASET_CACHE", str(Path.home() / ".calibra" / "datasets"))
    )
    last_err: Exception | None = None
    for repo in (prefer_repo, fallback_repo):
        try:
            repo_dir = cache_root / "seekbench" / repo.replace("/", "__")
            _clone_repo(repo, dest=repo_dir)
            dataset_files = _guess_dataset_files(repo_dir)
            if not dataset_files:
                raise DatasetUnavailable(f"No *.json or *.jsonl dataset candidates found in {repo}")
            # Try candidates until one parses into examples.
            for fp in dataset_files:
                try:
                    rows = _read_jsonl(fp) if fp.suffix.lower() == ".jsonl" else _read_json(fp)
                    exs = _iter_examples(rows, source_repo=repo)
                    if exs:
                        rng = random.Random(seed)
                        rng.shuffle(exs)
                        return exs if limit is None else exs[:limit]
                except Exception as e:
                    last_err = e
                    continue
            raise DatasetUnavailable(
                f"Failed to parse any dataset candidates in {repo}: {dataset_files}"
            )
        except Exception as e:
            last_err = e
            continue

    raise DatasetUnavailable(
        f"Failed to load SeekBench from {prefer_repo!r} or {fallback_repo!r}: {last_err}"
    )
