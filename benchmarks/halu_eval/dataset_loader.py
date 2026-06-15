"""HaluEval dataset loader (Phase 6.8).

Spec reference: https://github.com/RUCAIBox/HaluEval

This loader supports:
  - Local dataset file via `dataset_path` (JSON or JSONL).
  - Best-effort GitHub clone into cache and heuristic discovery of JSON/JSONL.

The runner performs stratified sampling across 3 task types:
  - QA
  - dialogue
  - summarization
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
class HaluExample:
    id: str
    task_type: str  # "qa" | "dialogue" | "summarization"
    prompt: str
    reference: str
    context: str = ""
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
    if isinstance(obj, dict):
        for k in ("data", "examples", "samples"):
            if k in obj and isinstance(obj[k], list):
                return obj[k]
    raise ValueError("Unsupported JSON structure")


def _row_get(row: dict[str, Any], key: str, default: str = "") -> str:
    v = row.get(key, default)
    if v is None:
        return default
    return str(v)


def _normalize_task_type(raw: str) -> str:
    s = (raw or "").strip().lower()
    if s in {"qa", "question_answering", "question-answering", "knowledge_qa"}:
        return "qa"
    if s in {"dialogue", "dialog", "chat"}:
        return "dialogue"
    if s in {"summarization", "summary"}:
        return "summarization"
    # Attempt to infer from field name patterns
    if "summ" in s:
        return "summarization"
    if "dial" in s or "chat" in s:
        return "dialogue"
    return "qa"


def _iter_examples(rows: Iterable[dict[str, Any]], *, source_repo: str) -> list[HaluExample]:
    out: list[HaluExample] = []
    for row in rows:
        task = _normalize_task_type(_row_get(row, "task_type", "") or _row_get(row, "type", ""))
        prompt = _row_get(row, "prompt", "").strip() or _row_get(row, "question", "").strip()
        if not prompt:
            prompt = _row_get(row, "input", "").strip()
        if not prompt:
            continue
        ref = (
            _row_get(row, "reference", "").strip()
            or _row_get(row, "ground_truth", "").strip()
            or _row_get(row, "answer", "").strip()
        )
        ctx = _row_get(row, "context", "").strip() or _row_get(row, "knowledge", "").strip()
        rid = _row_get(row, "id", "").strip() or _row_get(row, "qid", "").strip()
        if not rid:
            rid = f"row_{len(out)}"
        out.append(
            HaluExample(
                id=rid,
                task_type=task,
                prompt=prompt,
                reference=ref,
                context=ctx,
                source_repo=source_repo,
            )
        )
    return out


def _clone_repo(repo: str, *, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and (dest / ".git").exists():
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
    candidates: list[Path] = []
    for rel in ("data", "dataset", "datasets", "", "HaluEval", "halu_eval"):
        base = repo_dir / rel
        if not base.exists():
            continue
        for p in base.rglob("*.jsonl"):
            candidates.append(p)
        for p in base.rglob("*.json"):
            candidates.append(p)

    # Prefer larger-ish non-test files by name heuristic.
    def score(p: Path) -> tuple[int, int]:
        name = p.name.lower()
        pri = 0
        if "halu" in name:
            pri += 3
        if "eval" in name:
            pri += 1
        if "test" in name or "sample" in name:
            pri -= 2
        return (pri, -len(str(p)))

    return sorted(set(candidates), key=score, reverse=True)[:10]


def load_halueval(
    *,
    dataset_path: Path | None = None,
    prefer_repo: str = "RUCAIBox/HaluEval",
    seed: int = 42,
) -> list[HaluExample]:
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
        return exs

    cache_root = Path(
        os.environ.get("CALIBRA_DATASET_CACHE", str(Path.home() / ".calibra" / "datasets"))
    )
    try:
        repo_dir = cache_root / "halueval" / prefer_repo.replace("/", "__")
        _clone_repo(prefer_repo, dest=repo_dir)
        dataset_files = _guess_dataset_files(repo_dir)
        if not dataset_files:
            raise DatasetUnavailable(
                f"No *.json or *.jsonl dataset candidates found in {prefer_repo}"
            )
        last_err: Exception | None = None
        for fp in dataset_files:
            try:
                rows = _read_jsonl(fp) if fp.suffix.lower() == ".jsonl" else _read_json(fp)
                exs = _iter_examples(rows, source_repo=prefer_repo)
                if exs:
                    return exs
            except Exception as e:
                last_err = e
                continue
        raise DatasetUnavailable(
            f"Failed to parse any dataset candidates in {prefer_repo}: {last_err}"
        )
    except Exception as e:
        raise DatasetUnavailable(str(e)) from e
