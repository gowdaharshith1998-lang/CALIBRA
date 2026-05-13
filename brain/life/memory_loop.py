"""Life memory loop primitives."""

from __future__ import annotations

from .runtime import IngestResult, IngestResult as MemoryIngestResult, LifeRuntime, MemoryWriteResult


def run_memory_ingest(runtime: LifeRuntime, text: str) -> MemoryWriteResult:
    return runtime.remember(text)


def run_text_ingest(runtime: LifeRuntime, title: str, text: str) -> IngestResult:
    return runtime.ingest_text(title=title, text=text)


def run_file_ingest(runtime: LifeRuntime, path: str) -> IngestResult:
    return runtime.ingest_file(path)


def run_url_ingest(runtime: LifeRuntime, url: str) -> IngestResult:
    return runtime.ingest_url(url)

