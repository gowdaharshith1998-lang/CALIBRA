"""llama.cpp / GGUF adapter for local file registration."""

from __future__ import annotations

from pathlib import Path

from .model_manifest import LocalModelManifest


class LlamaCppProvider:
    name = "gguf"

    def pull(
        self,
        model_id: str,
        *,
        manifest: LocalModelManifest,
        cache_root: Path,
        dry_run: bool = False,
        local_file: str | Path | None = None,
        **_: object,
    ) -> LocalModelManifest:
        source_path = Path(local_file or model_id).expanduser()
        local_path = str(source_path.resolve())
        if not dry_run:
            if not source_path.exists():
                raise FileNotFoundError(f"gguf file not found: {source_path}")
            if source_path.suffix.lower() != ".gguf":
                raise ValueError(f"not a GGUF file: {source_path}")
        return manifest.set_downloaded(local_path)

