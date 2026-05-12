"""Ollama provider adapter."""

from __future__ import annotations

from pathlib import Path

from .model_manifest import LocalModelManifest


class OllamaProvider:
    name = "ollama"

    def pull(
        self,
        model_id: str,
        *,
        manifest: LocalModelManifest,
        cache_root: Path,
        dry_run: bool = False,
        **_: object,
    ) -> LocalModelManifest:
        local_path = cache_root / "ollama" / model_id.replace("/", "__")
        if not dry_run:
            local_path.mkdir(parents=True, exist_ok=True)
            marker = local_path / ".calibra-model"
            marker.write_text(
                f"ollama cache marker for {model_id}\n",
                encoding="utf-8",
            )
        return manifest.set_downloaded(str(local_path))

