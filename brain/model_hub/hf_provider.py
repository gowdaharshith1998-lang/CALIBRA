"""Hugging Face provider adapter for model downloads."""

from __future__ import annotations

from pathlib import Path

from .model_manifest import LocalModelManifest


class HuggingFaceProvider:
    name = "hf"

    def pull(
        self,
        model_id: str,
        *,
        manifest: LocalModelManifest,
        cache_root: Path,
        dry_run: bool = False,
        **_: object,
    ) -> LocalModelManifest:
        safe_name = model_id.replace("/", "__").replace(":", "__")
        local_path = cache_root / "hf" / safe_name
        if not dry_run:
            local_path.mkdir(parents=True, exist_ok=True)
            marker = local_path / ".calibra-model"
            marker.write_text(
                f"calibra model cache marker for {model_id}\n",
                encoding="utf-8",
            )
        return manifest.set_downloaded(str(local_path))

