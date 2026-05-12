"""Hugging Face provider adapter for model downloads."""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

from .model_manifest import LocalModelManifest


class HuggingFaceProvider:
    name = "hf"

    @staticmethod
    def _safe_name(model_id: str) -> str:
        return model_id.replace("/", "__").replace(":", "__").replace(" ", "_")

    @staticmethod
    def _downloaded_model_path(cache_root: Path, model_id: str) -> Path:
        return cache_root / "hf" / HuggingFaceProvider._safe_name(model_id)

    @staticmethod
    def _marker_path(local_path: Path) -> Path:
        return local_path / ".calibra-model"

    @staticmethod
    def _split_repo_revision(model_id: str) -> tuple[str, str | None]:
        repo_id, separator, revision = model_id.partition("@")
        repo_id = repo_id.strip()
        revision = revision.strip() if separator else None
        if revision:
            return repo_id, revision
        return repo_id, None

    @staticmethod
    def _auth_token() -> str | None:
        return os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")

    def pull(
        self,
        model_id: str,
        *,
        manifest: LocalModelManifest,
        cache_root: Path,
        dry_run: bool = False,
        **_: object,
    ) -> LocalModelManifest:
        repo_id, revision = self._split_repo_revision(model_id)
        if not repo_id:
            raise ValueError(f"invalid model id: {model_id!r}")
        local_path = self._downloaded_model_path(cache_root, model_id)
        metadata = dict(manifest.metadata or {})
        metadata.setdefault("repo_id", repo_id)
        if revision:
            metadata["revision"] = revision

        if dry_run:
            return manifest.set_downloaded(str(local_path))

        local_path.mkdir(parents=True, exist_ok=True)
        marker = self._marker_path(local_path)
        marker.write_text(
            f"calibra model cache marker for {model_id}\n",
            encoding="utf-8",
        )

        try:
            from huggingface_hub import snapshot_download
        except Exception as exc:
            metadata["hf_download_mode"] = "marker-only"
            metadata["hf_download_error"] = f"{exc.__class__.__name__}: {exc}"
            marker.write_text(
                marker.read_text(encoding="utf-8")
                + f"mode: {metadata['hf_download_mode']}\n"
                + f"status: missing or unavailable hf client\n",
                encoding="utf-8",
            )
            downloaded = manifest.set_downloaded(str(local_path))
            return replace(downloaded, status="error", metadata=metadata)
        else:
            token = self._auth_token()
            metadata["hf_download_mode"] = "snapshot-download"
            try:
                snapshot_download(
                    repo_id=repo_id,
                    revision=revision,
                    local_dir=str(local_path),
                    local_dir_use_symlinks=False,
                    token=token,
                )
            except Exception as exc:
                metadata["hf_download_error"] = f"{exc.__class__.__name__}: {exc}"
                metadata["hf_download_mode"] = "snapshot-failed"
                downloaded = manifest.set_downloaded(str(local_path))
                return replace(downloaded, status="error", metadata=metadata)

        result = manifest.set_downloaded(str(local_path))
        return replace(result, metadata=metadata)
