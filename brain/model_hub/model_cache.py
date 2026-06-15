"""Persistent manifest store for local model hub state."""

from __future__ import annotations

import threading
from collections.abc import Iterable
from pathlib import Path

from .model_manifest import LocalModelManifest, deserialize_many, serialize_many


class ModelManifestStore:
    def __init__(self, root: str | Path | None = None) -> None:
        root_path = Path(root or Path.home() / ".calibra" / "model_hub").expanduser()
        self.root = root_path
        self.path = root_path / "manifests.json"
        self._lock = threading.Lock()

    @property
    def cache_dir(self) -> Path:
        self.root.mkdir(parents=True, exist_ok=True)
        return self.root

    def list_all(self) -> tuple[LocalModelManifest, ...]:
        if not self.path.exists():
            return ()
        raw = self.path.read_text(encoding="utf-8")
        return deserialize_many(raw)

    def save_all(self, manifests: Iterable[LocalModelManifest]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        payload = serialize_many(tuple(manifests))
        self.path.write_text(payload, encoding="utf-8")

    def upsert(self, manifest: LocalModelManifest) -> None:
        with self._lock:
            all_items = list(self.list_all())
            updated: list[LocalModelManifest] = []
            replaced = False
            for item in all_items:
                if item.id == manifest.id:
                    updated.append(manifest)
                    replaced = True
                else:
                    updated.append(item)
            if not replaced:
                updated.append(manifest)
            self.save_all(tuple(updated))

    def get(self, model_id: str) -> LocalModelManifest | None:
        for manifest in self.list_all():
            if manifest.id == model_id:
                return manifest
            if manifest.model_id == model_id:
                return manifest
        return None

    def replace_all(self, manifests: Iterable[LocalModelManifest]) -> None:
        self.save_all(tuple(manifests))
