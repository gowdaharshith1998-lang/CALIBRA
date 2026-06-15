"""Core orchestration for model catalog, pulls, and activation."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlparse

from .hf_provider import HuggingFaceProvider
from .llama_cpp_provider import LlamaCppProvider
from .model_cache import ModelManifestStore
from .model_catalog import catalog_by_id, default_catalog
from .model_manifest import LocalModelManifest
from .provider_registry import available_providers, get_provider


def _safe_id(value: str) -> str:
    lowered = value.strip().lower().replace(" ", "-")
    return "".join(ch for ch in lowered if ch.isalnum() or ch in "-_./:")


def _coerce_model_id(raw: str) -> str:
    raw = raw.strip()
    if not raw:
        raise ValueError("model identifier cannot be empty")
    return raw


def _normalize_url_model_id(raw_model: str) -> str | None:
    if "://" not in raw_model:
        return None

    parsed = urlparse(raw_model)
    if not parsed.netloc:
        return None

    host = parsed.hostname or ""
    if not (host.endswith("huggingface.co") or host == "hf.co"):
        return None

    parts = [part for part in parsed.path.split("/") if part]
    if not parts:
        return None

    # Accept both https://huggingface.co/{org}/{repo} and
    # https://huggingface.co/models/{org}/{repo}.
    if parts[0] in {"models", "datasets"}:
        parts = parts[1:]
    if len(parts) == 1:
        return parts[0]
    if len(parts) < 2:
        return None

    return f"{parts[0]}/{parts[1]}"


def _parse_ref(raw_model: str) -> tuple[str, str]:
    normalized = _coerce_model_id(raw_model)
    normalized_url_model = _normalize_url_model_id(normalized)
    if normalized_url_model:
        return "hf", normalized_url_model

    if ":" in normalized:
        provider, model_id = normalized.split(":", 1)
        return provider.strip().lower(), model_id.strip()
    if (
        normalized.lower().endswith(".gguf")
        and "/" in normalized
        and not normalized.startswith(("http:", "https:"))
    ):
        return "gguf", normalized
    if normalized.lower().endswith(".gguf"):
        return "gguf", normalized
    return "hf", normalized


def _model_to_manifest(raw_model: str) -> LocalModelManifest:
    catalog = catalog_by_id()
    model = catalog.get(raw_model)
    if model:
        return model

    provider, model_id = _parse_ref(raw_model)
    return LocalModelManifest(
        id=_safe_id(model_id).replace("/", "-") or "gguf-local-file",
        name=f"{provider}:{model_id}",
        provider=provider,
        source=model_id if provider != "gguf" else model_id,
        model_id=model_id,
        local_path=None,
        quantization=None,
        size_label="unknown",
        capabilities=("chat", "generate"),
        status="not_downloaded",
        downloaded_at=None,
        active=False,
        metadata={"source_type": "dynamic"},
    )


@dataclass(frozen=True)
class ModelHubSettings:
    cache_root: Path


class ModelHub:
    def __init__(self, *, cache_root: Path | str | None = None) -> None:
        self._settings = ModelHubSettings(
            cache_root=Path(cache_root or Path.home() / ".calibra" / "model_hub")
        )
        self._cache = ModelManifestStore(root=self._settings.cache_root)
        self._catalog = tuple(default_catalog())

    @property
    def settings(self) -> ModelHubSettings:
        return self._settings

    def _merge_catalog_with_cache(
        self, manifests: tuple[LocalModelManifest, ...]
    ) -> tuple[LocalModelManifest, ...]:
        cached = {item.id: item for item in self._cache.list_all()}
        merged = []
        for item in self._catalog:
            merged.append(cached.get(item.id, item))
        for item in cached.values():
            if item.id not in {entry.id for entry in self._catalog}:
                merged.append(item)
        return tuple(merged)

    def catalog(self) -> tuple[LocalModelManifest, ...]:
        return self._merge_catalog_with_cache(self._catalog)

    def installed(self) -> tuple[LocalModelManifest, ...]:
        return tuple(
            item
            for item in self.catalog()
            if item.local_path and item.status in {"downloaded", "active"}
        )

    def unavailable(self) -> tuple[LocalModelManifest, ...]:
        return tuple(
            item
            for item in self.catalog()
            if item.status in {"unavailable", "error", "not_downloaded"}
        )

    def get(self, model_id: str) -> LocalModelManifest | None:
        normalized = model_id.strip()
        for item in self.catalog():
            if item.id == normalized or item.model_id == normalized:
                return item
        return None

    def has_active_model(self) -> bool:
        return any(item.active for item in self.catalog())

    def add_or_update(self, manifest: LocalModelManifest) -> LocalModelManifest:
        self._cache.upsert(manifest)
        return manifest

    def pull(
        self, raw_model: str, *, dry_run: bool = True, provider_hint: str | None = None
    ) -> LocalModelManifest:
        manifest = self.get(raw_model) or _model_to_manifest(raw_model)
        provider_name = provider_hint or manifest.provider
        provider_name = provider_name.strip().lower() or manifest.provider
        provider = get_provider(provider_name)
        try:
            if isinstance(provider, HuggingFaceProvider):
                manifest = provider.pull(
                    manifest.model_id,
                    manifest=manifest,
                    cache_root=self._settings.cache_root,
                    dry_run=dry_run,
                )
            elif isinstance(provider, LlamaCppProvider):
                manifest = provider.pull(
                    manifest.model_id,
                    manifest=manifest,
                    cache_root=self._settings.cache_root,
                    dry_run=dry_run,
                    local_file=manifest.source if manifest.source.endswith(".gguf") else None,
                )
            else:
                manifest = provider.pull(
                    manifest.model_id,
                    manifest=manifest,
                    cache_root=self._settings.cache_root,
                    dry_run=dry_run,
                )
        except Exception as exc:
            manifest = manifest.set_error(str(exc))
        self._cache.upsert(manifest)
        return manifest

    def add_gguf(self, path: str | Path, *, dry_run: bool = True) -> LocalModelManifest:
        path = Path(path).expanduser()
        manifest = LocalModelManifest(
            id=_safe_id(path.stem).replace(".", "-"),
            name=f"gguf:{path.stem}",
            provider="gguf",
            source=str(path),
            model_id=path.stem,
            local_path=None,
            quantization=None,
            size_label="local",
            capabilities=("chat", "generate", "synthesise"),
            status="not_downloaded",
            downloaded_at=None,
            active=False,
        )
        provider = get_provider("gguf")
        manifest = provider.pull(
            manifest.model_id,
            manifest=manifest,
            cache_root=self._settings.cache_root,
            dry_run=dry_run,
            local_file=str(path),
        )
        self._cache.upsert(manifest)
        return manifest

    def activate(self, model_id: str) -> LocalModelManifest:
        model_id = _coerce_model_id(model_id)
        all_models = list(self.catalog())
        selected: LocalModelManifest | None = None
        normalized = []
        for item in all_models:
            if item.id == model_id:
                if not item.local_path:
                    raise FileNotFoundError(f"model not downloaded: {item.id}")
                selected = item.activate()
                normalized.append(selected)
            else:
                normalized.append(item.deactivate() if item.active else item)

        if selected is None:
            # Do not crash if unknown model requested; return a synthetic unavailable state.
            now = datetime.now(UTC)
            selected = LocalModelManifest(
                id=model_id,
                name=f"unavailable:{model_id}",
                provider="unknown",
                source=model_id,
                model_id=model_id,
                local_path=None,
                quantization=None,
                size_label="unknown",
                capabilities=("chat",),
                status="unavailable",
                downloaded_at=now,
                active=False,
                metadata={"requested": True},
            )
            normalized.append(selected)
        self._cache.replace_all(tuple(normalized))
        return selected

    def deactivate(self) -> None:
        updated = []
        for item in self.catalog():
            if item.active:
                updated.append(item.deactivate())
            else:
                updated.append(item)
        self._cache.replace_all(tuple(updated))

    def health(self) -> dict:
        installed = self.installed()
        return {
            "total_models": len(self.catalog()),
            "installed_models": len(installed),
            "has_active_model": self.has_active_model(),
            "providers": available_providers(),
            "status": "ok" if installed else "degraded",
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "models": [m.to_dict() for m in installed],
        }
