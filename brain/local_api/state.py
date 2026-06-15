"""Shared mutable state used by local API routes."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import Any
from urllib.error import URLError
from urllib.request import Request, urlopen
from uuid import uuid4

from brain.life import LifeRuntime
from brain.model_hub import ModelHub
from brain.model_hub.model_manifest import LocalModelManifest
from brain.models import ModelProfile
from brain.skill_runtime import SkillLoader
from brain.skill_runtime.invocations import SkillInvocationRecorder, default_db_path, fetch_metrics
from brain.skill_runtime.skill_loader import _SkillLike


def _default_skillset() -> tuple[_SkillLike, ...]:
    return (
        _SkillLike(
            id="policy-safe-automation",
            name="Policy-safe automation",
            description="Apply safety gates and approvals before actions.",
            markdown="# Policy-safe automation",
        ),
        _SkillLike(
            id="graph-evidence-synthesis",
            name="Graph evidence synthesis",
            description="Summarize only evidence-backed facts.",
            markdown="# Graph evidence synthesis",
        ),
        _SkillLike(
            id="memory-quality-check",
            name="Memory quality check",
            description="Surface weak facts and uncertainty before answer.",
            markdown="# Memory quality check",
        ),
    )


def _to_runtime_model_profile(manifest: LocalModelManifest) -> ModelProfile:
    has_local_path = bool(manifest.local_path and Path(manifest.local_path).exists())
    if manifest.active:
        status = "active"
    elif manifest.status == "error":
        status = "error"
    elif has_local_path:
        status = "available"
    elif manifest.status == "downloaded":
        status = "available"
    else:
        status = "unavailable"

    return ModelProfile(
        id=manifest.id,
        name=manifest.name,
        provider=manifest.provider,
        model_id=manifest.model_id,
        path=manifest.local_path or "",
        size_label=manifest.size_label,
        capabilities=manifest.capabilities,
        status=status,
    )


def _ollama_has_model(model_id: str) -> bool:
    request = Request("http://127.0.0.1:11434/api/tags", method="GET")
    try:
        with urlopen(request, timeout=1.0) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (URLError, TimeoutError, json.JSONDecodeError, OSError):
        return False

    for item in payload.get("models", ()):
        if item.get("name") == model_id or item.get("model") == model_id:
            return True
    return False


@dataclass
class RuntimeSettings:
    vault_path: str | None = None
    model_cache_path: str | None = None
    local_api_port: int = 0
    enable_ollama: bool = True
    enable_huggingface: bool = True
    enable_llama_cpp: bool = True
    safe_mode: bool = True
    training_enabled: bool = False
    raw_param_enabled: bool = False
    telemetry_enabled: bool = False

    @classmethod
    def defaults(cls) -> RuntimeSettings:
        return cls()

    def to_payload(self) -> dict[str, Any]:
        return {
            "vault_path": self.vault_path,
            "model_cache_path": self.model_cache_path,
            "local_api_port": self.local_api_port,
            "enable_ollama": self.enable_ollama,
            "enable_huggingface": self.enable_huggingface,
            "enable_llama_cpp": self.enable_llama_cpp,
            "safe_mode": self.safe_mode,
            "training_enabled": self.training_enabled,
            "raw_param_enabled": self.raw_param_enabled,
            "telemetry_enabled": self.telemetry_enabled,
        }


@dataclass
class LocalApiRuntime:
    model_hub: ModelHub
    settings: RuntimeSettings
    life_runtime: LifeRuntime
    skill_loader: SkillLoader
    installed_skill_by_id: dict[str, _SkillLike] = field(default_factory=dict)
    automation_jobs: list[dict[str, Any]] = field(default_factory=list)
    lock: Lock = field(default_factory=Lock, repr=False)
    model_cache_path: str | None = None
    invocation_db_path: Path | None = None
    skill_invocation_recorder: SkillInvocationRecorder | None = None

    @classmethod
    def build(
        cls, root: Path | str | None = None, *, model_cache_path: Path | str | None = None
    ) -> LocalApiRuntime:
        settings = RuntimeSettings.defaults()
        if root is not None:
            settings.vault_path = str(Path(root) / "vault")
        if settings.vault_path:
            Path(settings.vault_path).mkdir(parents=True, exist_ok=True)
        if model_cache_path is not None:
            settings.model_cache_path = str(Path(model_cache_path).expanduser())
        if settings.model_cache_path is not None:
            Path(settings.model_cache_path).mkdir(parents=True, exist_ok=True)
        if settings.vault_path:
            settings.vault_path = str(Path(settings.vault_path).expanduser())
        life_runtime = LifeRuntime(vault_path=settings.vault_path)
        hub = ModelHub(
            cache_root=settings.model_cache_path
            or (Path(root or Path.home() / ".calibra" / "model_hub"))
        )

        if root is not None:
            invocation_db = Path(root) / "calibra.sqlite"
        else:
            invocation_db = default_db_path()

        runtime = cls(
            model_hub=hub,
            settings=settings,
            life_runtime=life_runtime,
            skill_loader=SkillLoader(skills=_default_skillset()),
            invocation_db_path=invocation_db,
            skill_invocation_recorder=SkillInvocationRecorder(db_path=invocation_db),
        )
        runtime.model_cache_path = settings.model_cache_path
        for skill in runtime.skill_loader.as_map().values():
            runtime.installed_skill_by_id[skill.id] = skill
        if settings.enable_ollama and _ollama_has_model("smollm2:360m"):
            runtime.model_hub.pull("ollama-smollm2-360m", provider_hint="ollama", dry_run=False)
            runtime.model_hub.activate("ollama-smollm2-360m")
            runtime.sync_active_model()
        return runtime

    def _sync_active_model_with_runtime(self) -> None:
        active = next((item for item in self.model_hub.catalog() if item.active), None)
        if active is None:
            return

        profile = _to_runtime_model_profile(active)
        manager = self.life_runtime.model_manager
        manager.register_model(profile)

        if active.active and (manager.get_active() is None or manager.get_active().id != active.id):
            manager.set_active(active.id)

    def sync_active_model(self) -> None:
        try:
            self._sync_active_model_with_runtime()
        except Exception:
            # Existing runtime model manager is intentionally best-effort.
            pass

    def add_skill(
        self, skill_id: str, name: str, markdown: str, triggers: tuple[str, ...]
    ) -> _SkillLike:
        payload = _SkillLike(
            id=skill_id,
            name=name,
            description=markdown or "Custom local skill",
            markdown=markdown,
            tests=(),
            source_trace_ids=(),
            task_type="custom",
        )
        self.installed_skill_by_id[payload.id] = payload
        self.skill_loader = SkillLoader(skills=tuple(self.installed_skill_by_id.values()))
        return payload

    def list_skills(self) -> tuple[_SkillLike, ...]:
        return tuple(self.installed_skill_by_id.values())

    def skill_metrics(self) -> dict[str, Any]:
        path = self.invocation_db_path if self.invocation_db_path is not None else default_db_path()
        metrics = fetch_metrics(path)

        invoked = {entry["skill_id"]: entry for entry in metrics["skills"]}
        merged: list[dict[str, Any]] = []
        for skill in self.installed_skill_by_id.values():
            entry = invoked.get(skill.id)
            if entry is not None:
                merged.append({**entry, "name": skill.name})
            else:
                merged.append(
                    {
                        "skill_id": skill.id,
                        "name": skill.name,
                        "invocations_total": 0,
                        "invocations_24h": 0,
                        "success_rate": None,
                        "avg_duration_ms": None,
                        "last_invoked_utc": None,
                    }
                )

        for skill_id, entry in invoked.items():
            if skill_id not in self.installed_skill_by_id:
                merged.append({**entry, "name": skill_id})

        return {"skills": merged, "summary": metrics["summary"]}

    def record_job(
        self,
        *,
        goal: str,
        actions_taken: tuple[str, ...],
        unsafe_actions_blocked: tuple[str, ...],
        weights_mutated: bool,
    ) -> dict[str, Any]:
        job = {
            "job_id": uuid4().hex[:12],
            "goal": goal,
            "actions_taken": actions_taken,
            "unsafe_actions_blocked": unsafe_actions_blocked,
            "weights_mutated": bool(weights_mutated),
            "status": "done",
        }
        self.automation_jobs.append(job)
        return job


def load_runtime(
    root: Path | str | None = None, *, model_cache_path: Path | str | None = None
) -> LocalApiRuntime:
    return LocalApiRuntime.build(root=root, model_cache_path=model_cache_path)


def sync_runtime_model_state(runtime: LocalApiRuntime) -> None:
    """Best-effort refresh of life runtime active-model state from model hub state."""
    try:
        runtime._sync_active_model_with_runtime()
    except Exception:
        # The simplified API should never fail application startup on sync issues.
        pass
