"""Pydantic schemas for local API request and response payloads."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    checks: tuple[str, ...] = ()
    services: dict[str, Any] = Field(default_factory=dict)


class ModelSummary(BaseModel):
    id: str
    name: str
    provider: str
    source: str
    model_id: str
    local_path: str | None = None
    status: str
    active: bool
    size_label: str
    capabilities: tuple[str, ...]
    downloaded_at: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ModelPullRequest(BaseModel):
    model_id: str
    dry_run: bool = False
    provider: str | None = None


class ModelActivateRequest(BaseModel):
    model_id: str


class ChatRequest(BaseModel):
    message: str
    mode: str = "raw"
    model_id: str | None = None
    web_enabled: bool = False
    tools_enabled: bool = False
    remember: bool = True


class ChatToolPlan(BaseModel):
    actions_taken: tuple[str, ...] = ()
    unsafe_actions_blocked: tuple[str, ...] = ()
    weights_mutated: bool = False


class ChatTelemetry(BaseModel):
    tool_plan: ChatToolPlan | None = None
    facts_used: tuple[str, ...] = ()
    verifier: str = "unknown"
    notes: tuple[str, ...] = ()
    unverified: bool = False
    faithfulness_score: float | None = None


class ChatResponse(BaseModel):
    message: str
    response: str
    mode: str
    model_id: str | None
    facts: tuple[str, ...] = ()
    uncertainty: float | None = None
    verifier_status: str = "unknown"
    telemetry: ChatTelemetry = Field(default_factory=ChatTelemetry)


class MemoryRememberRequest(BaseModel):
    text: str


class MemoryIngestTextRequest(BaseModel):
    title: str
    text: str


class MemoryIngestFileRequest(BaseModel):
    path: str


class SkillInstallRequest(BaseModel):
    skill_id: str | None = None
    name: str | None = None
    markdown: str | None = None
    triggers: tuple[str, ...] = ()


class TeachRequest(BaseModel):
    topic: str


class TeachResponse(BaseModel):
    topic: str
    lessons: tuple[str, ...]
    ingested_count: int
    learning_status: str


class AutomationRequest(BaseModel):
    goal: str


class AutomationRunResponse(BaseModel):
    goal: str
    unsafe_actions_blocked: tuple[str, ...]
    actions_taken: tuple[str, ...]
    weights_mutated: bool


class AutomationJob(BaseModel):
    job_id: str
    goal: str
    unsafe_actions_blocked: tuple[str, ...] = ()
    actions_taken: tuple[str, ...] = ()
    weights_mutated: bool = False
    status: str = "done"


class LearningStatusResponse(BaseModel):
    training_enabled: bool
    raw_parameter_disabled: bool
    safe_mode_enabled: bool
    total_queued_jobs: int
    trusted_examples: int
    latest_eval: str = "not run"


class ExportDatasetRequest(BaseModel):
    path: str | None = None
    dry_run: bool = True


class AdapterDryRunRequest(BaseModel):
    base_model_id: str = "smollm2"
    adapter_name: str = "default"
    r: int = 4
    alpha: int = 8
    dropout: float = 0.1
    target_modules: tuple[str, ...] = ("q_proj", "v_proj")
    max_steps: int = 100
    learning_rate: float = 1e-4
    dataset_path: str | None = None
    output_dir: str | None = None
    dry_run: bool = True
    allow_raw_parameter_update: bool = False


class LearningAdapterResponse(BaseModel):
    accepted: bool
    message: str
    adapter_id: str
    dataset_hash: str


class SecurityScanRequest(BaseModel):
    target: str = ""


class SecurityScanResponse(BaseModel):
    file: str
    findings: tuple[str, ...]
    recommendations: tuple[str, ...]
    blocked_actions: tuple[str, ...] = ()
    generated_at_utc: str


class SecurityStatusResponse(BaseModel):
    local_only: bool
    raw_parameter_disabled: bool
    safe_mode_enabled: bool
    training_enabled: bool
    unsafe_action_blocks: tuple[str, ...] = ()
    reward_hacking_checks: tuple[str, ...] = ("policy_gate", "quality_gate")
    policy_gates: tuple[str, ...] = ("approval_required", "local_only")
    policy_checks: tuple[str, ...] = (
        "model_download_controlled",
        "learning_gated",
        "raw_param_disabled",
    )


class SettingsPayload(BaseModel):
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
