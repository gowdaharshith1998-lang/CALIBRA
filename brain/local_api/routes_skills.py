"""Skill management routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Response

from .deps import runtime_dep
from .schemas import SkillInstallRequest, TeachRequest, TeachResponse
from .state import LocalApiRuntime

router = APIRouter(prefix="/skills", tags=["skills"])


_METRICS_HEADERS = {"Vary": "Accept", "Cache-Control": "no-store, private"}


def _serialize_skill(skill) -> dict:
    return {
        "id": skill.id,
        "name": skill.name,
        "description": skill.description,
        "task_type": skill.task_type,
        "triggers": tuple(skill.source_trace_ids)
        if getattr(skill, "source_trace_ids", None) is not None
        else (),
    }


@router.get("")
def list_skills(runtime: LocalApiRuntime = Depends(runtime_dep)) -> dict:
    return {"skills": [_serialize_skill(skill) for skill in runtime.list_skills()]}


@router.get("/metrics")
def get_skill_metrics(response: Response, runtime: LocalApiRuntime = Depends(runtime_dep)) -> dict:
    for key, value in _METRICS_HEADERS.items():
        response.headers[key] = value
    return runtime.skill_metrics()


@router.post("/install")
def install_skill(
    payload: SkillInstallRequest, runtime: LocalApiRuntime = Depends(runtime_dep)
) -> dict:
    skill_id = (
        payload.skill_id or (payload.name or "").strip().lower().replace(" ", "-") or "custom-skill"
    )
    name = payload.name or skill_id.replace("-", " ").title()
    markdown = payload.markdown or f"# {name}"
    skill = runtime.add_skill(
        skill_id=skill_id, name=name, markdown=markdown, triggers=payload.triggers
    )
    return {
        "skill": _serialize_skill(skill),
        "status": "installed",
    }


@router.post("/teach")
def teach_skill(payload: TeachRequest, runtime: LocalApiRuntime = Depends(runtime_dep)) -> dict:
    report = runtime.life_runtime.teach(payload.topic)
    return TeachResponse(
        topic=report.topic,
        lessons=report.lessons,
        ingested_count=report.ingested_count,
        learning_status="ok",
    ).dict()
