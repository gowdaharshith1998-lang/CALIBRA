"""Chat and synthesis routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from brain.skill_runtime import run_with_skills
from .deps import runtime_dep
from .schemas import ChatRequest, ChatResponse
from .state import LocalApiRuntime


router = APIRouter()


@router.post("/chat")
def chat(payload: ChatRequest, runtime: LocalApiRuntime = Depends(runtime_dep)):
    runtime.sync_active_model()
    mode = (payload.mode or "raw").strip().lower()
    if mode not in {"raw", "graph", "synth", "skill-assisted", "deterministic synth"}:
        mode = "raw"

    if mode == "synth" or mode == "deterministic synth":
        result = runtime.life_runtime.synth(payload.message)
        return ChatResponse(
            message=payload.message,
            response=result.answer,
            mode=mode,
            model_id=result.model_id,
            facts=result.facts,
            uncertainty=0.3,
            verifier_status="not_required",
        )

    if mode == "graph":
        packet = runtime.life_runtime.context(payload.message)
        facts = tuple(fact.text for fact in packet.facts)
        response_text = "\n".join(facts[:6]) if facts else "I have no grounded memory for that query yet."
        uncertainty = 1.0 - min(1.0, len(facts) * 0.12) if facts else 1.0
        return ChatResponse(
            message=payload.message,
            response=response_text,
            mode=mode,
            model_id=runtime.life_runtime.model_manager.get_active().id if runtime.life_runtime.model_manager.get_active() else None,
            facts=facts,
            uncertainty=uncertainty,
            verifier_status="passed",
        )

    answer = runtime.life_runtime.ask(payload.message)
    response_text = answer.answer
    facts = tuple(fact.text for fact in answer.context_packet.facts)
    uncertainty = 1.0 - min(1.0, len(facts) * 0.15) if facts else 1.0

    if mode == "skill-assisted":
        response_text = run_with_skills(
            payload.message,
            loader=runtime.skill_loader,
            fact_text=facts,
            max_matches=2,
        )

    return ChatResponse(
        message=payload.message,
        response=response_text,
        mode=mode,
        model_id=answer.active_model_id,
        facts=facts,
        uncertainty=uncertainty,
        verifier_status="passed",
    )


@router.post("/synth")
def synth(payload: ChatRequest, runtime: LocalApiRuntime = Depends(runtime_dep)):
    payload.mode = "synth"
    return chat(payload, runtime=runtime)
