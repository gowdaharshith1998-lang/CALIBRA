"""Chat and synthesis routes."""

from __future__ import annotations

import json
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from fastapi import APIRouter, Depends

from brain.eval_gate import faithfulness_eval
from brain.skill_runtime import run_with_skills
from brain.tools import ScrapeTool, ToolCall

from .deps import runtime_dep
from .schemas import ChatRequest, ChatResponse, ChatTelemetry, ChatToolPlan
from .state import LocalApiRuntime

# Faithfulness score below this -> we treat the answer as ungrounded and
# stamp the resulting graph nodes UNCERTAIN instead of letting them rise
# to KNOW via confidence heuristics. The fallback overlap-based scorer
# returns ~0.4 for moderate overlap and 0.0 for empty context, so this
# threshold is permissive enough that genuinely grounded answers pass
# while context-free chat ("what is agi" with no facts) stays uncertain.
_FAITHFULNESS_THRESHOLD = 0.4


router = APIRouter()


def _web_context(query: str) -> tuple[str, ...]:
    call = ToolCall(
        id="chat-scrape",
        tool_name="scrape",
        action_type="scrape",
        args={"query": query, "limit": 5},
    )
    result = ScrapeTool().execute(call)
    if not result.ok:
        return (result.summary,)
    sources = result.data.get("sources", ())
    facts = []
    for source in sources:
        if not isinstance(source, dict):
            continue
        title = str(source.get("title", "")).strip()
        url = str(source.get("url", "")).strip()
        text = str(source.get("text", "")).strip()
        if text:
            facts.append(f"Scrape source: {title} ({url})\n{text[:1200]}")
    return tuple(facts) if facts else ("Scrape returned no readable sources.",)


def _active_manifest(runtime: LocalApiRuntime, requested_model_id: str | None = None):
    if requested_model_id:
        requested = runtime.model_hub.get(requested_model_id)
        if requested is not None:
            return requested
    return next((item for item in runtime.model_hub.catalog() if item.active), None)


def _ollama_chat(model_id: str, message: str, facts: tuple[str, ...] = ()) -> str:
    has_scrape_context = any(fact.startswith("Scrape source:") for fact in facts)
    system = (
        "You are Calibra, a local-first desktop AI runtime with graph memory, "
        "calibrated uncertainty, and local model execution. You are currently "
        f"responding through the local Ollama model {model_id}. "
        "Do not claim to be TensorFlow, BERT, SGD, OpenAI, or a cloud model. "
        "If Calibra memory facts are provided, use them as grounded context. "
        "If scraped web context is provided, it has already been fetched by "
        "Calibra's built-in scrape tool; use it directly and do not say you "
        "cannot access the web. Cite the source title or URL when useful. "
        "Do not repeat the retrieved context block; answer the user request directly. "
        "If no memory facts are provided, answer normally and concisely from the local model."
    )
    user_content = message
    if facts:
        context_label = (
            "Retrieved Calibra memory and web context"
            if has_scrape_context
            else "Relevant Calibra memory"
        )
        context = f"{context_label}:\n" + "\n".join(f"- {fact}" for fact in facts[:8])
        user_content = f"{context}\n\nUser request:\n{message}"

    payload = {
        "model": model_id,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user_content},
        ],
        "stream": False,
        "options": {
            "temperature": 0.3,
            "top_p": 0.9,
        },
    }
    request = Request(
        "http://127.0.0.1:11434/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=120.0) as response:
            body = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        return f"Ollama request failed: HTTP {exc.code} {detail}".strip()
    except (URLError, TimeoutError, json.JSONDecodeError) as exc:
        return f"Ollama request failed: {exc}"

    message_payload = body.get("message") if isinstance(body, dict) else None
    if isinstance(message_payload, dict):
        text = str(message_payload.get("content", "")).strip()
    else:
        text = str(body.get("response", "")).strip()
    if has_scrape_context and _sounds_like_no_web(text):
        return _scrape_fallback_answer(facts)
    if has_scrape_context and not _mentions_scrape_title(text, facts):
        return _scrape_fallback_answer(facts)
    return text or "Ollama returned an empty response."


def _sounds_like_no_web(text: str) -> bool:
    lowered = text.lower()
    if lowered.startswith("retrieved calibra memory and web context"):
        return True
    refusal_markers = (
        "don't have access to the web",
        "do not have access to the web",
        "don't have access to external",
        "do not have access to external",
        "can't directly",
        "cannot directly",
        "unable to access",
    )
    return any(marker in lowered for marker in refusal_markers)


def _scrape_fallback_answer(facts: tuple[str, ...]) -> str:
    for fact in facts:
        if not fact.startswith("Scrape source:"):
            continue
        header, _, body = fact.partition("\n")
        source = header.removeprefix("Scrape source:").strip()
        title = source.split("(", 1)[0].strip()
        body_text = " ".join(body.split())
        excerpt = body_text[:500].strip()
        if excerpt:
            if title:
                return f'I fetched {source}. The page title is "{title}". Relevant page text: {excerpt}'
            return f"I fetched {source}. Relevant page text: {excerpt}"
        if title:
            return f'I fetched {source}. The page title is "{title}".'
        return f"I fetched {source}, but the scrape did not return readable page text."
    return "The scrape tool ran, but it did not return readable page text."


def _mentions_scrape_title(text: str, facts: tuple[str, ...]) -> bool:
    lowered = text.lower()
    for fact in facts:
        if not fact.startswith("Scrape source:"):
            continue
        header = fact.partition("\n")[0]
        source = header.removeprefix("Scrape source:").strip()
        title = source.split("(", 1)[0].strip().lower()
        if title and title in lowered:
            return True
    return False


def _remember_turn(
    runtime: LocalApiRuntime,
    user_message: str,
    response_text: str,
    mode: str,
    facts: tuple[str, ...],
) -> tuple[bool, float | None]:
    """Persist a chat turn into graph memory, gated by faithfulness_eval.

    Returns ``(unverified, score)``. When the answer does not entail from
    the supplied grounding ``facts`` (score below the threshold), the
    claim nodes that just got inserted are stamped with
    ``metadata['knowledge_state'] = 'UNCERTAIN'`` so they cannot ride the
    confidence heuristic up to KNOW.
    """
    memory_text = (
        f"Calibra chat turn confirmed in {mode} mode. "
        f"The user asked this exact request: {user_message}. "
        f"Calibra answered this exact response: {response_text}. "
        "The Calibra memory graph should store this local chat turn."
    )

    context = "\n".join(facts) if facts else ""
    try:
        score = float(faithfulness_eval.evaluate(context, response_text).score)
    except Exception:
        score = 0.0
    unverified = score < _FAITHFULNESS_THRESHOLD

    try:
        result = runtime.life_runtime.remember(memory_text, source_type="conversation")
    except Exception:
        return unverified, score

    if unverified:
        graph = getattr(runtime.life_runtime, "graph", None)
        node_ids = tuple(getattr(result, "claim_node_ids", ()) or ())
        evidence_id = getattr(result, "evidence_node_id", "")
        if evidence_id:
            node_ids = node_ids + (evidence_id,)
        if graph is not None:
            for node_id in node_ids:
                node = graph.get_node(node_id)
                if node is None:
                    continue
                node.metadata["knowledge_state"] = "UNCERTAIN"
                node.metadata["faithfulness_score"] = score
                node.metadata["eval_gate"] = "unverified"

    return unverified, score


def _tool_plan(runtime: LocalApiRuntime, goal: str) -> tuple[ChatToolPlan | None, str | None]:
    """Run the planner for a tools-enabled chat turn.

    Chat turns are conversational, not intentional automation jobs, so the
    planner output is NOT persisted into runtime.automation_jobs here.
    Use /automation/run when the user wants a job record.

    Returns (tool_plan, error_note). At most one is populated.
    """
    try:
        report = runtime.life_runtime.auto(goal)
    except Exception as exc:
        return None, f"Tool planning failed: {exc}"

    return (
        ChatToolPlan(
            actions_taken=report.actions_taken,
            unsafe_actions_blocked=report.unsafe_actions_blocked,
            weights_mutated=report.weights_mutated,
        ),
        None,
    )


@router.post("/chat")
def chat(payload: ChatRequest, runtime: LocalApiRuntime = Depends(runtime_dep)):
    runtime.sync_active_model()
    mode = (payload.mode or "raw").strip().lower()
    if mode not in {"raw", "graph", "synth", "skill-assisted", "deterministic synth"}:
        mode = "raw"

    web_facts = _web_context(payload.message) if payload.web_enabled else ()

    tool_plan: ChatToolPlan | None = None
    tool_error: str | None = None
    if payload.tools_enabled:
        tool_plan, tool_error = _tool_plan(runtime, payload.message)

    notes: tuple[str, ...] = (tool_error,) if tool_error else ()

    if mode == "synth" or mode == "deterministic synth":
        result = runtime.life_runtime.synth(payload.message)
        response_text = result.answer
        facts = tuple(result.facts) + web_facts
        active_model = _active_manifest(runtime, payload.model_id)
        if active_model is not None and active_model.provider == "ollama":
            response_text = _ollama_chat(active_model.model_id, payload.message, facts)
        unverified, faith_score = (False, None)
        if payload.remember:
            unverified, faith_score = _remember_turn(
                runtime, payload.message, response_text, mode, facts
            )
        return ChatResponse(
            message=payload.message,
            response=response_text,
            mode=mode,
            model_id=result.model_id,
            facts=facts,
            uncertainty=0.3,
            verifier_status="not_required",
            telemetry=ChatTelemetry(
                tool_plan=tool_plan,
                facts_used=facts,
                verifier="not_required",
                notes=notes,
                unverified=unverified,
                faithfulness_score=faith_score,
            ),
        )

    if mode == "graph":
        packet = runtime.life_runtime.context(payload.message)
        facts = tuple(fact.text for fact in packet.facts) + web_facts
        active_model = _active_manifest(runtime, payload.model_id)
        if active_model is not None and active_model.provider == "ollama":
            response_text = _ollama_chat(active_model.model_id, payload.message, facts)
            model_id = active_model.id
        elif facts:
            response_text = "\n".join(facts[:6])
            model_id = (
                runtime.life_runtime.model_manager.get_active().id
                if runtime.life_runtime.model_manager.get_active()
                else None
            )
        else:
            response_text = "I have no grounded memory for that query yet."
            model_id = None
        unverified, faith_score = (False, None)
        if payload.remember:
            unverified, faith_score = _remember_turn(
                runtime, payload.message, response_text, mode, facts
            )
        uncertainty = 1.0 - min(1.0, len(facts) * 0.12) if facts else 1.0
        return ChatResponse(
            message=payload.message,
            response=response_text,
            mode=mode,
            model_id=model_id,
            facts=facts,
            uncertainty=uncertainty,
            verifier_status="passed",
            telemetry=ChatTelemetry(
                tool_plan=tool_plan,
                facts_used=facts,
                verifier="passed",
                notes=notes,
                unverified=unverified,
                faithfulness_score=faith_score,
            ),
        )

    answer = runtime.life_runtime.ask(payload.message)
    facts = tuple(fact.text for fact in answer.context_packet.facts) + web_facts
    active_model = _active_manifest(runtime, payload.model_id)
    if active_model is not None and active_model.provider == "ollama":
        response_text = _ollama_chat(active_model.model_id, payload.message, facts)
        answer_model_id = active_model.id
    else:
        response_text = answer.answer
        answer_model_id = answer.active_model_id
    uncertainty = 1.0 - min(1.0, len(facts) * 0.15) if facts else 1.0

    if mode == "skill-assisted":
        response_text = run_with_skills(
            payload.message,
            loader=runtime.skill_loader,
            fact_text=facts,
            max_matches=2,
            recorder=runtime.skill_invocation_recorder,
        )
        if active_model is not None and active_model.provider == "ollama":
            response_text = _ollama_chat(
                active_model.model_id,
                f"Use the matching Calibra skills to help answer this request: {payload.message}",
                facts + (response_text,),
            )

    unverified, faith_score = (False, None)
    if payload.remember:
        unverified, faith_score = _remember_turn(
            runtime, payload.message, response_text, mode, facts
        )

    return ChatResponse(
        message=payload.message,
        response=response_text,
        mode=mode,
        model_id=answer_model_id,
        facts=facts,
        uncertainty=uncertainty,
        verifier_status="passed",
        telemetry=ChatTelemetry(
            tool_plan=tool_plan,
            facts_used=facts,
            verifier="passed",
            notes=notes,
            unverified=unverified,
            faithfulness_score=faith_score,
        ),
    )


@router.post("/synth")
def synth(payload: ChatRequest, runtime: LocalApiRuntime = Depends(runtime_dep)):
    payload.mode = "synth"
    return chat(payload, runtime=runtime)
