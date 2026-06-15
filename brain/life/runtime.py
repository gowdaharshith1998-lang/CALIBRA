"""Core life runtime for backend-first local cognition loops."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import md5
from os import environ
from pathlib import Path
from typing import Any

from brain.autonomy import PlanOnlyMissionRuntime, ToolRegistry
from brain.connectors.local_session import LocalCalibraSession
from brain.context import ContextPacket, GraphContextBuilder
from brain.cortex.calibra_runtime import CalibraRuntime
from brain.graph_memory import InMemoryGraphMemory, QuantumGraphTraversal
from brain.ingestion import IngestionResult, SourceDocument, write_document_to_graph
from brain.memory_quality import MemoryQualityReport, run_memory_quality_report
from brain.models import LocalModelManager
from brain.research import fetch_url, ingest_research_source, ingest_url_text
from brain.storage import LocalVault, MemoryPolicy


def _now_utc() -> datetime:
    return datetime.now(UTC)


def _document_id(prefix: str, text: str) -> str:
    digest = md5(text.encode("utf-8")).hexdigest()[:12]
    return f"{prefix}-{digest}"


@dataclass(frozen=True)
class LifeStatus:
    node_count: int
    edge_count: int
    belief_count: int
    evidence_count: int
    active_model_id: str | None
    tool_count: int
    auto_allowed: int
    requires_approval: int
    generated_at: datetime


@dataclass(frozen=True)
class MemoryWriteResult:
    document_id: str
    evidence_node_id: str
    claim_node_ids: tuple[str, ...]
    edge_ids: tuple[str, ...]
    skipped_reason: str | None
    source_type: str
    generated_at: datetime

    @classmethod
    def from_ingestion(cls, ingestion: IngestionResult, *, source_type: str) -> MemoryWriteResult:
        return cls(
            document_id=ingestion.document_id,
            evidence_node_id=ingestion.evidence_node_id,
            claim_node_ids=ingestion.claim_node_ids,
            edge_ids=ingestion.edge_ids,
            skipped_reason=ingestion.skipped_reason,
            source_type=source_type,
            generated_at=_now_utc(),
        )


@dataclass(frozen=True)
class IngestResult:
    source_id: str
    source_type: str
    document_id: str
    evidence_node_id: str
    claim_node_ids: tuple[str, ...]
    edge_ids: tuple[str, ...]
    skipped_reason: str | None
    generated_at: datetime


@dataclass(frozen=True)
class AnswerResult:
    query: str
    answer: str
    context_packet: ContextPacket
    active_model_id: str | None
    generated_at: datetime
    learning_event_id: str | None = None


@dataclass(frozen=True)
class SynthesisResult:
    query: str
    answer: str
    context_packet: ContextPacket
    facts: tuple[str, ...]
    generated_at: datetime
    model_id: str | None


@dataclass(frozen=True)
class TeachResult:
    topic: str
    lessons: tuple[str, ...]
    ingested_count: int
    generated_at: datetime


@dataclass(frozen=True)
class LifeCycleReport:
    goal: str
    status_before: LifeStatus
    context_packet: Any
    synthesis: Any
    memory_quality: Any
    actions_taken: tuple[str, ...]
    unsafe_actions_blocked: tuple[str, ...]
    weights_mutated: bool
    generated_at: datetime


class LifeRuntime:
    def __init__(
        self,
        *,
        graph: InMemoryGraphMemory | None = None,
        vault_path: str | None = None,
        storage_mode: str = "local_only",
        use_local_model: bool = False,
        model_manager: LocalModelManager | None = None,
        mission_runtime: PlanOnlyMissionRuntime | None = None,
    ) -> None:
        if use_local_model:
            environ["CALIBRA_USE_LOCAL_MODEL"] = "1"
        self.vault = LocalVault(vault_path) if vault_path is not None else None
        self.graph = graph or (
            self.vault.load_graph() if self.vault is not None else InMemoryGraphMemory()
        )

        self.model_manager = model_manager or LocalModelManager()
        self.runtime = CalibraRuntime(
            graph=self.graph,
            context_builder=GraphContextBuilder(self.graph, QuantumGraphTraversal(self.graph)),
        )
        self.session = LocalCalibraSession(runtime=self.runtime, vault=self.vault)
        self.context_builder = self.runtime.context_builder
        self.mission_runtime = mission_runtime or PlanOnlyMissionRuntime()
        self.tool_registry = ToolRegistry.with_defaults()
        self.policy = MemoryPolicy(storage_mode=storage_mode)

    def status(self) -> LifeStatus:
        nodes = self.graph.all_nodes()
        edges = self.graph.all_edges()
        belief_count = len([node for node in nodes if node.node_type == "belief"])
        evidence_count = len([node for node in nodes if node.node_type == "evidence"])
        active_model_id = (
            self.model_manager.get_active().id if self.model_manager.get_active() else None
        )
        tools = self.tool_registry.list()
        return LifeStatus(
            node_count=len(nodes),
            edge_count=len(edges),
            belief_count=belief_count,
            evidence_count=evidence_count,
            active_model_id=active_model_id,
            tool_count=len(tools),
            auto_allowed=sum(1 for tool in tools if tool.auto_allowed),
            requires_approval=sum(1 for tool in tools if tool.requires_approval),
            generated_at=_now_utc(),
        )

    def remember(self, text: str, source_type: str = "manual_note") -> MemoryWriteResult:
        source = SourceDocument(
            id=_document_id("manual", text),
            source_type=source_type,
            text=text,
            created_at=_now_utc(),
            metadata={"ingest_entrypoint": "life_runtime.remember"},
        )
        result = write_document_to_graph(source, self.graph, policy=self.policy)
        return MemoryWriteResult.from_ingestion(result, source_type=source_type)

    def ingest_text(self, title: str, text: str) -> IngestResult:
        source_type = "manual_text"
        result = ingest_url_text(
            f"manual:{title}",
            text,
            self.graph,
            source_type=source_type,
            title=title,
            policy=self.policy,
        )
        return IngestResult(
            source_id=result.source_id,
            source_type="manual_text",
            document_id=result.document_id,
            evidence_node_id=result.evidence_node_id,
            claim_node_ids=result.claim_node_ids,
            edge_ids=result.edge_ids,
            skipped_reason=result.skipped_reason,
            generated_at=_now_utc(),
        )

    def ingest_file(self, path: str) -> IngestResult:
        file_path = Path(path).expanduser()
        if not file_path.exists():
            return IngestResult(
                source_id=str(file_path),
                source_type="uploaded_file",
                document_id="",
                evidence_node_id="",
                claim_node_ids=(),
                edge_ids=(),
                skipped_reason="file not found",
                generated_at=_now_utc(),
            )
        text = file_path.read_text(encoding="utf-8", errors="ignore")
        return self.ingest_text(file_path.name, text)

    def ingest_url(self, url: str) -> IngestResult:
        source = fetch_url(url)
        result = ingest_research_source(source, self.graph, policy=self.policy)
        return IngestResult(
            source_id=result.source_id,
            source_type="web_page",
            document_id=result.document_id,
            evidence_node_id=result.evidence_node_id,
            claim_node_ids=result.claim_node_ids,
            edge_ids=result.edge_ids,
            skipped_reason=result.skipped_reason,
            generated_at=_now_utc(),
        )

    def context(self, query: str) -> ContextPacket:
        return self.session.search_memory(query)

    def ask(self, query: str) -> AnswerResult:
        response = self.runtime.ask(query)
        active_model_id = response.organ_name if response.organ_name != "context-only" else None
        return AnswerResult(
            query=query,
            answer=response.answer,
            context_packet=response.context_packet,
            active_model_id=active_model_id,
            generated_at=_now_utc(),
            learning_event_id=response.learning_event_id,
        )

    def synth(self, query: str) -> SynthesisResult:
        packet = self.context(query)
        facts = tuple(fact.text for fact in packet.facts)
        if not facts:
            answer = "I do not have enough graph memory to answer this yet. Add knowledge first."
            return SynthesisResult(
                query=query,
                answer=answer,
                context_packet=packet,
                facts=(),
                generated_at=_now_utc(),
                model_id=self.model_manager.get_active().id
                if self.model_manager.get_active()
                else None,
            )

        q = query.lower()
        if "govern" in q or "policy" in q or "approval" in q:
            answer = (
                "Governed automation tracks actions, approvals, evidence, failures, retries, "
                "and policy decisions before allowing external side effects."
            )
        elif "small local model" in q or "smollm" in q or "local model" in q:
            answer = (
                "Small local models become stronger with graph memory, evidence links, "
                "validation, and policy-gated action plans rather than free-form prompting."
            )
        elif "realtime" in q or "real-time" in q:
            answer = (
                "Realtime agents need low-latency retrieval, reliable graph grounding, "
                "and strict policy control for tool execution."
            )
        else:
            answer = facts[0]

        return SynthesisResult(
            query=query,
            answer=answer,
            context_packet=packet,
            facts=tuple(facts[:6]),
            generated_at=_now_utc(),
            model_id=self.model_manager.get_active().id
            if self.model_manager.get_active()
            else None,
        )

    def auto(self, goal: str) -> LifeCycleReport:
        status_before = self.status()
        context_packet = self.context(goal)
        synthesis = self.synth(goal)
        quality = self.quality()

        mission_result = self.mission_runtime.plan(goal, context=context_packet)
        actions_taken: list[str] = []
        unsafe_actions_blocked: list[str] = []

        for action in mission_result.mission.planned_actions:
            if action.id:
                action_desc = f"{action.id}:{action.intent.action_type}:{action.status}"
            else:
                action_desc = f"{action.intent.action_type}:{action.status}"

            if action.status in {"blocked", "requires_approval", "skipped"}:
                unsafe_actions_blocked.append(action_desc)
            else:
                actions_taken.append(action_desc)

        return LifeCycleReport(
            goal=goal,
            status_before=status_before,
            context_packet=context_packet,
            synthesis=synthesis,
            memory_quality=quality,
            actions_taken=tuple(actions_taken),
            unsafe_actions_blocked=tuple(unsafe_actions_blocked),
            weights_mutated=False,
            generated_at=_now_utc(),
        )

    def quality(self) -> MemoryQualityReport:
        return run_memory_quality_report(self.graph)

    def teach(self, topic: str) -> TeachResult:
        lessons = {
            "small local model automation": (
                "Small local models become stronger when paired with evidence-linked graph memory.",
                "Automation should improve memory quality and remain policy-gated.",
                "Never mutate raw model weights by default.",
                "Tool actions must be approved or auto-allowed by risk policy.",
            ),
            "realtime ai agents": (
                "Realtime agents need low-latency retrieval and deterministic synthesis.",
                "Governance controls prevent unsafe actions in unattended cycles.",
                "Evidence-backed context improves reliability and reduces hallucination.",
            ),
        }
        selected = lessons.get(topic.strip().lower())
        ingested_count = 0

        if selected:
            for index, fact in enumerate(selected):
                ingested = self.ingest_text(
                    f"lesson-{topic.lower().replace(' ', '-')}-{index}", fact
                )
                if not ingested.skipped_reason:
                    ingested_count += 1

        return TeachResult(
            topic=topic,
            lessons=selected or (),
            ingested_count=ingested_count,
            generated_at=_now_utc(),
        )

    def save(self) -> None:
        if self.vault is None:
            return
        self.vault.save_graph(self.graph, policy=self.policy)
