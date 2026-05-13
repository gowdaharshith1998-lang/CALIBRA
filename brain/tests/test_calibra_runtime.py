"""Tests for Calibra runtime orchestration."""

from __future__ import annotations
from dataclasses import dataclass

from brain.cortex import calibra_runtime
from brain.cortex import CalibraResponse, CalibraRuntime
from brain.evolution import EvolutionLog
from brain.graph_memory import GraphNode, InMemoryGraphMemory


@dataclass
class _MockOrgan:
    name: str = "mock-runtime"
    model_id: str = "mock-runtime"
    capabilities: set[str] = None

    def __post_init__(self):
        self.capabilities = self.capabilities or {"chat"}

    def healthcheck(self):
        return None

    def generate(self, prompt: str, *, max_new_tokens: int = 128) -> str:
        return "runtime-generate"

    def chat(self, messages: list[dict[str, str]], *, max_new_tokens: int = 128) -> str:
        return "runtime-chat"


def _graph_with_fact():
    g = InMemoryGraphMemory()
    g.add_node(
        GraphNode(
            id="n1",
            node_type="belief",
            text="alpha fact",
            confidence=0.9,
            trust=0.7,
        )
    )
    return g


class _LocalSmokeOrgan:
    name: str = "smollm2"
    model_id: str = "smollm2"

    def __init__(self) -> None:
        self.generated = False

    def generate(self, prompt: str, *, max_new_tokens: int = 128) -> str:
        self.generated = True
        return "ok"

    def chat(self, messages: list[dict[str, str]], *, max_new_tokens: int = 128) -> str:
        return "ok"

    def healthcheck(self):
        return None


def test_runtime_builds_context_and_calls_organ():
    runtime = CalibraRuntime(graph=_graph_with_fact(), organ=_MockOrgan())
    response = runtime.ask("what is alpha?")
    assert isinstance(response, CalibraResponse)
    assert response.answer == "runtime-chat"
    assert response.context_packet.query == "what is alpha?"


def test_runtime_logs_learning_event():
    log = EvolutionLog()
    runtime = CalibraRuntime(graph=_graph_with_fact(), organ=_MockOrgan(), evolution_log=log)
    response = runtime.ask("what is alpha?")
    assert response.learning_event_id is not None
    event = log.get(response.learning_event_id)
    assert event is not None
    assert event.event_type == "query_answered"


def test_runtime_no_smollm2_load_by_default():
    # If runtime default path accidentally instantiates SmolLM2, this test
    # remains valid because the default is the context-only local organ.
    runtime = CalibraRuntime(graph=_graph_with_fact())
    response = runtime.ask("health check")
    assert response.organ_name == "context-only"


def test_smoke_local_mode_invokes_local_generation(monkeypatch, capsys):
    probe = _LocalSmokeOrgan()
    monkeypatch.setenv("CALIBRA_USE_LOCAL_MODEL", "1")
    monkeypatch.setattr(calibra_runtime, "_build_default_organ", lambda: probe)
    calibra_runtime._run_smoke()
    output = capsys.readouterr().out
    assert "local_generation: ok" in output
    assert probe.generated is True
