"""Phase 31 life runtime tests."""

from brain.graph_memory import GraphEdge, GraphNode, InMemoryGraphMemory
from brain.life import LifeRuntime


def test_life_status_counts_nodes_and_tools():
    graph = InMemoryGraphMemory()
    graph.add_node(
        GraphNode(
            id="belief-1",
            node_type="belief",
            text="Calibra uses graph memory.",
            trust=0.8,
        )
    )
    graph.add_node(
        GraphNode(
            id="evidence-1",
            node_type="evidence",
            text="manual note source",
        )
    )
    graph.add_edge(
        GraphEdge(
            id="belief-1->evidence-1",
            source_id="belief-1",
            target_id="evidence-1",
            edge_type="derived_from",
        )
    )

    runtime = LifeRuntime(graph=graph)
    status = runtime.status()

    assert status.node_count == 2
    assert status.edge_count == 1
    assert status.belief_count == 1
    assert status.evidence_count == 1
    assert status.tool_count > 0


def test_life_remember_writes_memory(tmp_path):
    runtime = LifeRuntime(vault_path=str(tmp_path / "vault"))
    result = runtime.remember("SmolLM2 can run locally with graph memory support.")

    assert result.document_id
    assert result.skipped_reason is None

    status = runtime.status()
    assert status.node_count >= 2


def test_life_synth_uses_graph_context():
    runtime = LifeRuntime()
    runtime.remember("Calibra uses graph memory, not stateless prompting.")
    result = runtime.synth("What is the core memory behavior?")

    assert result.facts
    assert "graph memory" in result.answer.lower()


def test_life_auto_does_not_mutate_weights():
    runtime = LifeRuntime()
    report = runtime.auto("improve local automation")

    assert not report.weights_mutated
    assert report.goal == "improve local automation"


def test_life_save_no_ui_artifacts(tmp_path):
    runtime = LifeRuntime(vault_path=str(tmp_path / "vault"))
    runtime.remember("No UI artifacts during storage.")
    runtime.save()

    paths = [p.name for p in (tmp_path / "vault").iterdir()]
    assert all(not name.endswith((".html", ".css", ".js")) for name in paths)
