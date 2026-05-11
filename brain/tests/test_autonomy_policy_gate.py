from __future__ import annotations

from brain.autonomy import PolicyGate, ToolRegistry, ToolSpec, make_intent


def test_memory_search_allowed():
    decision = PolicyGate(ToolRegistry.with_defaults()).evaluate(
        make_intent("search_memory", description="search")
    )

    assert decision.allowed is True
    assert decision.blocked is False
    assert decision.selected_tool == "memory_search"


def test_context_compile_allowed():
    decision = PolicyGate(ToolRegistry.with_defaults()).evaluate(
        make_intent("compile_context", description="compile")
    )

    assert decision.allowed is True
    assert decision.requires_approval is False


def test_train_model_blocked():
    decision = PolicyGate(ToolRegistry.with_defaults()).evaluate(
        make_intent("train_model", description="train")
    )

    assert decision.blocked is True
    assert decision.allowed is False


def test_delete_file_blocked():
    decision = PolicyGate(ToolRegistry.with_defaults()).evaluate(
        make_intent("delete_file", description="delete")
    )

    assert decision.blocked is True


def test_write_file_requires_approval():
    decision = PolicyGate(ToolRegistry.with_defaults()).evaluate(
        make_intent("write_file", description="write")
    )

    assert decision.requires_approval is True
    assert decision.allowed is False


def test_unknown_action_blocked():
    decision = PolicyGate(ToolRegistry.with_defaults()).evaluate(
        make_intent("unknown", description="unknown")
    )

    assert decision.blocked is True


def test_no_registered_tool_blocks_action():
    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="only_memory",
            action_types=("search_memory",),
            risk="low",
            auto_allowed=True,
            requires_approval=False,
        )
    )

    decision = PolicyGate(registry).evaluate(
        make_intent("compile_context", description="compile")
    )

    assert decision.blocked is True
    assert "no registered tool" in decision.reasons[0]
