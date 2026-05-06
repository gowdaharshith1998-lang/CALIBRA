"""Tests for ``brain.workspace``."""

import time
from dataclasses import FrozenInstanceError

import pytest

from brain.workspace import Workspace, WorkspaceState


def test_workspace_starts_empty():
    w = Workspace()
    s = w.read()
    assert s.current_focus_belief_id is None
    assert s.current_query is None
    assert s.current_uncertainty == 0.0


def test_workspace_read_returns_snapshot():
    w = Workspace()
    a = w.read()
    b = w.read()
    assert a == b


def test_workspace_write_partial_updates_merge():
    w = Workspace()
    w.write(current_query="why")
    s = w.read()
    assert s.current_query == "why"
    assert s.current_focus_belief_id is None


def test_workspace_write_advances_timestamp():
    w = Workspace()
    t0 = w.read().timestamp
    time.sleep(0.02)
    w.write(goal_id="g1")
    t1 = w.read().timestamp
    assert t1 >= t0


def test_workspace_clear_resets():
    w = Workspace()
    w.write(current_query="x")
    w.clear()
    assert w.read().current_query is None


def test_workspace_state_immutable():
    s = WorkspaceState(current_query="q")
    with pytest.raises(FrozenInstanceError):
        s.current_query = "z"  # type: ignore[misc]


def test_workspace_write_returns_new_state():
    w = Workspace()
    out = w.write(current_uncertainty=0.25)
    assert isinstance(out, WorkspaceState)
    assert out.current_uncertainty == pytest.approx(0.25)


def test_workspace_module_imports_cleanly():
    from brain.workspace import Workspace as W2

    assert W2 is Workspace
