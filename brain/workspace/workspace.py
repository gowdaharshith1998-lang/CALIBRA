"""Singleton-style workspace per logical network object."""

from __future__ import annotations

import time
import weakref
from typing import Any

from brain.workspace.state import WorkspaceState


class Workspace:
    """Broadcast bus for current cognitive focus (one instance per network)."""

    _by_network: weakref.WeakKeyDictionary[Any, Workspace] = weakref.WeakKeyDictionary()

    def __init__(self) -> None:
        self._state = WorkspaceState()

    @classmethod
    def get(cls, network: Any) -> Workspace:
        inst = cls._by_network.get(network)
        if inst is None:
            inst = cls()
            cls._by_network[network] = inst
        return inst

    def read(self) -> WorkspaceState:
        return self._state

    def write(self, **updates: Any) -> WorkspaceState:
        current = self._state
        new_fields = {
            "current_focus_belief_id": updates.get(
                "current_focus_belief_id", current.current_focus_belief_id
            ),
            "current_query": updates.get("current_query", current.current_query),
            "current_uncertainty": updates.get(
                "current_uncertainty", current.current_uncertainty
            ),
            "goal_id": updates.get("goal_id", current.goal_id),
            "timestamp": time.time(),
        }
        self._state = WorkspaceState(**new_fields)
        return self._state

    def clear(self) -> None:
        self._state = WorkspaceState()
