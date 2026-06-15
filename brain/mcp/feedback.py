"""Phase 5.5 — explicit user feedback hook.

Users / agents call `feedback(belief_name, kind, scope, weight)` to mark a
belief as confirmed or contradicted. We bump n_confirmed / n_contradicted
on the underlying belief object by `weight`; reliability tracks via the
Phase 4c.1 Laplace formula already on each belief class.

Without this, reliability tracked only Bayesian surprise (Phase 4c.2). With
this, the brain learns from corrections.

Side effect: appends a JSONL line to ~/.calibra/feedback.log so the run is
auditable. We deliberately do NOT emit an internal event — that's part of
the Calibra/OMNIX integration plan (out of scope for 5.5).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from brain.mcp.tools import CalibraTools


_VALID_KINDS = ("confirm", "contradict")
_MAX_WEIGHT = 10.0


def record_feedback(
    tools: CalibraTools,
    belief_name: str,
    kind: str,
    scope: str = "project",
    weight: float = 1.0,
) -> dict:
    """Record explicit user feedback on a belief.

    Args:
        tools: the CalibraTools instance (for store access).
        belief_name: belief to update.
        kind: "confirm" or "contradict".
        scope: "project" or "global".
        weight: how many "confirmations" / "contradictions" to count.
            Capped at 10.0; values above raise ValueError so callers
            can't accidentally inflate reliability.

    Returns:
        dict with ok, belief, scope, kind, n_confirmed, n_contradicted,
        reliability — or {ok: False, error: ...} if the belief doesn't
        exist (returns ok=False rather than raising, to match existing
        forget() pattern).
    """
    if kind not in _VALID_KINDS:
        raise ValueError(f"feedback kind must be one of {_VALID_KINDS}, got {kind!r}")
    if weight <= 0:
        raise ValueError(f"feedback weight must be > 0, got {weight}")
    if weight > _MAX_WEIGHT:
        raise ValueError(
            f"feedback weight capped at {_MAX_WEIGHT}, got {weight} — "
            "use multiple calls if more reinforcement is genuinely intended"
        )

    from brain.mcp.persistence import Scope

    s = Scope(scope)
    net = tools.store.network(s)

    if belief_name not in net.network.beliefs:
        return {"ok": False, "error": f"no such belief in {s.value}: {belief_name}"}

    belief = net.network.beliefs[belief_name]
    # weight may be fractional in principle; n_confirmed is int. Quantise to
    # int via int(round(weight)). Test 5 expects weight=3.0 → +3.
    delta = int(round(weight))
    if delta < 1:
        delta = 1

    if kind == "confirm":
        belief.n_confirmed = int(getattr(belief, "n_confirmed", 0)) + delta
    else:
        belief.n_contradicted = int(getattr(belief, "n_contradicted", 0)) + delta

    # Persist immediately so feedback survives a crash.
    if s == Scope.GLOBAL:
        tools.store._save_global()
    else:
        tools.store._save_project()

    _append_log(belief_name, kind, scope, weight)

    return {
        "ok": True,
        "belief": belief_name,
        "scope": s.value,
        "kind": kind,
        "n_confirmed": int(belief.n_confirmed),
        "n_contradicted": int(belief.n_contradicted),
        "reliability": float(belief.reliability()) if hasattr(belief, "reliability") else None,
    }


def _append_log(belief_name: str, kind: str, scope: str, weight: float) -> None:
    """Best-effort audit log to ~/.calibra/feedback.log. Never raises."""
    try:
        log_dir = Path.home() / ".calibra"
        log_dir.mkdir(parents=True, exist_ok=True)
        with open(log_dir / "feedback.log", "a") as f:
            f.write(
                json.dumps(
                    {
                        "ts": time.time(),
                        "belief": belief_name,
                        "kind": kind,
                        "scope": scope,
                        "weight": weight,
                    }
                )
                + "\n"
            )
    except OSError:
        pass
