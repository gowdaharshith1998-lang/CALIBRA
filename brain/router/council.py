"""Consensus utilities for routing decisions."""


def pick_role(votes: tuple[str, ...]) -> str:
    if not votes:
        return "fast"
    # deterministic majority
    scores = {}
    for role in votes:
        scores[role] = scores.get(role, 0) + 1
    return sorted(scores.items(), key=lambda item: (item[1], item[0]))[-1][0]
