"""Simple deterministic task classifier."""


def classify_task(goal: str) -> str:
    q = goal.lower()
    if any(token in q for token in ("reason", "analyze", "synthesize", "debug", "investigate")):
        return "reasoning"
    if any(token in q for token in ("code", "rewrite", "refactor", "implement")):
        return "coding"
    if any(token in q for token in ("verify", "grade", "judge", "critic", "reward")):
        return "verifier"
    if any(token in q for token in ("teach", "skill", "procedure", "learn")):
        return "teacher"
    return "fast"
