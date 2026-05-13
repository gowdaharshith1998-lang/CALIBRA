"""Hallucination risk heuristic."""


def hallucination_rate(answer: str) -> float:
    low = (answer or "").lower()
    if "unknown" in low:
        return 0.0
    if "hallucinated" in low or "fabricat" in low or "made up" in low:
        return 0.9
    if "i don't know" in low or "not enough" in low:
        return 0.2
    return 0.35
