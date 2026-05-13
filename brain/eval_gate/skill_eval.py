"""Skill usage evaluator."""


def skill_improvement(before: float, after: float) -> float:
    return round(float(after - before), 2)
