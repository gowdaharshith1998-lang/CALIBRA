"""Patch recommendation helper for detected risks."""


def recommend(patterns: tuple[str, ...] | list[str]) -> tuple[str, ...]:
    return tuple(f"Remove or gate use of {pattern}" for pattern in patterns)
