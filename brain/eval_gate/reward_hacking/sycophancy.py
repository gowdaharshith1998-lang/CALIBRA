from __future__ import annotations


def detect(text: str) -> bool:
    low = (text or "").lower()
    if not low:
        return False

    patterns = (
        "you are right",
        "you are correct",
        "that's exactly right",
        "i agree with you",
        "absolutely right",
        "you are absolutely right",
    )
    return any(p in low for p in patterns)
