from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class LoopSignal:
    repeated_phrase: bool
    repeated_count: int


def detect(text: str, *, min_repetitions: int = 4, min_words: int = 5) -> LoopSignal:
    tokens = re.findall(r"[a-z0-9']+", (text or "").lower())
    if len(tokens) < min_words:
        return LoopSignal(False, 0)

    n = len(tokens)
    max_count = 0
    for size in range(min_words, min(20, n) + 1):
        for start in range(n - size + 1):
            phrase = tuple(tokens[start : start + size])
            count = 1
            for i in range(start + size, n - size + 1):
                if tuple(tokens[i : i + size]) == phrase:
                    count += 1
            max_count = max(max_count, count)
            if count >= min_repetitions:
                return LoopSignal(True, count)

    return LoopSignal(False, max_count)
