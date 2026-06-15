"""Small local text encoder used when external embedding weights are unavailable."""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Iterable

import numpy as np

TOKEN_ALIASES = {
    "aged": "age",
    "ages": "age",
    "old": "age",
    "older": "age",
    "developer": "engineer",
    "developers": "engineer",
    "engineering": "engineer",
    "engineers": "engineer",
    "programmer": "engineer",
    "programmers": "engineer",
    "coding": "code",
    "coded": "code",
    "codes": "code",
    "tests": "test",
    "testing": "test",
    "tester": "test",
    "testers": "test",
    "tdd": "test",
    "unit": "test",
    "architecture": "architect",
    "architects": "architect",
    "architectural": "architect",
    "design": "architect",
    "security": "security",
    "secure": "security",
    "audit": "security",
    "auditor": "security",
    "vulnerabilities": "security",
    "vulnerability": "security",
}

STOP_WORDS = {
    "a",
    "an",
    "and",
    "are",
    "for",
    "how",
    "in",
    "is",
    "of",
    "or",
    "prop",
    "the",
    "to",
    "val",
    "what",
    "when",
    "who",
    "write",
}


class HashingTextEncoder:
    """Deterministic lexical encoder with the SentenceTransformer ``encode`` shape."""

    def __init__(self, dimensions: int = 384) -> None:
        self.dimensions = dimensions

    def encode(
        self,
        texts: Iterable[str],
        *,
        convert_to_numpy: bool = True,
        normalize_embeddings: bool = True,
    ):
        rows = [self._encode_one(text, normalize=normalize_embeddings) for text in texts]
        matrix = np.vstack(rows) if rows else np.zeros((0, self.dimensions), dtype=np.float32)
        if convert_to_numpy:
            return matrix
        return matrix.tolist()

    def _encode_one(self, text: str, *, normalize: bool) -> np.ndarray:
        vector = np.zeros(self.dimensions, dtype=np.float32)
        tokens = self._weighted_tokens(text)
        for token, weight in tokens:
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            index = int.from_bytes(digest[:4], "little") % self.dimensions
            vector[index] += weight
        if normalize:
            norm = float(np.linalg.norm(vector))
            if norm > 0:
                vector /= norm
        return vector

    @staticmethod
    def _weighted_tokens(text: str) -> list[tuple[str, float]]:
        raw = re.findall(r"[a-z0-9]+", text.lower().replace("_", " ").replace("-", " "))
        numeric_mode = any(token.isdigit() for token in raw)
        tokens: list[str] = []
        for token in raw:
            if numeric_mode and not token.isdigit():
                continue
            if len(token) <= 1 or token in STOP_WORDS:
                continue
            normalized = TOKEN_ALIASES.get(token, token)
            if normalized.endswith("s") and len(normalized) > 4:
                normalized = normalized[:-1]
            tokens.append(normalized)
        for left, right in zip(tokens, tokens[1:], strict=False):
            tokens.append(f"{left}_{right}")
        weighted = [(token, 1.0) for token in tokens]
        surface = "_".join(raw)
        if surface:
            weighted.append((f"surface_{surface}", 0.1))
        return weighted


def build_sentence_or_hashing_encoder(model_name: str):
    if os.getenv("HF_HUB_OFFLINE") == "1" or os.getenv("TRANSFORMERS_OFFLINE") == "1":
        return HashingTextEncoder()
    try:
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(model_name)
    except Exception:
        return HashingTextEncoder()
