"""Modern continuous Hopfield pattern completion — iterative softmax dynamics."""

from __future__ import annotations

import math
import os
import random
from dataclasses import dataclass

import numpy as np

from brain.llm.belief_retrieval import BeliefRetriever


def _sfmax(v: np.ndarray) -> np.ndarray:
    vmax = float(np.max(v))
    e = np.exp(v - vmax)
    return e / (float(np.sum(e)) + 1e-12)


@dataclass
class HopBeliefMatch:
    name: str
    stability: float
    cosine_to_state: float


class HopfieldRecaller:
    """xi ← Φᵀ softmax(β Φ xi), Φ rows L2‑normalized (sentence-transformers)."""

    def __init__(self, Phi: np.ndarray, names: list[str], beta: float = 8.0) -> None:
        self.Phi = np.asarray(Phi, dtype=np.float32)
        self.names = list(names)
        self.beta = float(beta)

    def step(self, xi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        xi = np.asarray(xi, dtype=np.float32).reshape(-1)
        logits = self.Phi @ xi
        w = _sfmax(self.beta * logits).astype(np.float32)
        xi_next = self.Phi.T @ w
        xi_next /= float(np.linalg.norm(xi_next)) + 1e-12
        return xi_next.astype(np.float32), w

    def energy(self, xi: np.ndarray) -> float:
        logits = self.Phi @ np.asarray(xi, dtype=np.float32).reshape(-1)
        if logits.size == 0:
            return 0.0
        bx = self.beta * logits
        lg = float(np.max(bx))
        lse = lg + math.log(float(np.sum(np.exp(bx - lg)) + 1e-12))
        return float(-lse)

    def recall(
        self,
        xi0: np.ndarray,
        *,
        max_iterations: int = 5,
    ) -> tuple[np.ndarray, np.ndarray, list[float]]:
        traj: list[float] = []
        xi = np.asarray(xi0, dtype=np.float32).reshape(-1).copy()
        if self.Phi.size == 0:
            return xi, np.zeros(0, dtype=np.float32), traj
        w = np.zeros(len(self.names), dtype=np.float32)
        for _ in range(max_iterations):
            traj.append(self.energy(xi))
            xi2, w2 = self.step(xi)
            if float(np.linalg.norm(xi2 - xi)) < 1e-4:
                xi, w = xi2, w2
                traj.append(self.energy(xi))
                return xi, w, traj
            xi, w = xi2, w2
        traj.append(self.energy(xi))
        return xi, w, traj

    def top_matches_from_weights(
        self, w: np.ndarray, xi_f: np.ndarray, top_k: int = 5
    ) -> list[HopBeliefMatch]:
        xf = np.asarray(xi_f, dtype=np.float32).reshape(-1)
        wf = np.asarray(w, dtype=np.float32).reshape(-1)
        if wf.size == 0:
            return []
        order = np.argsort(-wf)
        out: list[HopBeliefMatch] = []
        for idx in order[:top_k]:
            i = int(idx)
            stab = float(wf[i])
            if stab < 1e-8:
                continue
            phi = self.Phi[i].reshape(-1)
            cc = float(np.dot(phi, xf) / (np.linalg.norm(phi) * np.linalg.norm(xf) + 1e-12))
            out.append(HopBeliefMatch(self.names[i], stab, cc))
        return out


def hopfield_recall(
    tools: object, *, query: str, beta: float = 8.0, scope: str = "project"
) -> dict:
    from brain.mcp.persistence import Scope as ScopeEnum

    hnet = tools.store.network(ScopeEnum(scope))
    retr = BeliefRetriever(hnet)
    retr.refresh()
    Phi_raw = retr._embeddings
    names = list(retr._belief_names or [])
    if Phi_raw is None or len(names) == 0:
        return {"ok": True, "scope": scope, "query": query, "matches": [], "hopfield_beta": beta}

    Phi32 = Phi_raw.astype(np.float32)
    nmax = int(os.environ.get("CALIBRA_HOPFIELD_MAX_N", "10000"))
    if len(names) > nmax:
        picks = sorted(random.sample(range(len(names)), nmax))
        Phi32 = Phi32[picks]
        names = [names[i] for i in picks]

    retr._load_encoder()
    xi0 = (
        retr._encoder.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        .astype(np.float32)
        .reshape(-1)
    )

    hf = HopfieldRecaller(Phi32, names, beta=beta)
    xf, wf, traj = hf.recall(xi0, max_iterations=5)
    ms = hf.top_matches_from_weights(wf, xf, top_k=5)
    payload = [
        {"belief": m.name, "stability": m.stability, "cosine": m.cosine_to_state} for m in ms
    ]
    return {
        "ok": True,
        "scope": scope,
        "query": query,
        "hopfield_beta": beta,
        "energy_trajectory": traj,
        "matches": payload,
    }
