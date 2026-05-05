from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


CalibrationState = Literal["KNOW", "UNCERTAIN", "UNKNOWN"]
PredictionOutcome = Literal["confirmed", "contradicted", "pending"]


@dataclass(slots=True)
class MetaPredictionRecord:
    timestamp: float
    state: CalibrationState
    confidence: float
    outcome: PredictionOutcome = "pending"


@dataclass
class MetaBelief:
    """A belief about how reliable calibrations have been for a target belief."""

    target_belief_id: str
    track: list[MetaPredictionRecord] = field(default_factory=list)

    @property
    def n_resolved(self) -> int:
        return int(sum(1 for r in self.track if r.outcome in ("confirmed", "contradicted")))

    @property
    def reliability(self) -> float:
        """
        Fraction of resolved records where the outcome matches the prediction.

        A record is "correct" if:
          - state==KNOW and outcome==confirmed
          - state==UNKNOWN and outcome==contradicted
          - state==UNCERTAIN and outcome is confirmed OR contradicted (we abstained and reality proved decisive)
        """

        resolved = [r for r in self.track if r.outcome in ("confirmed", "contradicted")]
        if not resolved:
            return 0.0

        correct = 0
        for r in resolved:
            if r.state == "KNOW" and r.outcome == "confirmed":
                correct += 1
            elif r.state == "UNKNOWN" and r.outcome == "contradicted":
                correct += 1
            elif r.state == "UNCERTAIN" and r.outcome in ("confirmed", "contradicted"):
                correct += 1
        return float(correct) / float(len(resolved))

    def append(self, record: MetaPredictionRecord) -> None:
        self.track.append(record)
