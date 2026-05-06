"""In-memory registry for (valence, arousal) tags per belief."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class AffectTag:
    """Valence in [-1, 1], arousal in [0, 1]."""

    valence: float
    arousal: float

    def __post_init__(self) -> None:
        if not -1.0 <= self.valence <= 1.0:
            raise ValueError(f"valence out of range: {self.valence}")
        if not 0.0 <= self.arousal <= 1.0:
            raise ValueError(f"arousal out of range: {self.arousal}")


class AffectRegistry:
    """Parallel storage of (valence, arousal) per belief_id."""

    def __init__(self) -> None:
        self._tags: dict[str, AffectTag] = {}

    def tag(self, belief_id: str, valence: float, arousal: float) -> None:
        self._tags[belief_id] = AffectTag(valence, arousal)

    def get(self, belief_id: str) -> AffectTag:
        return self._tags.get(belief_id, AffectTag(0.0, 0.0))

    def has_tag(self, belief_id: str) -> bool:
        return belief_id in self._tags

    def remove(self, belief_id: str) -> None:
        self._tags.pop(belief_id, None)

    def all_tagged(self) -> dict[str, AffectTag]:
        return dict(self._tags)

    def by_arousal_descending(self) -> list[tuple[str, AffectTag]]:
        return sorted(self._tags.items(), key=lambda x: -x[1].arousal)

    def by_valence_magnitude(self) -> list[tuple[str, AffectTag]]:
        return sorted(self._tags.items(), key=lambda x: -abs(x[1].valence))
