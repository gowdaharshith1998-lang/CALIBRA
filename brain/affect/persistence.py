"""JSON persistence for ``AffectRegistry``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from brain.affect.registry import AffectRegistry, AffectTag


def save_registry(registry: AffectRegistry, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    data: dict[str, Any] = {
        bid: {"valence": tag.valence, "arousal": tag.arousal}
        for bid, tag in registry.all_tagged().items()
    }
    p.write_text(json.dumps(data, indent=2), encoding="utf-8")


def load_registry(path: str | Path) -> AffectRegistry:
    p = Path(path)
    raw = json.loads(p.read_text(encoding="utf-8"))
    reg = AffectRegistry()
    if not isinstance(raw, dict):
        raise ValueError("affect snapshot must be a JSON object")
    for bid, fields in raw.items():
        if not isinstance(fields, dict):
            continue
        reg.tag(bid, float(fields["valence"]), float(fields["arousal"]))
    return reg
