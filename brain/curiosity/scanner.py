"""Periodic curiosity scan selecting uncertain-but-recurrent beliefs."""

from __future__ import annotations

import os

from brain.core.calibration import calibrated_query
from brain.curiosity.eig import eig_for_uncertain_any
from brain.curiosity.question_generator import template_question


def maybe_scan_curiosity(
    tools,
    *,
    curiosity_store,
    confidence_max: float | None = None,
    update_min: int | None = None,
    top_rank: int = 10,
) -> int:
    if curiosity_store is None:
        return 0

    cfg_cap = os.environ.get("CALIBRA_CURIOSITY_DAILY_CAP")
    cap_default = int(cfg_cap) if cfg_cap is not None else 50
    thresh = float(
        confidence_max
        if confidence_max is not None
        else os.environ.get("CALIBRA_CURIOSITY_UNCERTAINTY", "0.62")
    )
    nu_min = int(
        update_min
        if update_min is not None
        else os.environ.get("CALIBRA_CURIOSITY_MIN_UPDATES", "3")
    )
    net = tools.store.project_brain
    queued = 0
    cand: list[tuple[str, float, str]] = []
    for name, belief in net.network.beliefs.items():
        try:
            if not hasattr(belief, "confidence") or not hasattr(belief, "n_updates"):
                continue
            nu = int(getattr(belief, "n_updates", 0))
            if nu <= nu_min:
                continue
            curious = (
                belief.is_uncertain(thresh)
                if hasattr(belief, "is_uncertain")
                else float(belief.confidence()) < thresh
            )
            if curious:
                eig, focus = eig_for_uncertain_any(belief)
                cand.append((name, eig + 1e-6, focus))
        except Exception:
            continue

    cand.sort(key=lambda x: (-x[1], x[0]))
    for name, eig, foc in cand[:top_rank]:
        qs = calibrated_query(net, name, None)
        if getattr(qs, "state", None) is not None:
            qt = qs.state.value
            if qt == "UNKNOWN" and eig < 0.04:
                continue
        ql = template_question(belief_id=name, top_category=str(foc or ""), eig=eig)
        curiosity_store.upsert_candidate(belief_id=name, question_text=ql, eig=float(eig))
        queued += 1
        if queued >= max(1, cap_default):
            break
    return queued
