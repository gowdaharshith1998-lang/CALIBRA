"""Optional verifier model fallback."""


def require_verifier(model_name: str | None = None) -> bool:
    return bool(model_name)


def pick_verifier_model(manager=None) -> str | None:
    if manager is None:
        return None
    if hasattr(manager, "get_active"):
        active = manager.get_active()
        if active is not None:
            return active.id
    return None
