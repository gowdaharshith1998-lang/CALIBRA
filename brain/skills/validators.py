"""Static validators for compiled skills and generated text."""

from __future__ import annotations

from dataclasses import dataclass

from .skill import Skill


@dataclass(frozen=True)
class ValidationResult:
    passed: bool
    validator: str
    reason: str


def validate_text_contains(text: str, required_terms: tuple[str, ...]) -> ValidationResult:
    lowered = (text or "").lower()
    missing = tuple(term for term in required_terms if term.lower() not in lowered)
    if missing:
        return ValidationResult(
            False, "validate_text_contains", f"missing terms: {', '.join(missing)}"
        )
    return ValidationResult(True, "validate_text_contains", "all required terms present")


def validate_no_exception_text(text: str) -> ValidationResult:
    lowered = (text or "").lower()
    for bad in ("traceback", "error", "exception"):
        if bad in lowered:
            return ValidationResult(False, "validate_no_exception_text", f"found {bad}")
    return ValidationResult(True, "validate_no_exception_text", "no exception markers found")


def validate_skill_has_steps(skill: Skill) -> ValidationResult:
    if not skill.procedure:
        return ValidationResult(False, "validate_skill_has_steps", "procedure is empty")
    return ValidationResult(True, "validate_skill_has_steps", "procedure exists")


def validate_skill_has_triggers(skill: Skill) -> ValidationResult:
    if not skill.triggers:
        return ValidationResult(False, "validate_skill_has_triggers", "no triggers")
    return ValidationResult(True, "validate_skill_has_triggers", "triggers exist")


def validate_generation_success(text: str) -> ValidationResult:
    required = ("Hello", "status: ok", "local_generation: ok", "passed")
    contains_required = all(term.lower() in (text or "").lower() for term in required)
    if not contains_required:
        return ValidationResult(
            False, "validate_generation_success", "missing required success phrases"
        )
    exception = validate_no_exception_text(text)
    if not exception.passed:
        return ValidationResult(False, "validate_generation_success", exception.reason)
    failed = "failed" in (text or "").lower()
    if failed:
        return ValidationResult(False, "validate_generation_success", "found failure marker")
    return ValidationResult(
        True, "validate_generation_success", "generation success signals present"
    )


__all__ = [
    "ValidationResult",
    "validate_generation_success",
    "validate_no_exception_text",
    "validate_skill_has_steps",
    "validate_skill_has_triggers",
    "validate_text_contains",
]
