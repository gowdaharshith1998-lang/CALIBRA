"""Phase 44 defensive security pack checks."""

from __future__ import annotations

from brain.security_defense import (
    SecurityReport,
    build_security_skills,
    scan_code,
)
from brain.security_defense.dependency_risk import dependency_risk_score
from brain.security_defense.patch_recommender import recommend


def test_code_scanner_detects_risky_patterns():
    findings = scan_code("value = eval(user_input)")
    assert "eval(" in findings


def test_dependency_risk_is_informative():
    assert dependency_risk_score("requests") == 0.2


def test_patch_recommender_targets_findings():
    recs = recommend(("eval(", "subprocess"))
    assert recs == ("Remove or gate use of eval(", "Remove or gate use of subprocess")


def test_security_report_and_skill_pack_present():
    report = SecurityReport(file="src.py", findings=("pattern",), recommendations=("fix",))
    assert report.file == "src.py"

    skills = build_security_skills()
    assert skills
    assert any(item.name == "identify_risky_code" for item in skills)
