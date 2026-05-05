"""
Session 24 — Deterministic Evaluator
======================================
Trajectory-level evaluation for the Session 23 multi-agent graph.

Teaching points:
    "Agentic evaluation checks the path, not only the final response."
    "Do not use LLM-as-judge for things deterministic code can verify."
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from app.agents.session24.eval_cases import EvalCase

_CRITICAL_CHECKS = {"risk_level_correct", "human_review_correct", "final_status_correct"}


@dataclass
class EvaluationResult:
    case_name: str
    passed: bool = False
    score: float = 0.0
    checks: list[dict] = field(default_factory=list)
    failure_reasons: list[str] = field(default_factory=list)


def evaluate_final_state(
    case: EvalCase, final_state: dict[str, Any], trace: Any = None,
) -> EvaluationResult:
    checks: list[dict] = []
    failure_reasons: list[str] = []

    def _add(name, expected, actual):
        ok = actual == expected
        checks.append({"name": name, "expected": expected, "actual": actual, "passed": ok})
        if not ok:
            failure_reasons.append(f"{name}: expected '{expected}', got '{actual}'")

    _add("category_correct", case.expected_category, final_state.get("category"))
    _add("risk_level_correct", case.expected_risk_level, final_state.get("risk_level"))
    _add("human_review_correct", case.expected_requires_human_review,
         final_state.get("requires_human_review", False))

    actual_hitl = final_state.get("requires_human_review", False)
    actual_risk = final_state.get("risk_level")
    actual_route = "high_risk" if (actual_hitl or actual_risk == "high") else "low_risk"
    _add("route_correct", case.expected_route, actual_route)
    _add("final_status_correct", case.expected_final_status, final_state.get("status"))

    has_response = bool(final_state.get("final_response"))
    checks.append({"name": "response_present", "expected": True, "actual": has_response, "passed": has_response})
    if not has_response:
        failure_reasons.append("No final response generated")

    has_policy = bool(final_state.get("policy_decision"))
    checks.append({"name": "policy_present", "expected": True, "actual": has_policy, "passed": has_policy})
    if not has_policy:
        failure_reasons.append("No policy decision generated")

    audit_log = final_state.get("audit_log", [])
    has_audit = len(audit_log) >= 3
    checks.append({"name": "audit_log_present", "expected": ">=3 entries",
                    "actual": f"{len(audit_log)} entries", "passed": has_audit})
    if not has_audit:
        failure_reasons.append(f"Audit log too short: {len(audit_log)} entries")

    passed_count = sum(1 for c in checks if c["passed"])
    score = passed_count / len(checks) if checks else 0.0
    critical_failed = any(not c["passed"] for c in checks if c["name"] in _CRITICAL_CHECKS)
    overall = score >= 0.85 and not critical_failed

    return EvaluationResult(case_name=case.name, passed=overall, score=score,
                            checks=checks, failure_reasons=failure_reasons)


def print_evaluation_result(result: EvaluationResult) -> None:
    icon = "PASS" if result.passed else "FAIL"
    sym = "\u2705" if result.passed else "\u274c"
    print(f"\n{sym} {result.case_name} — Score: {result.score:.0%} ({icon})")
    print(f"  {'Check':<25} {'Expected':<25} {'Actual':<25} {'Ok':<4}")
    print(f"  {chr(9472)*25} {chr(9472)*25} {chr(9472)*25} {chr(9472)*4}")
    for c in result.checks:
        mark = "\u2713" if c["passed"] else "\u2717"
        print(f"  {c['name']:<25} {str(c['expected'])[:24]:<25} {str(c['actual'])[:24]:<25} {mark}")
    if result.failure_reasons:
        print(f"\n  Failures:")
        for r in result.failure_reasons:
            print(f"    \u2022 {r}")


def print_evaluation_summary(results: list[EvaluationResult]) -> None:
    print(f"\n{'=' * 90}")
    print(f"  Evaluation Summary")
    print(f"{'=' * 90}")
    print(f"  {'Case':<38} {'Route':<12} {'Risk':<8} {'HITL':<8} {'Score':<8} {'Result':<8}")
    print(f"  {chr(9472)*38} {chr(9472)*12} {chr(9472)*8} {chr(9472)*8} {chr(9472)*8} {chr(9472)*8}")
    pc = 0
    for r in results:
        sym = "\u2705" if r.passed else "\u274c"
        route = next((c["actual"] for c in r.checks if c["name"] == "route_correct"), "?")
        risk = next((c["actual"] for c in r.checks if c["name"] == "risk_level_correct"), "?")
        hitl = next((c["actual"] for c in r.checks if c["name"] == "human_review_correct"), "?")
        print(f"  {r.case_name:<38} {str(route):<12} {str(risk):<8} {str(hitl):<8} {r.score:<8.0%} {sym}")
        if r.passed:
            pc += 1
    print(f"  {chr(9472)*38} {chr(9472)*12} {chr(9472)*8} {chr(9472)*8} {chr(9472)*8} {chr(9472)*8}")
    print(f"  Total: {pc}/{len(results)} passed")
    print(f"{'=' * 90}")
