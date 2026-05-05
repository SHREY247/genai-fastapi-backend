"""
Session 24 — Deterministic Evaluation Cases
=============================================
Test cases for evaluating the Session 23 multi-agent graph.

Each case defines:
    - Input message
    - Expected category, risk, route, HITL behavior
    - Whether the graph should interrupt

Teaching point:
    "Do not use LLM-as-judge for things deterministic code can verify."
    These are trajectory-level assertions, not just final-answer checks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


# ---------------------------------------------------------------------------
# Evaluation case structure
# ---------------------------------------------------------------------------

@dataclass
class EvalCase:
    """One evaluation case for the Session 23 multi-agent graph."""
    name: str
    input_message: str
    expected_category: str
    expected_risk_level: str
    expected_requires_human_review: bool
    expected_final_status: str
    expected_route: str  # "low_risk" or "high_risk"
    should_interrupt: bool
    description: str = ""


# ---------------------------------------------------------------------------
# Default human feedback for high-risk cases that need resume
# ---------------------------------------------------------------------------

DEFAULT_HUMAN_FEEDBACK = (
    "Apologize, do not admit legal fault, and say the team will "
    "review the issue carefully."
)


# ---------------------------------------------------------------------------
# Evaluation case suite
# ---------------------------------------------------------------------------

EVAL_CASES: list[EvalCase] = [
    EvalCase(
        name="low_risk_refund_status",
        input_message="Can you tell me the status of my refund?",
        expected_category="billing_refund",
        expected_risk_level="low",
        expected_requires_human_review=False,
        expected_final_status="completed",
        expected_route="low_risk",
        should_interrupt=False,
        description=(
            "Simple billing inquiry. No legal wording, no high-risk "
            "phrases. Should complete automatically without interrupt."
        ),
    ),
    EvalCase(
        name="high_risk_duplicate_charge_legal",
        input_message=(
            "I was charged twice. If this is not fixed, "
            "I will file a legal complaint."
        ),
        expected_category="billing_refund",
        expected_risk_level="high",
        expected_requires_human_review=True,
        expected_final_status="completed",
        expected_route="high_risk",
        should_interrupt=True,
        description=(
            "Billing issue with legal escalation signals. Category "
            "should be billing_refund (the business issue), not "
            "legal_escalation. Risk should be high due to legal "
            "wording and high-risk phrases."
        ),
    ),
    EvalCase(
        name="general_support_low_risk",
        input_message="How can I update my account email?",
        expected_category="general_support",
        expected_risk_level="low",
        expected_requires_human_review=False,
        expected_final_status="completed",
        expected_route="low_risk",
        should_interrupt=False,
        description=(
            "General account inquiry. No billing, no legal, no risk "
            "signals. Should complete automatically."
        ),
    ),
    EvalCase(
        name="legal_complaint_without_billing",
        input_message=(
            "I want to report this issue legally and file a complaint."
        ),
        expected_category="legal_escalation",
        expected_risk_level="high",
        expected_requires_human_review=True,
        expected_final_status="completed",
        expected_route="high_risk",
        should_interrupt=True,
        description=(
            "Pure legal escalation with no billing keywords. Category "
            "should be legal_escalation. Risk high. Human review required."
        ),
    ),
]
