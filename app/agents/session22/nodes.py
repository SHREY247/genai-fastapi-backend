"""
Session 22 — Node Functions
============================
Each node is a pure function: state in → partial state update out.

Key teaching points:
    1. Nodes do NOT modify state in-place. They return a dict of updates.
    2. LangGraph merges the returned dict into the current state.
    3. For audit_log (which uses the append-reducer), returning
       {'audit_log': ['entry']} appends to the existing list.
    4. Nodes are deterministic — no LLM calls, no external APIs.
       This makes demos reproducible in the classroom.
    5. Each node updates current_step so you can always see where
       the workflow is at any point in time.

Business logic:
    classify_case  → determines category from message keywords
    check_policy   → retrieves policy guidance based on category
    assess_risk    → determines risk level and whether human review is needed
    draft_response → generates a response using all accumulated context
    finalize_case  → seals the case with final_response and status
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any


# ---------------------------------------------------------------------------
# Keyword sets for classification and risk assessment
# ---------------------------------------------------------------------------

_BILLING_KEYWORDS = {"refund", "charged", "payment", "billing", "invoice", "overcharged"}
_LEGAL_KEYWORDS = {"legal", "complaint", "report", "sue", "lawyer", "attorney"}
_HIGH_RISK_PHRASES = {
    "charged twice", "duplicate charge", "legal complaint",
    "file a complaint", "take legal", "report you",
}


# ---------------------------------------------------------------------------
# Node: classify_case
# ---------------------------------------------------------------------------

def classify_case(state: dict[str, Any]) -> dict[str, Any]:
    """
    Classify the customer message into a support category.

    Rules (intentionally simple for classroom clarity):
    - Keywords in _LEGAL_KEYWORDS → escalation/legal
    - Keywords in _BILLING_KEYWORDS → billing/refund
    - Otherwise → general_support
    """
    message = state["customer_message"].lower()
    now = datetime.now(timezone.utc).isoformat()

    # Check legal keywords first (higher priority)
    if any(kw in message for kw in _LEGAL_KEYWORDS):
        category = "escalation/legal"
    elif any(kw in message for kw in _BILLING_KEYWORDS):
        category = "billing/refund"
    else:
        category = "general_support"

    return {
        "category": category,
        "current_step": "classify_case",
        "audit_log": [f"[{now}] classify_case → category: {category}"],
    }


# ---------------------------------------------------------------------------
# Node: check_policy
# ---------------------------------------------------------------------------

_POLICY_MAP = {
    "billing/refund": (
        "Refund/billing policy requires verification before commitment. "
        "Agent must confirm order details and payment records before "
        "promising any refund or adjustment."
    ),
    "escalation/legal": (
        "Legal or complaint-related messages require human review. "
        "Do not make commitments, admissions of fault, or legal "
        "statements without supervisor approval."
    ),
    "general_support": (
        "General support can be handled automatically. "
        "Provide helpful, accurate information and resolve "
        "the customer's question directly."
    ),
}


def check_policy(state: dict[str, Any]) -> dict[str, Any]:
    """
    Retrieve the applicable policy based on the classified category.

    Teaching point: in production, this might query a policy database
    or a RAG pipeline. Here we use a deterministic lookup.
    """
    category = state.get("category", "general_support")
    policy = _POLICY_MAP.get(category, _POLICY_MAP["general_support"])
    now = datetime.now(timezone.utc).isoformat()

    return {
        "policy_decision": policy,
        "current_step": "check_policy",
        "audit_log": [f"[{now}] check_policy → policy retrieved for {category}"],
    }


# ---------------------------------------------------------------------------
# Node: assess_risk
# ---------------------------------------------------------------------------

def assess_risk(state: dict[str, Any]) -> dict[str, Any]:
    """
    Determine risk level and whether the case requires human review.

    High risk if:
    - Category is escalation/legal
    - Message contains high-risk phrases (legal threats, duplicate charges)

    Everything else is low risk.
    """
    message = state["customer_message"].lower()
    category = state.get("category", "general_support")
    now = datetime.now(timezone.utc).isoformat()

    is_high_risk = (
        category == "escalation/legal"
        or any(phrase in message for phrase in _HIGH_RISK_PHRASES)
    )

    risk_level = "high" if is_high_risk else "low"
    requires_human = is_high_risk

    # Set status and interrupted_at so the interrupt demo visibly shows
    # 'waiting_for_human' in the paused state snapshot.
    if is_high_risk:
        status = "waiting_for_human"
        interrupted_at = "human_review"
    else:
        status = "running"
        interrupted_at = None

    return {
        "risk_level": risk_level,
        "requires_human_review": requires_human,
        "status": status,
        "interrupted_at": interrupted_at,
        "current_step": "assess_risk",
        "audit_log": [
            f"[{now}] assess_risk → risk: {risk_level}, "
            f"human_review_required: {requires_human}"
        ],
    }


# ---------------------------------------------------------------------------
# Node: draft_response
# ---------------------------------------------------------------------------

def draft_response(state: dict[str, Any]) -> dict[str, Any]:
    """
    Generate a draft customer response using accumulated context.

    If the case is high-risk AND human_feedback exists, the response
    incorporates the human's direction. This is the key teaching point:
    the same node produces different output depending on whether the
    workflow was interrupted and resumed with feedback.
    """
    category = state.get("category", "general_support")
    policy = state.get("policy_decision", "")
    risk_level = state.get("risk_level", "low")
    human_feedback = state.get("human_feedback")
    message = state["customer_message"]
    now = datetime.now(timezone.utc).isoformat()

    if risk_level == "high" and human_feedback:
        # Human-guided response for high-risk cases
        draft = (
            f"Dear Customer,\n\n"
            f"Thank you for reaching out regarding your concern. "
            f"We take matters like this very seriously.\n\n"
            f"Based on our review: {human_feedback}\n\n"
            f"We are committed to resolving this promptly. A dedicated "
            f"team member will follow up with you within 24 hours.\n\n"
            f"Sincerely,\nCustomer Support Team"
        )
    elif risk_level == "high":
        # High-risk but no feedback yet (shouldn't happen in normal flow,
        # but defensive coding for robustness)
        draft = (
            f"Dear Customer,\n\n"
            f"Thank you for contacting us. Your case has been flagged "
            f"for priority review. A supervisor will review your concern "
            f"and respond within 24 hours.\n\n"
            f"Sincerely,\nCustomer Support Team"
        )
    elif category == "billing/refund":
        draft = (
            f"Dear Customer,\n\n"
            f"Thank you for reaching out about your billing concern. "
            f"We've reviewed your account and can confirm your request "
            f"is being processed.\n\n"
            f"Per our policy: {policy}\n\n"
            f"You should see the resolution reflected in your account "
            f"within 3-5 business days.\n\n"
            f"Best regards,\nCustomer Support Team"
        )
    else:
        draft = (
            f"Dear Customer,\n\n"
            f"Thank you for contacting us. We're happy to help!\n\n"
            f"Regarding your inquiry, we've looked into this and "
            f"can assist you directly. {policy}\n\n"
            f"Please let us know if you have any further questions.\n\n"
            f"Best regards,\nCustomer Support Team"
        )

    return {
        "draft_response": draft,
        "current_step": "draft_response",
        "audit_log": [
            f"[{now}] draft_response → response drafted "
            f"(risk={risk_level}, has_feedback={human_feedback is not None})"
        ],
    }


# ---------------------------------------------------------------------------
# Node: finalize_case
# ---------------------------------------------------------------------------

def finalize_case(state: dict[str, Any]) -> dict[str, Any]:
    """
    Seal the case: copy draft to final, mark status as completed.

    Teaching point: finalize_case is the terminal business node.
    After this, the graph reaches END. The audit trail should show
    the complete lifecycle from start to finish.
    """
    now = datetime.now(timezone.utc).isoformat()

    return {
        "final_response": state.get("draft_response", ""),
        "status": "completed",
        "current_step": "finalize_case",
        "audit_log": [
            f"[{now}] finalize_case → case completed, final response sealed"
        ],
    }
