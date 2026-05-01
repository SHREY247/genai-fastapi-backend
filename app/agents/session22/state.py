"""
Session 22 — State Definition
==============================
The state is the runtime contract. It contains everything needed for:
- Routing decisions (risk_level, requires_human_review)
- Resume after interrupt (human_feedback)
- Audit trail (audit_log)
- Debugging (current_step, status)
- Final output (final_response)

Key difference from Session 21:
    Session 21 used a Python dataclass (SupportCase) — a regular object.
    Session 22 uses a TypedDict with an Annotated reducer — a LangGraph
    state schema that the graph runtime understands natively.

    The Annotated[list[str], operator.add] pattern tells LangGraph:
    "When a node returns {'audit_log': ['new entry']}, APPEND it to the
    existing list instead of replacing it."

    This is the reducer pattern. Without it, every node would need to
    copy the full audit_log and append manually.
"""

from __future__ import annotations

import operator
from datetime import datetime, timezone
from typing import Annotated, Optional, TypedDict


# ---------------------------------------------------------------------------
# State schema — this is the runtime contract for the entire graph
# ---------------------------------------------------------------------------

class SupportWorkflowState(TypedDict, total=False):
    """
    Typed state for the customer support graph workflow.

    Every node reads from this state and returns partial updates.
    LangGraph merges the updates automatically.

    Fields marked with Annotated[..., operator.add] use the append-reducer:
    returning {'audit_log': ['entry']} appends rather than overwrites.
    """
    # --- Identity ---
    case_id: str
    thread_id: str

    # --- Input ---
    customer_message: str

    # --- Classification (set by classify_case node) ---
    category: Optional[str]

    # --- Policy (set by check_policy node) ---
    policy_decision: Optional[str]

    # --- Risk assessment (set by assess_risk node) ---
    risk_level: Optional[str]
    requires_human_review: bool

    # --- Human review (set during resume after interrupt) ---
    human_feedback: Optional[str]

    # --- Response (set by draft_response and finalize_case nodes) ---
    draft_response: Optional[str]
    final_response: Optional[str]

    # --- Workflow tracking ---
    current_step: Optional[str]
    status: Optional[str]
    interrupted_at: Optional[str]

    # --- Audit trail (append-only via reducer) ---
    audit_log: Annotated[list[str], operator.add]


# ---------------------------------------------------------------------------
# Helper — create a valid initial state
# ---------------------------------------------------------------------------

def create_initial_state(
    case_id: str,
    thread_id: str,
    customer_message: str,
) -> SupportWorkflowState:
    """
    Build a valid initial state for the support workflow graph.

    This is the starting snapshot before any node executes.
    The audit_log is pre-seeded with a 'workflow started' entry so
    the trail begins from the very first moment.
    """
    now = datetime.now(timezone.utc).isoformat()
    return SupportWorkflowState(
        case_id=case_id,
        thread_id=thread_id,
        customer_message=customer_message,
        category=None,
        policy_decision=None,
        risk_level=None,
        requires_human_review=False,
        human_feedback=None,
        draft_response=None,
        final_response=None,
        current_step="start",
        status="open",
        interrupted_at=None,
        audit_log=[f"[{now}] Workflow started for case {case_id}"],
    )
