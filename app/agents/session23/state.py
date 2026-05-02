"""
Session 23 — Multi-Agent State Definition
==========================================
Shared state is the contract between agents.

Every specialist agent reads from and writes to this state.
The state contains structured outputs from each worker, not just
conversation text. This is the key difference from chatbot-style
multi-agent systems.

Key upgrade from Session 22:
    Session 22: SupportWorkflowState — generic workflow fields
    Session 23: SupportMultiAgentState — adds supervisor_decision,
                required_workers, worker_outputs, and retrieved_context
                to make the multi-agent coordination explicit.

worker_outputs is a dict[str, Any] where each specialist writes its
structured output under its own key. This makes every agent's
contribution inspectable in the audit trail.
"""

from __future__ import annotations

import operator
from datetime import datetime, timezone
from typing import Annotated, Any, Optional, TypedDict


# ---------------------------------------------------------------------------
# State schema — the contract between all agents
# ---------------------------------------------------------------------------

class SupportMultiAgentState(TypedDict, total=False):
    """
    Typed state for the multi-agent customer support workflow.

    Every agent reads from this state and returns partial updates.
    LangGraph merges updates automatically.

    Fields with Annotated[..., operator.add] use the append-reducer:
    returning {'audit_log': ['entry']} appends rather than overwrites.
    """
    # --- Identity ---
    case_id: str
    thread_id: str

    # --- Input ---
    customer_message: str

    # --- Supervisor (set by supervisor_agent) ---
    supervisor_decision: Optional[str]
    required_workers: list[str]
    category: Optional[str]

    # --- Retrieval (set by retrieval_agent) ---
    retrieved_context: Optional[str]

    # --- Policy (set by policy_agent) ---
    policy_decision: Optional[str]

    # --- Risk (set by risk_evaluator_agent) ---
    risk_level: Optional[str]
    requires_human_review: bool

    # --- Human review (set during resume after interrupt) ---
    human_feedback: Optional[str]

    # --- Response (set by response_agent and finalizer_node) ---
    draft_response: Optional[str]
    final_response: Optional[str]

    # --- Structured worker outputs (each agent writes under its key) ---
    worker_outputs: dict[str, Any]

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
) -> SupportMultiAgentState:
    """
    Build a valid initial state for the multi-agent support workflow.

    This is the starting snapshot before any agent executes.
    """
    now = datetime.now(timezone.utc).isoformat()
    return SupportMultiAgentState(
        case_id=case_id,
        thread_id=thread_id,
        customer_message=customer_message,
        supervisor_decision=None,
        required_workers=[],
        category=None,
        retrieved_context=None,
        policy_decision=None,
        risk_level=None,
        requires_human_review=False,
        human_feedback=None,
        draft_response=None,
        final_response=None,
        worker_outputs={},
        current_step="created",
        status="created",
        interrupted_at=None,
        audit_log=[f"[{now}] Multi-agent workflow started for case {case_id}"],
    )
