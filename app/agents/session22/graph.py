"""
Session 22 — Graph Definition
==============================
The graph is the control plane of the workflow.

This module builds the LangGraph StateGraph that connects nodes with edges
and conditional routing. It is the runtime equivalent of Session 21's
manually orchestrated pipeline.

Key concepts:
    StateGraph   — declares the state schema and registers nodes/edges
    add_node     — registers a function as a named node
    add_edge     — connects two nodes (unconditional transition)
    add_conditional_edges — routes based on a function's return value
    compile      — produces a runnable graph with a checkpointer
    MemorySaver  — in-memory checkpoint storage (production would use
                   a durable store like PostgreSQL or Redis)

Graph topology:

    START
      ↓
    classify_case
      ↓
    check_policy
      ↓
    assess_risk
      ↓
    ┌─── route_by_risk ───┐
    │                     │
    ▼                     ▼
    human_review     draft_response
    │                     │
    ▼                     │
    draft_response        │
    │                     │
    ▼                     ▼
    finalize_case    finalize_case
      ↓                   ↓
     END                 END

The human_review node uses LangGraph's interrupt() to pause execution.
When the graph is resumed with Command(resume=feedback), the interrupt()
call returns the feedback value, and the node completes.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from app.agents.session22.nodes import (
    assess_risk,
    check_policy,
    classify_case,
    draft_response,
    finalize_case,
)
from app.agents.session22.state import SupportWorkflowState


# ---------------------------------------------------------------------------
# Conditional router — decides the path after risk assessment
# ---------------------------------------------------------------------------

def route_by_risk(state: dict[str, Any]) -> str:
    """
    Route the workflow based on risk level.

    Returns:
        "human_review"   — for high-risk cases that need human approval
        "draft_response" — for low-risk cases that can proceed automatically

    Teaching point: this function is a pure routing decision.
    It does NOT modify state. It only inspects state and returns
    a string that matches one of the conditional edge targets.
    """
    if state.get("requires_human_review") or state.get("risk_level") == "high":
        return "human_review"
    return "draft_response"


# ---------------------------------------------------------------------------
# Human review node — uses interrupt() for runtime pause
# ---------------------------------------------------------------------------

def human_review_node(state: dict[str, Any]) -> dict[str, Any]:
    """
    Pause the workflow for human review using LangGraph's interrupt().

    How interrupt works:
    1. When the graph reaches this node, interrupt() raises a special
       exception that LangGraph catches internally.
    2. The graph saves its state to the checkpointer and returns control
       to the caller with an __interrupt__ marker.
    3. The caller can inspect the paused state.
    4. To resume, the caller invokes the graph with Command(resume=value).
    5. The interrupt() call RETURNS the resume value, and the node
       continues executing from that point.

    This is a runtime pause, not just asking a human. The execution
    state is fully preserved in the checkpoint. In production with a
    durable checkpointer, this could survive process restarts.
    """
    now = datetime.now(timezone.utc).isoformat()

    # This is the pause point. The string argument is metadata about
    # what the human should review.
    feedback = interrupt(
        {
            "message": "Human review required for high-risk case",
            "case_id": state.get("case_id"),
            "category": state.get("category"),
            "risk_level": state.get("risk_level"),
            "policy": state.get("policy_decision"),
            "customer_message": state.get("customer_message"),
            "instruction": (
                "Please provide feedback/direction for drafting the response. "
                "The workflow will resume with your input."
            ),
        }
    )

    # Execution resumes here after Command(resume=feedback) is called.
    # The variable 'feedback' now contains whatever the human provided.
    return {
        "human_feedback": feedback,
        "interrupted_at": None,  # Clear — we've resumed
        "current_step": "human_review",
        "status": "resumed",
        "audit_log": [
            f"[{now}] human_review → received feedback: {feedback}"
        ],
    }


# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------

def build_graph() -> StateGraph:
    """
    Construct the LangGraph StateGraph with all nodes and edges.

    Returns the builder (not yet compiled). Call compile_graph() to get
    a runnable graph with a checkpointer attached.
    """
    builder = StateGraph(SupportWorkflowState)

    # Register nodes — each is a function that takes state and returns updates
    builder.add_node("classify_case", classify_case)
    builder.add_node("check_policy", check_policy)
    builder.add_node("assess_risk", assess_risk)
    builder.add_node("human_review", human_review_node)
    builder.add_node("draft_response", draft_response)
    builder.add_node("finalize_case", finalize_case)

    # Linear edges: START → classify → policy → risk
    builder.add_edge(START, "classify_case")
    builder.add_edge("classify_case", "check_policy")
    builder.add_edge("check_policy", "assess_risk")

    # Conditional edge: risk assessment decides the path
    builder.add_conditional_edges(
        "assess_risk",
        route_by_risk,
        {
            "human_review": "human_review",
            "draft_response": "draft_response",
        },
    )

    # After human review, continue to draft_response
    builder.add_edge("human_review", "draft_response")

    # After drafting, finalize; after finalize, END
    builder.add_edge("draft_response", "finalize_case")
    builder.add_edge("finalize_case", END)

    return builder


def compile_graph(checkpointer: MemorySaver | None = None) -> Any:
    """
    Compile the graph with a checkpointer for invoke/resume support.

    Args:
        checkpointer: A LangGraph checkpointer instance. Defaults to
                      MemorySaver (in-memory, lost on process restart).

    Returns:
        A compiled LangGraph that supports:
        - graph.invoke(state, config) — run to completion or interrupt
        - graph.invoke(Command(resume=value), config) — resume after interrupt
        - graph.get_state(config) — inspect current state snapshot

    Teaching note:
        MemorySaver stores checkpoints in Python dicts in memory.
        Production systems use durable checkpointers (PostgreSQL, Redis)
        so that interrupted workflows survive process restarts.
    """
    if checkpointer is None:
        checkpointer = MemorySaver()

    builder = build_graph()
    return builder.compile(checkpointer=checkpointer)
