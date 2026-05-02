"""
Session 23 — Multi-Agent Graph Definition
==========================================
The graph is the control plane for multi-agent orchestration.

Key upgrade from Session 22:
    Session 22: Generic workflow nodes connected linearly with one branch
    Session 23: Specialist agent nodes with supervisor coordination and
                structured worker outputs

Graph topology:

    START
      ↓
    supervisor_agent
      ↓
    retrieval_agent
      ↓
    policy_agent
      ↓
    risk_evaluator_agent
      ↓
    ┌─── route_by_risk ───┐
    │                     │
    ▼                     ▼
    human_review_node  response_agent
    │                     │
    ▼                     │
    response_agent        │
    │                     │
    ▼                     ▼
    finalizer_node    finalizer_node
      ↓                   ↓
     END                 END

The supervisor plans. The graph controls execution order.
Workers perform bounded tasks. Shared state is the contract.

Note: All agent/node functions (including human_review_node) are
defined in nodes.py for teaching clarity. This file contains only
the graph wiring: routing, building, and compiling.
"""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from app.agents.session23.nodes import (
    finalizer_node,
    human_review_node,
    policy_agent,
    response_agent,
    retrieval_agent,
    risk_evaluator_agent,
    supervisor_agent,
)
from app.agents.session23.state import SupportMultiAgentState


# ---------------------------------------------------------------------------
# Conditional router — decides path after risk assessment
# ---------------------------------------------------------------------------

def route_by_risk(state: dict[str, Any]) -> str:
    """
    Route based on risk level.

    Returns:
        "human_review_node" — high-risk cases needing human approval
        "response_agent"    — low-risk cases proceeding directly

    Teaching point: Pure routing function. Inspects state, returns
    a string matching a conditional edge target. Does NOT modify state.
    """
    if state.get("requires_human_review") or state.get("risk_level") == "high":
        return "human_review_node"
    return "response_agent"


# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------

def build_graph() -> StateGraph:
    """
    Construct the multi-agent StateGraph.

    Returns the builder (not yet compiled). Call compile_graph()
    to get a runnable graph with checkpointer attached.
    """
    builder = StateGraph(SupportMultiAgentState)

    # Register specialist agent nodes
    builder.add_node("supervisor_agent", supervisor_agent)
    builder.add_node("retrieval_agent", retrieval_agent)
    builder.add_node("policy_agent", policy_agent)
    builder.add_node("risk_evaluator_agent", risk_evaluator_agent)
    builder.add_node("human_review_node", human_review_node)
    builder.add_node("response_agent", response_agent)
    builder.add_node("finalizer_node", finalizer_node)

    # Linear edges: START → supervisor → retrieval → policy → risk
    builder.add_edge(START, "supervisor_agent")
    builder.add_edge("supervisor_agent", "retrieval_agent")
    builder.add_edge("retrieval_agent", "policy_agent")
    builder.add_edge("policy_agent", "risk_evaluator_agent")

    # Conditional edge: risk assessment decides the path
    builder.add_conditional_edges(
        "risk_evaluator_agent",
        route_by_risk,
        {
            "human_review_node": "human_review_node",
            "response_agent": "response_agent",
        },
    )

    # After human review → response agent
    builder.add_edge("human_review_node", "response_agent")

    # After response → finalizer → END
    builder.add_edge("response_agent", "finalizer_node")
    builder.add_edge("finalizer_node", END)

    return builder


def compile_graph(checkpointer: MemorySaver | None = None) -> Any:
    """
    Compile the multi-agent graph with a checkpointer.

    Args:
        checkpointer: LangGraph checkpointer. Defaults to MemorySaver.

    Returns:
        Compiled graph supporting invoke, resume, and state inspection.
    """
    if checkpointer is None:
        checkpointer = MemorySaver()

    builder = build_graph()
    return builder.compile(checkpointer=checkpointer)
