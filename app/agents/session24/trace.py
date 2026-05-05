"""
Session 24 — Tracing Utilities
================================
Structured step-level traces for the Session 23 multi-agent graph.

Teaching points:
    "Logs tell you what happened. Traces show how the system moved."
    "State tells what the system knows. Trace tells how it got there.
     Evaluation tells whether it was correct."

Traces capture:
    - What node ran
    - What changed in the state (Key Update column)
    - What route was selected
    - Whether the run was interrupted

These are built by inspecting the Session 23 audit_log and
worker_outputs after a run completes — not by hooking into
LangGraph internals. This is intentional for teaching clarity.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


# ---------------------------------------------------------------------------
# StepTrace — one node's execution record
# ---------------------------------------------------------------------------

@dataclass
class StepTrace:
    """Trace of a single node execution within the multi-agent graph."""
    step_id: int
    node_name: str
    state_before_summary: dict = field(default_factory=dict)
    state_after_summary: dict = field(default_factory=dict)
    state_changes: dict = field(default_factory=dict)
    route_selected: Optional[str] = None
    status: Optional[str] = None
    error: Optional[str] = None
    timestamp: str = ""


# ---------------------------------------------------------------------------
# WorkflowTrace — full run record
# ---------------------------------------------------------------------------

@dataclass
class WorkflowTrace:
    """Trace of a complete multi-agent workflow run."""
    run_id: str
    case_id: str
    thread_id: str
    input_message: str
    steps: list[StepTrace] = field(default_factory=list)
    final_status: Optional[str] = None
    final_response: Optional[str] = None
    interrupted: bool = False
    requires_human_review: Optional[bool] = None


# ---------------------------------------------------------------------------
# State summarization
# ---------------------------------------------------------------------------

_SHORT_FIELDS = [
    "category", "risk_level", "requires_human_review", "status",
    "interrupted_at", "current_step",
]

_LONG_FIELDS_TO_SHORTEN = [
    "supervisor_decision", "policy_decision",
]


def summarize_state(state: dict[str, Any]) -> dict[str, Any]:
    """
    Return a concise summary of the state for tracing.

    Short fields are included as-is. Long text fields
    (retrieved_context, draft/final responses, policy_decision)
    are represented as _present booleans to avoid dump clutter.
    """
    summary: dict[str, Any] = {}

    # Short scalar fields
    for key in _SHORT_FIELDS:
        if key in state and state[key] is not None:
            summary[key] = state[key]

    # Long text fields → shortened or presence-only
    for key in _LONG_FIELDS_TO_SHORTEN:
        val = state.get(key)
        if val:
            summary[f"{key}_present"] = True
        else:
            summary[f"{key}_present"] = False

    # Presence booleans for bulky content fields
    summary["retrieved_context_present"] = bool(state.get("retrieved_context"))
    summary["human_feedback_present"] = bool(state.get("human_feedback"))
    summary["draft_response_present"] = bool(state.get("draft_response"))
    summary["final_response_present"] = bool(state.get("final_response"))

    # Audit log count
    audit_log = state.get("audit_log", [])
    summary["audit_log_count"] = len(audit_log)

    # Worker outputs: just list which agents reported
    wo = state.get("worker_outputs", {})
    if wo:
        summary["worker_outputs_keys"] = sorted(wo.keys())

    return summary


# ---------------------------------------------------------------------------
# State diffing
# ---------------------------------------------------------------------------

def diff_state(
    before: dict[str, Any],
    after: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """
    Compare two summarized states and return fields that changed.

    Returns:
        {field: {"before": old_val, "after": new_val}}
    """
    changes: dict[str, dict[str, Any]] = {}
    all_keys = set(before.keys()) | set(after.keys())

    for key in sorted(all_keys):
        val_before = before.get(key)
        val_after = after.get(key)
        if val_before != val_after:
            changes[key] = {"before": val_before, "after": val_after}

    return changes


# ---------------------------------------------------------------------------
# Key-update extraction per node
# ---------------------------------------------------------------------------

# Maps each node to the state fields it is responsible for setting.
# Used to generate the "Key Update" column in the trace table.
_NODE_KEY_FIELDS: dict[str, list[str]] = {
    "supervisor_agent": ["category"],
    "retrieval_agent": ["retrieved_context"],
    "policy_agent": ["policy_decision"],
    "risk_evaluator_agent": ["risk_level", "requires_human_review"],
    "human_review_node": ["human_feedback"],
    "response_agent": ["draft_response"],
    "finalizer_node": ["final_response", "status"],
}


def _format_field_value(field: str, state: dict[str, Any]) -> str:
    """Format a single field for the Key Update column."""
    val = state.get(field)

    # Presence-only fields (long text — show present/absent)
    if field in ("retrieved_context", "policy_decision",
                 "draft_response", "final_response", "human_feedback"):
        return f"{field}={'present' if val else 'absent'}"

    # Boolean fields
    if field == "requires_human_review":
        return f"HITL={val}"

    # Direct value fields
    if val is not None:
        return f"{field}={val}"

    return ""


def format_key_update(step: StepTrace, final_state: dict[str, Any]) -> str:
    """
    Generate a concise Key Update string for one step.

    Uses the node name to determine which fields this node sets,
    then formats each as field=value. Reads from the final state
    (since these are the values the node wrote).

    Returns:
        "category=billing_refund" or
        "risk_level=high, HITL=True" or
        "—" if no meaningful update found.
    """
    node = step.node_name
    fields = _NODE_KEY_FIELDS.get(node, [])

    parts: list[str] = []
    for field in fields:
        formatted = _format_field_value(field, final_state)
        if formatted:
            parts.append(formatted)

    return ", ".join(parts) if parts else "—"


# ---------------------------------------------------------------------------
# Build trace from final state (post-run inspection)
# ---------------------------------------------------------------------------

# Expected node execution order in the Session 23 graph
_LOW_RISK_NODES = [
    "supervisor_agent", "retrieval_agent", "policy_agent",
    "risk_evaluator_agent", "response_agent", "finalizer_node",
]
_HIGH_RISK_NODES = [
    "supervisor_agent", "retrieval_agent", "policy_agent",
    "risk_evaluator_agent", "human_review_node",
    "response_agent", "finalizer_node",
]


def build_trace_from_state(
    final_state: dict[str, Any],
    run_id: str = "",
    was_interrupted: bool = False,
) -> WorkflowTrace:
    """
    Construct a WorkflowTrace by inspecting the final state.

    This is a teaching-level trace built from audit_log and
    worker_outputs. Production systems would instrument each
    node with before/after snapshots.
    """
    case_id = final_state.get("case_id", "unknown")
    thread_id = final_state.get("thread_id", "unknown")
    input_msg = final_state.get("customer_message", "")
    audit_log = final_state.get("audit_log", [])
    worker_outputs = final_state.get("worker_outputs", {})
    risk_level = final_state.get("risk_level", "low")

    # Determine which nodes ran
    if risk_level == "high" or final_state.get("requires_human_review"):
        expected_nodes = _HIGH_RISK_NODES
    else:
        expected_nodes = _LOW_RISK_NODES

    steps: list[StepTrace] = []
    for i, node_name in enumerate(expected_nodes):
        # Find matching audit_log entry
        matching_log = ""
        for entry in audit_log:
            if node_name in entry:
                matching_log = entry
                break

        # Determine route for risk_evaluator step
        route = None
        if node_name == "risk_evaluator_agent":
            route = "high_risk" if risk_level == "high" else "low_risk"

        # Determine status
        if node_name == "human_review_node":
            step_status = "interrupted \u2192 resumed" if was_interrupted else "executed"
        elif node_name == "finalizer_node":
            step_status = "completed"
        elif matching_log:
            step_status = "executed"
        else:
            step_status = "skipped"

        # Worker output for this node (if available)
        wo = worker_outputs.get(node_name, {})

        step = StepTrace(
            step_id=i + 1,
            node_name=node_name,
            state_after_summary=wo if isinstance(wo, dict) else {},
            route_selected=route,
            status=step_status,
            timestamp=matching_log[:30] if matching_log else "",
        )
        steps.append(step)

    trace = WorkflowTrace(
        run_id=run_id or f"trace-{case_id}",
        case_id=case_id,
        thread_id=thread_id,
        input_message=input_msg,
        steps=steps,
        final_status=final_state.get("status"),
        final_response=final_state.get("final_response"),
        interrupted=was_interrupted,
        requires_human_review=final_state.get("requires_human_review"),
    )

    # Attach final_state reference so format_key_update can use it
    trace._final_state = final_state  # type: ignore[attr-defined]

    return trace


# ---------------------------------------------------------------------------
# Pretty-print trace
# ---------------------------------------------------------------------------

def print_workflow_trace(trace: WorkflowTrace) -> None:
    """
    Pretty-print a workflow trace for classroom visibility.

    Shows a step-by-step table with: Step | Node | Route | Status | Key Update
    The Key Update column shows what each node changed in the state.
    """
    final_state = getattr(trace, "_final_state", {})

    print(f"\n{'─' * 95}")
    print(f"  Workflow Trace: {trace.run_id}")
    print(f"{'─' * 95}")
    print(f"  Case ID:        {trace.case_id}")
    print(f"  Input:          {trace.input_message[:70]}")
    print(f"  Interrupted:    {trace.interrupted}")
    print(f"  Human Review:   {trace.requires_human_review}")
    print(f"  Final Status:   {trace.final_status}")
    has_response = bool(trace.final_response)
    print(f"  Has Response:   {has_response}")

    # Step table with Key Update column
    print(f"\n  {'Step':<5} {'Node':<25} {'Route':<12} {'Status':<22} {'Key Update'}")
    print(f"  {'─'*5} {'─'*25} {'─'*12} {'─'*22} {'─'*25}")

    for step in trace.steps:
        route_str = step.route_selected or "—"
        status_str = step.status or "—"
        key_update = format_key_update(step, final_state)
        print(f"  {step.step_id:<5} {step.node_name:<25} {route_str:<12} {status_str:<22} {key_update}")

    print(f"{'─' * 95}")
