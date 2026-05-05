"""
Session 24 — Replay / Debugging Utilities
===========================================
Teaching-level replay for the Session 23 multi-agent graph.

Teaching point:
    "Replay requires storing enough information to reproduce the run."

This module provides:
    - run_case: execute a case through the Session 23 graph
    - replay_case: re-run and evaluate
    - compare_runs: diff two run results for regression detection

Production replay would store full input, checkpoints, tool
responses, and traces. This is a teaching simplification.
"""

from __future__ import annotations

import uuid
from typing import Any, Optional

from langgraph.types import Command

from app.agents.session23.graph import compile_graph
from app.agents.session23.state import create_initial_state
from app.agents.session24.eval_cases import DEFAULT_HUMAN_FEEDBACK, EvalCase
from app.agents.session24.evaluator import evaluate_final_state, print_evaluation_result
from app.agents.session24.trace import build_trace_from_state


def run_case(
    case: EvalCase,
    human_feedback: Optional[str] = None,
    graph: Any = None,
) -> dict[str, Any]:
    """
    Run an eval case through the Session 23 multi-agent graph.

    If the case should interrupt (high-risk), resumes with
    human_feedback (defaults to DEFAULT_HUMAN_FEEDBACK).

    Returns the final state dict.
    """
    if graph is None:
        graph = compile_graph()

    run_id = f"run-{uuid.uuid4().hex[:8]}"
    thread_id = f"thread-{case.name}-{run_id}"

    initial = create_initial_state(
        case_id=f"EVAL-{case.name}",
        thread_id=thread_id,
        customer_message=case.input_message,
    )
    config = {"configurable": {"thread_id": thread_id}}

    result = graph.invoke(initial, config=config)

    # Check for interrupt and resume if needed
    was_interrupted = False
    interrupts = result.get("__interrupt__", [])
    if interrupts:
        was_interrupted = True
        fb = human_feedback or DEFAULT_HUMAN_FEEDBACK
        result = graph.invoke(Command(resume=fb), config=config)

    # Attach metadata for trace/eval use
    result["_run_id"] = run_id
    result["_thread_id"] = thread_id
    result["_was_interrupted"] = was_interrupted

    return result


def replay_case(
    case: EvalCase,
    human_feedback: Optional[str] = None,
) -> dict[str, Any]:
    """
    Re-run a case and evaluate the result.

    Returns:
        {"final_state": ..., "evaluation": ..., "trace": ...}
    """
    final_state = run_case(case, human_feedback)

    trace = build_trace_from_state(
        final_state,
        run_id=final_state.get("_run_id", ""),
        was_interrupted=final_state.get("_was_interrupted", False),
    )
    evaluation = evaluate_final_state(case, final_state, trace)

    return {
        "final_state": final_state,
        "evaluation": evaluation,
        "trace": trace,
    }


def compare_runs(
    first: dict[str, Any],
    second: dict[str, Any],
) -> dict[str, Any]:
    """
    Compare two run results for regression detection.

    Checks key fields and reports whether behavior was consistent.
    """
    fields = [
        "category", "risk_level", "requires_human_review", "status",
    ]

    diffs: list[dict[str, Any]] = []
    consistent = True

    for f in fields:
        v1 = first.get(f)
        v2 = second.get(f)
        match = v1 == v2
        if not match:
            consistent = False
        diffs.append({"field": f, "run_1": v1, "run_2": v2, "match": match})

    # Route comparison
    r1 = "high_risk" if (first.get("requires_human_review") or first.get("risk_level") == "high") else "low_risk"
    r2 = "high_risk" if (second.get("requires_human_review") or second.get("risk_level") == "high") else "low_risk"
    route_match = r1 == r2
    if not route_match:
        consistent = False
    diffs.append({"field": "route", "run_1": r1, "run_2": r2, "match": route_match})

    # Response presence
    resp1 = bool(first.get("final_response"))
    resp2 = bool(second.get("final_response"))
    resp_match = resp1 == resp2
    if not resp_match:
        consistent = False
    diffs.append({"field": "has_response", "run_1": resp1, "run_2": resp2, "match": resp_match})

    return {"consistent": consistent, "diffs": diffs}


def print_comparison(comparison: dict[str, Any]) -> None:
    """Pretty-print a run comparison."""
    icon = "\u2705" if comparison["consistent"] else "\u274c"
    print(f"\n{icon} Run Comparison: {'CONSISTENT' if comparison['consistent'] else 'DIVERGED'}")
    print(f"  {'Field':<25} {'Run 1':<20} {'Run 2':<20} {'Match':<6}")
    print(f"  {chr(9472)*25} {chr(9472)*20} {chr(9472)*20} {chr(9472)*6}")
    for d in comparison["diffs"]:
        mark = "\u2713" if d["match"] else "\u2717"
        print(f"  {d['field']:<25} {str(d['run_1']):<20} {str(d['run_2']):<20} {mark}")
