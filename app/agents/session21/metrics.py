"""
Session 21 — Metrics
=====================
Workflow-level metrics that quantify how well the agent performed.

Key teaching points:
    These metrics answer four critical production questions:

    1. Tool-selection accuracy
       "Did the agent use the right tools for this issue type?"
       Measured as Jaccard similarity between expected and actual tool sets.

    2. Task-completion rate
       "Did the workflow reach a terminal state?"
       Binary: 1.0 if completed or legitimately waiting for human, else 0.0.

    3. Human-intervention rate
       "How often does the system need a human?"
       Binary per case: 1.0 if human approval was required, else 0.0.
       Aggregate across cases gives the intervention percentage.

    4. Step efficiency
       "Did the workflow take more steps than necessary?"
       Ratio of expected useful steps to actual trace length, capped at 1.0.
       A bloated trace (retries, redundant calls) lowers this score.
"""

from __future__ import annotations

from app.agents.session21.models import SupportCase, WorkflowMetrics


# ---------------------------------------------------------------------------
# Individual metric functions
# ---------------------------------------------------------------------------

def calculate_tool_selection_accuracy(
    expected_tools: list[str],
    tools_used: list[str],
) -> float:
    """
    Jaccard similarity between expected and used tool sets.

    Jaccard = |intersection| / |union|

    Examples:
        expected=["a","b"], used=["a","b"]       -> 1.0
        expected=["a","b"], used=["a"]            -> 0.5
        expected=["a","b"], used=["a","b","c"]    -> 0.67
        expected=[], used=[]                      -> 1.0  (nothing expected, nothing used)
    """
    expected_set = set(expected_tools)
    used_set = set(tools_used)

    if not expected_set and not used_set:
        return 1.0

    intersection = expected_set & used_set
    union = expected_set | used_set

    return len(intersection) / len(union)


def calculate_task_completion(case: SupportCase) -> float:
    """
    Binary completion metric.

    1.0 if the workflow reached a meaningful terminal state:
        - "completed"          → fully resolved
        - "waiting_for_human"  → correctly paused for human review

    0.0 otherwise (still open, errored, etc.)
    """
    if case.status in ("completed", "waiting_for_human"):
        return 1.0
    return 0.0


def calculate_human_intervention(case: SupportCase) -> float:
    """
    Binary: did this case require human involvement?

    1.0 if human approval was required, 0.0 otherwise.

    In aggregate across many cases, the mean gives you the
    human-intervention *rate* — a key ops metric.
    """
    return 1.0 if case.requires_human_approval else 0.0


def calculate_step_efficiency(case: SupportCase) -> float:
    """
    Ratio of expected useful steps to actual trace length.

    expected_steps is a fixed count based on issue complexity:
        - Simple (delivery_delay):  6 core steps
        - Medium (damaged_item):    7 core steps
        - Complex (escalation):     8 core steps

    efficiency = expected_steps / actual_steps, capped at 1.0

    A score below 1.0 means the workflow took extra steps (retries,
    redundant lookups, unnecessary checks).
    """
    # Expected step counts by issue type
    expected_steps_map = {
        "delivery_delay": 6,
        "damaged_item": 7,
        "refund_request": 7,
        "escalation": 8,
    }

    expected = expected_steps_map.get(case.issue_type, 7)
    actual = len(case.trace) if case.trace else 1  # avoid division by zero

    efficiency = expected / actual
    return min(efficiency, 1.0)  # cap at 1.0


# ---------------------------------------------------------------------------
# Composite metric calculator
# ---------------------------------------------------------------------------

def calculate_workflow_metrics(case: SupportCase) -> WorkflowMetrics:
    """
    Compute all four metrics for a completed workflow.

    Returns a WorkflowMetrics dataclass ready for logging / display.
    """
    return WorkflowMetrics(
        tool_selection_accuracy=calculate_tool_selection_accuracy(
            case.expected_tools, case.tools_used
        ),
        task_completion_rate=calculate_task_completion(case),
        human_intervention_rate=calculate_human_intervention(case),
        step_efficiency=calculate_step_efficiency(case),
    )
