"""
agents/session15/models.py
--------------------------
Session 15: Typed Data Models for the Multi-Agent System

These models define the structured "contracts" that agents exchange.
Every handoff between agents is typed — no raw dicts passed around.

Teaching note:
  In Session 14, one agent produced one structured result dict.
  In Session 15, FOUR agents exchange typed objects.
  Strong typing at every boundary is what makes multi-agent systems
  debuggable and extensible.

Model flow:
  str (user query)
    → PlannerAgent   → Plan (list[PlanStep])
    → ExecutorAgent  → ExecutionResult (per step)
    → ValidatorAgent → ValidationResult (per step)
    → Orchestrator   → FinalResponse
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any


# ---------------------------------------------------------------------------
# PlanStep — one unit of work the planner decomposes the query into
# ---------------------------------------------------------------------------

@dataclass
class PlanStep:
    """
    A single discrete action within a plan.

    Attributes:
        step_id:    Unique identifier for this step (e.g. "step_1").
        step_type:  Human-readable category (e.g. "tool_call", "conditional").
        description: What this step does, in plain English.
        tool_name:  Name of the tool to invoke, or None if no tool needed.
        input:      Keyword arguments to pass to the tool.
        depends_on: List of step_ids that must complete successfully first.
    """
    step_id:     str
    step_type:   str
    description: str
    tool_name:   str | None
    input:       dict[str, Any]
    depends_on:  list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Plan — the full decomposed plan for a user query
# ---------------------------------------------------------------------------

@dataclass
class Plan:
    """
    The complete output of the PlannerAgent.

    Attributes:
        user_query: The original natural language query.
        steps:      Ordered list of PlanSteps to execute.
    """
    user_query: str
    steps:      list[PlanStep]


# ---------------------------------------------------------------------------
# ExecutionResult — result of running a single PlanStep
# ---------------------------------------------------------------------------

@dataclass
class ExecutionResult:
    """
    The output produced by the ExecutorAgent for one PlanStep.

    Attributes:
        step_id:   The step this result corresponds to.
        step_type: Copied from PlanStep for context.
        success:   True if the tool ran without error.
        tool_name: Which tool was called (or None if step was skipped).
        input:     The input dict that was passed to the tool.
        output:    The structured output dict from the tool.
        error:     Error message string if success=False, else None.
    """
    step_id:   str
    step_type: str
    success:   bool
    tool_name: str | None
    input:     dict[str, Any]
    output:    dict[str, Any]
    error:     str | None = None


# ---------------------------------------------------------------------------
# ValidationResult — verdict on a single ExecutionResult
# ---------------------------------------------------------------------------

@dataclass
class ValidationResult:
    """
    The output of the ValidatorAgent for one ExecutionResult.

    Attributes:
        step_id:      The step being validated.
        approved:     True if the result is acceptable to proceed.
        reason:       Human-readable explanation of the decision.
        should_retry: Whether the orchestrator should retry this step.
    """
    step_id:      str
    approved:     bool
    reason:       str
    should_retry: bool = False


# ---------------------------------------------------------------------------
# FinalResponse — the complete structured output of the orchestration run
# ---------------------------------------------------------------------------

@dataclass
class FinalResponse:
    """
    The top-level output returned to the user by the Orchestrator.

    Attributes:
        success:        True if all required steps were executed and validated.
        plan_summary:   One-line description of what was attempted.
        executed_steps: Full list of ExecutionResult objects (one per step).
        final_output:   The most important result for the user (e.g. email draft,
                        eligibility decision), extracted from executed_steps.
        error:          Top-level error message if success=False, else None.
    """
    success:        bool
    plan_summary:   str
    executed_steps: list[ExecutionResult]
    final_output:   dict[str, Any]
    error:          str | None = None
