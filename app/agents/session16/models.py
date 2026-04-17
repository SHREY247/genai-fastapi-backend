"""
agents/session16/models.py
--------------------------
Session 16: Typed Data Models — Control Layer (Part 1)

Re-exports everything from Session 15, then adds:
  • StepTrace        — captures what happened at a single step boundary
  • ExecutionTrace   — the full ordered list of StepTraces for one run

Teaching note:
  We inherit ALL Session 15 models unchanged.
  Session 16 ADDS two new model classes — nothing is removed or renamed.
  This pattern (extend, don't break) is what makes layered systems teachable.

New model flow (Session 16 additions marked with ★):
  Orchestrator runs each step
    → StepTrace ★    (input captured, executor called, output/error captured)
    → ExecutionTrace ★ (list of all StepTraces for the run)
    → Evaluator      (receives StepTrace, returns StepEvaluation)
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Optional

# ---------------------------------------------------------------------------
# Re-export all Session 15 models (unchanged)
# ---------------------------------------------------------------------------

from app.agents.session15.models import (   # noqa: F401  (re-exported)
    PlanStep,
    Plan,
    ExecutionResult,
    ValidationResult,
    FinalResponse,
)


# ---------------------------------------------------------------------------
# ★ NEW — StepTrace: one step's full input/output record
# ---------------------------------------------------------------------------

@dataclass
class StepTrace:
    """
    A complete record of what happened at a single step boundary.

    Captured BY the Orchestrator, AROUND the Executor call.
    The Evaluator later reads this object to score the step.

    Attributes:
        step_id:     Matches PlanStep.step_id (e.g. "step_1").
        input_data:  The input dict passed into the executor for this step.
        output_data: The output dict returned by the executor, or None if it failed.
        status:      "success" if the executor returned a result, "failed" otherwise.
        error:       The error message string if status="failed", else None.
    """
    step_id:     str
    input_data:  dict[str, Any]
    output_data: Optional[dict[str, Any]]
    status:      str                   # "success" | "failed"
    error:       Optional[str] = None


# ---------------------------------------------------------------------------
# ★ NEW — ExecutionTrace: the full ordered list of StepTraces for one run
# ---------------------------------------------------------------------------

@dataclass
class ExecutionTrace:
    """
    The complete trace of an orchestration run — one StepTrace per step.

    The Orchestrator builds this incrementally as it processes each step.
    At the end of a run, it is returned alongside the FinalResponse so
    callers (e.g. playground.py) can display and evaluate each step.

    Attributes:
        steps: Ordered list of StepTrace objects, one per executed step.
    """
    steps: list[StepTrace] = field(default_factory=list)

    def append(self, step_trace: StepTrace) -> None:
        """Add a StepTrace to this run's trace list."""
        self.steps.append(step_trace)
