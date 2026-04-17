"""
agents/session16/evaluation.py
-------------------------------
Session 16: Evaluation Layer

Provides:
  • StepEvaluation  — the scored verdict on a single StepTrace
  • Evaluator       — evaluates a StepTrace and returns a StepEvaluation

Design principles:
  - Stateless:   Evaluator holds no memory between calls.
  - Deterministic: No LLM calls, no randomness — same input → same score.
  - Decoupled:   Evaluator reads from StepTrace; it never touches the executor.

Scoring rules (simple, intentional — clarity over sophistication):
  ┌─────────────────────────────────────┬───────────┬───────┐
  │ Condition                           │ Success   │ Score │
  ├─────────────────────────────────────┼───────────┼───────┤
  │ output_data is None                 │ False     │ 0.0   │
  │ output_data is an empty dict {}     │ False     │ 0.2   │
  │ output_data has data                │ True      │ 1.0   │
  └─────────────────────────────────────┴───────────┴───────┘

Teaching note:
  Session 17 will use these evaluations to make CONTROL decisions
  (retry, skip, replan). In Session 16 we only OBSERVE — no control actions.
  The evaluations are printed but they do not change the execution path.
"""

from __future__ import annotations
from dataclasses import dataclass
from app.agents.session16.models import StepTrace


# ---------------------------------------------------------------------------
# StepEvaluation — the verdict produced by the Evaluator for one step
# ---------------------------------------------------------------------------

@dataclass
class StepEvaluation:
    """
    The scored verdict on a single StepTrace.

    Attributes:
        step_id:        Matches StepTrace.step_id.
        is_successful:  True if the step produced a non-empty output.
        score:          Float in [0.0, 1.0]. 0.0 = fail, 0.2 = empty, 1.0 = ok.
        feedback:       Human-readable explanation of the score.
    """
    step_id:      str
    is_successful: bool
    score:        float
    feedback:     str


# ---------------------------------------------------------------------------
# Evaluator — stateless, deterministic evaluation of one StepTrace at a time
# ---------------------------------------------------------------------------

class Evaluator:
    """
    Evaluates a StepTrace and returns a StepEvaluation.

    Stateless by design — no instance variables, no memory between calls.
    One method: evaluate_step(trace) → StepEvaluation.

    Teaching note:
      In a production system, this is where you'd plug in an LLM judge,
      a semantic similarity scorer, or A/B comparison logic.
      For Session 16, we use deterministic rules so students can trace
      exactly WHY a step is scored the way it is.
    """

    def evaluate_step(self, trace: StepTrace) -> StepEvaluation:
        """
        Score a single StepTrace with simple deterministic rules.

        Args:
            trace: The StepTrace captured by the Orchestrator for this step.

        Returns:
            StepEvaluation with is_successful, score, and feedback.
        """

        # Rule 1 — output is None → hard failure
        if trace.output_data is None:
            return StepEvaluation(
                step_id=trace.step_id,
                is_successful=False,
                score=0.0,
                feedback="No output produced — executor returned None.",
            )

        # Rule 2 — output is an empty dict → soft failure
        if trace.output_data == {}:
            return StepEvaluation(
                step_id=trace.step_id,
                is_successful=False,
                score=0.2,
                feedback="Empty output — executor returned an empty dict.",
            )

        # Rule 3 — output has data → success
        return StepEvaluation(
            step_id=trace.step_id,
            is_successful=True,
            score=1.0,
            feedback="Output present and non-empty. Step succeeded.",
        )
