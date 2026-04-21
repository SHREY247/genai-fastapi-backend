"""
agents/session18/evaluator.py
------------------------------
Session 18: Step Evaluator (adapted from Session 16)

This is identical in purpose to Session 16's Evaluator but
extended to handle Session 18's scenario-specific signals.

Session 16 evaluator rules (unchanged):
  output is None → score=0.0  (hard failure)
  output is {}   → score=0.2  (soft failure)
  output has data→ score=1.0  (success)

Session 18 additions:
  output has 'error' key   → score=0.0 (domain-level error treated as hard failure)
  output has 'complete': False → score=0.5 (partial output — strategy signal)

The score=0.5 case is new in Session 18.  It tells the PlanEvaluator
"the step technically ran but its output is unusable for downstream steps."
This is distinct from a tool crash (score=0.0) or empty output (score=0.2).

Teaching note:
  Scoring bands map to control actions:
    0.0 → stop (or replan if goal is still reachable)
    0.2 → retry (soft failure — transient)
    0.5 → replan (strategy output — incomplete, not transient)
    1.0 → continue
"""

from __future__ import annotations
from dataclasses import dataclass
from app.agents.session18.models import StepTrace


# ---------------------------------------------------------------------------
# StepEvaluation — the scored verdict for one step
# ---------------------------------------------------------------------------

@dataclass
class StepEvaluation:
    """
    The scored verdict on a single StepTrace.

    Attributes:
        step_id:        Matches StepTrace.step_id.
        is_successful:  True only for score 1.0.
        score:          Float in [0.0, 1.0].
                          0.0 = hard failure (None output or domain error)
                          0.2 = soft failure (empty output)
                          0.5 = incomplete output (strategy signal)
                          1.0 = success
        feedback:       Human-readable explanation.
        is_critical:    True if score == 0.0.  Shortcut for the control layer.
        is_incomplete:  True if score == 0.5.  Signals strategy evaluation.
    """
    step_id:       str
    is_successful:  bool
    score:          float
    feedback:       str
    is_critical:   bool = False
    is_incomplete: bool = False


# ---------------------------------------------------------------------------
# Evaluator — stateless, deterministic
# ---------------------------------------------------------------------------

class Evaluator:
    """
    Evaluates a StepTrace and returns a StepEvaluation.

    Stateless and deterministic — same input always produces the same score.

    Teaching note:
      In Session 16 we only OBSERVED these scores.
      In Session 17 the scores drove STEP-level decisions (retry/skip/stop).
      In Session 18 the scores ALSO drive PLAN-level decisions via PlanEvaluator.
    """

    def evaluate_step(self, trace: StepTrace) -> StepEvaluation:
        """
        Score a single StepTrace.

        Scoring priority (evaluated top-to-bottom):
          1. output is None            → 0.0 (hard crash)
          2. 'error' key in output     → 0.0 (domain error)
          3. output is empty dict {}   → 0.2 (soft failure, retry)
          4. output has complete=False → 0.5 (incomplete, strategy signal)
          5. otherwise                 → 1.0 (success)
        """

        # Rule 1 — output is None (hard crash / executor returned nothing)
        if trace.output_data is None:
            return StepEvaluation(
                step_id=trace.step_id,
                is_successful=False,
                score=0.0,
                feedback="No output produced — tool returned None (hard crash).",
                is_critical=True,
            )

        # Rule 2 — output has an 'error' key (domain-level failure)
        if isinstance(trace.output_data, dict) and "error" in trace.output_data:
            return StepEvaluation(
                step_id=trace.step_id,
                is_successful=False,
                score=0.0,
                feedback=f"Domain error: {trace.output_data['error']}",
                is_critical=True,
            )

        # Rule 3 — output is empty dict (soft failure — may be transient)
        if trace.output_data == {}:
            return StepEvaluation(
                step_id=trace.step_id,
                is_successful=False,
                score=0.2,
                feedback="Empty output — soft failure (possibly transient, retry eligible).",
            )

        # Rule 4 — output explicitly marked as incomplete (strategy failure signal)
        if isinstance(trace.output_data, dict) and trace.output_data.get("complete") is False:
            return StepEvaluation(
                step_id=trace.step_id,
                is_successful=False,
                score=0.5,
                feedback=(
                    "Incomplete output (complete=False) — tool ran but result "
                    "is unusable for downstream steps. Strategy may be broken."
                ),
                is_incomplete=True,
            )

        # Rule 5 — output present and not flagged → success
        return StepEvaluation(
            step_id=trace.step_id,
            is_successful=True,
            score=1.0,
            feedback="Output present and complete. Step succeeded.",
        )
