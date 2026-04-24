"""
agents/session20/evaluation_engine.py
---------------------------------------
Session 20: Evaluation Engine

Evaluates whether the decision made by the Decision Engine was actually good,
AFTER execution has completed.

Teaching note:
  Session 19 asked: "Which strategy should we pick?"
  Session 20 asks:  "Was that the RIGHT pick?  Did it actually work?"

  This is the difference between:
    - Pre-decision analysis  (Session 19: scoring, filtering)
    - Post-decision analysis (Session 20: evaluating outcomes)

  Three independent dimensions are scored:
    1. Decision Quality     — did we pick the best available strategy?
    2. Constraint Adherence — did the selected strategy respect all limits?
    3. Execution Success    — did execution actually complete?

  The overall score uses fixed weights (40/30/30) so students can
  verify the math by hand.

  Why three dimensions instead of one?
    A single "overall score" hides WHERE the problem is.
    "Score = 0.4" tells you nothing.
    "Decision = 0.9, Constraints = 1.0, Execution = 0.0" tells you
    the decision was fine but execution collapsed — fix the executor.
"""

from __future__ import annotations

from app.agents.session20.models import (
    DecisionTrace,
    ExecutionTrace,
    EvaluationResult,
)


class EvaluationEngine:
    """
    Evaluates the quality of a decision + execution run.

    Consumes a DecisionTrace (from Session 19) and optionally an
    ExecutionTrace (from Session 18) to produce an EvaluationResult
    with three breakdown scores and an overall weighted score.
    """

    # Weights for the overall score — exposed as class attributes
    # so students can experiment with different weightings
    WEIGHT_DECISION   = 0.40
    WEIGHT_CONSTRAINT = 0.30
    WEIGHT_EXECUTION  = 0.30

    def evaluate(
        self,
        decision_trace: DecisionTrace,
        execution_trace: ExecutionTrace | None = None,
    ) -> EvaluationResult:
        """
        Evaluate the full decide → execute cycle.

        Args:
            decision_trace:  The DecisionTrace from Session 19's DecisionEngine.
            execution_trace: The ExecutionTrace from execution (optional).
                             If None, execution score defaults to 0.5 (unknown).

        Returns:
            EvaluationResult with three breakdown scores + overall.
        """
        failure_points:   list[str] = []
        recommendations:  list[str] = []

        # ── Dimension 1: Decision Quality ─────────────────────────────
        decision_score = self._score_decision_quality(
            decision_trace, failure_points, recommendations
        )

        # ── Dimension 2: Constraint Adherence ─────────────────────────
        constraint_score = self._score_constraint_adherence(
            decision_trace, failure_points, recommendations
        )

        # ── Dimension 3: Execution Success ────────────────────────────
        execution_score = self._score_execution_success(
            execution_trace, failure_points, recommendations
        )

        # ── Overall: weighted combination ─────────────────────────────
        overall = (
            self.WEIGHT_DECISION   * decision_score
            + self.WEIGHT_CONSTRAINT * constraint_score
            + self.WEIGHT_EXECUTION  * execution_score
        )

        return EvaluationResult(
            decision_quality_score=round(decision_score, 3),
            constraint_adherence_score=round(constraint_score, 3),
            execution_success_score=round(execution_score, 3),
            overall_score=round(overall, 3),
            failure_points=failure_points,
            recommendations=recommendations,
        )

    # -------------------------------------------------------------------
    # Dimension 1: Decision Quality
    # -------------------------------------------------------------------

    def _score_decision_quality(
        self,
        dt: DecisionTrace,
        failures: list[str],
        recommendations: list[str],
    ) -> float:
        """
        Was the best available strategy actually selected?

        Scoring logic:
          - If selected strategy has the highest score → 1.0
          - If selected is close to the best (within 10%) → 0.8
          - If selected is NOT the best → ratio of selected/best

        Teaching note:
          This catches the case where filtering or bugs cause a
          suboptimal strategy to be selected.  In the normal case,
          StrategySelector.select() should always pick the max —
          so a score < 1.0 here is a red flag.
        """
        if not dt.scores:
            failures.append("No strategy scores available — decision quality unknown.")
            recommendations.append("Ensure at least one strategy passes constraint filtering.")
            return 0.0

        selected_score = dt.scores.get(dt.selected_strategy, 0.0)
        best_score = max(dt.scores.values())

        if best_score == 0:
            failures.append("All strategy scores are zero — scoring may be broken.")
            recommendations.append("Review StrategyEvaluator scoring formula.")
            return 0.0

        # Perfect: selected IS the best
        if selected_score >= best_score:
            return 1.0

        # Close: within 10% of the best
        ratio = selected_score / best_score
        if ratio >= 0.9:
            return 0.8

        # Selected is NOT the best — flag it
        best_name = max(dt.scores, key=dt.scores.get)
        failures.append(
            f"Selected '{dt.selected_strategy}' (score={selected_score:.3f}) "
            f"is not the best. '{best_name}' scored {best_score:.3f}."
        )
        recommendations.append(
            f"Investigate why '{best_name}' was not selected. "
            f"Check StrategySelector logic."
        )
        return round(ratio, 3)

    # -------------------------------------------------------------------
    # Dimension 2: Constraint Adherence
    # -------------------------------------------------------------------

    def _score_constraint_adherence(
        self,
        dt: DecisionTrace,
        failures: list[str],
        recommendations: list[str],
    ) -> float:
        """
        Did the selected strategy respect all constraints?

        Scoring logic:
          - Check the selected strategy against constraints_applied
          - If all constraints met → 1.0
          - For each violation → deduct 0.33 (one per constraint type)

        Teaching note:
          If constraint filtering is working correctly, the selected
          strategy should ALWAYS pass (score = 1.0).  A score < 1.0
          here means the filter has a bug — constraints were checked
          but the violating strategy still got through.
        """
        constraints = dt.constraints_applied
        if not constraints:
            # No constraints were applied — adherence is trivially perfect
            return 1.0

        # Find the selected Strategy object
        selected = None
        for s in dt.strategies:
            if s.name == dt.selected_strategy:
                selected = s
                break

        if selected is None:
            failures.append(f"Selected strategy '{dt.selected_strategy}' not found in trace.")
            return 0.0

        # Check each constraint
        score = 1.0

        max_cost = constraints.get("max_cost", float("inf"))
        if selected.estimated_cost > max_cost:
            score -= 0.33
            failures.append(
                f"Constraint violation: cost {selected.estimated_cost:.1f} "
                f"exceeds max_cost {max_cost:.1f}."
            )
            recommendations.append("Review constraint filter — violating strategy should have been rejected.")

        max_latency = constraints.get("max_latency", float("inf"))
        if selected.estimated_latency > max_latency:
            score -= 0.33
            failures.append(
                f"Constraint violation: latency {selected.estimated_latency:.1f} "
                f"exceeds max_latency {max_latency:.1f}."
            )
            recommendations.append("Review constraint filter — latency check may be bypassed.")

        allowed_risk = constraints.get("allowed_risk_levels", ["low", "medium", "high"])
        if selected.risk_level not in allowed_risk:
            score -= 0.34
            failures.append(
                f"Constraint violation: risk '{selected.risk_level}' "
                f"not in allowed levels {allowed_risk}."
            )
            recommendations.append("Review constraint filter — risk check may be bypassed.")

        return max(score, 0.0)

    # -------------------------------------------------------------------
    # Dimension 3: Execution Success
    # -------------------------------------------------------------------

    def _score_execution_success(
        self,
        execution_trace: ExecutionTrace | None,
        failures: list[str],
        recommendations: list[str],
    ) -> float:
        """
        Did execution actually complete without critical failure?

        Scoring logic:
          - If no execution trace → 0.5 (unknown, not penalized)
          - If all steps succeeded → 1.0
          - Score = (success_count / total_count)

        Teaching note:
          We deliberately return 0.5 for missing execution traces,
          not 0.0.  Why?  Because "we don't know" is different from
          "it definitely failed."  Penalizing the unknown would
          unfairly lower the overall score.
        """
        if execution_trace is None or not execution_trace.steps:
            # No execution data — can't judge, so neutral
            return 0.5

        total = len(execution_trace.steps)
        succeeded = sum(1 for s in execution_trace.steps if s.status == "success")
        failed = total - succeeded

        if failed > 0:
            failures.append(
                f"Execution: {failed}/{total} steps failed."
            )
            recommendations.append(
                "Review failed step traces to determine if failures are "
                "transient (retry-eligible) or structural (strategy issue)."
            )

        return round(succeeded / total, 3) if total > 0 else 0.0
