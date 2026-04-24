"""
agents/session20/trace_debugger.py
------------------------------------
Session 20: Trace Debugger

Analyzes a DecisionTrace + EvaluationResult to produce a structured
debugging report with root-cause analysis.

Teaching note:
  This is where "observability" becomes "debuggability."

  Session 16 introduced traces (what happened).
  Session 17 added control decisions (what we did about it).
  Session 18 added plan-level evaluation (was the plan still valid?).
  Session 19 added strategy selection (which approach did we choose?).

  Session 20 closes the loop:
    "Given everything that happened, WHAT WENT WRONG and HOW DO WE FIX IT?"

  The TraceDebugger reads traces the way a detective reads evidence:
    1. Look at the outcome (EvaluationResult scores)
    2. Look at the decisions (DecisionTrace)
    3. Cross-reference to find the root cause
    4. Recommend a specific fix

  Four failure patterns are detected:
    1. Wrong strategy selected    — selector picked a suboptimal strategy
    2. All strategies weak        — no good options existed in the first place
    3. Constraint violation        — a violating strategy got through the filter
    4. No issue detected          — everything looks fine (the happy path)
"""

from __future__ import annotations

from app.agents.session20.models import (
    DecisionTrace,
    EvaluationResult,
    TraceDebugReport,
)


# Threshold: if all strategy scores are below this, the entire
# strategy pool is considered "weak" — the problem isn't selection,
# it's that there are no good options.
WEAK_SCORE_THRESHOLD = 1.5


class TraceDebugger:
    """
    Produces a structured debugging report from trace + evaluation data.

    Detects failure patterns and provides root-cause analysis
    with actionable fix recommendations.
    """

    def debug(
        self,
        decision_trace: DecisionTrace,
        evaluation_result: EvaluationResult,
    ) -> TraceDebugReport:
        """
        Analyze the decision and evaluation to produce a debug report.

        Args:
            decision_trace:    The full strategy decision audit trail.
            evaluation_result: The scored evaluation of that decision.

        Returns:
            TraceDebugReport with detected issues, root cause, and fix.

        Teaching note:
          The order of checks matters.  We check from most severe
          to least severe:
            1. Constraint violation  (filter bug — should never happen)
            2. Wrong strategy        (selector bug — selection logic)
            3. All strategies weak   (generator issue — no good options)
            4. Clean                 (everything worked)
        """
        detected_issues: list[str] = []

        # ── Check 1: Constraint violation ─────────────────────────────
        # If the selected strategy violates constraints, the filter has
        # a bug.  This is the most severe issue because it means the
        # safety layer failed.
        constraint_violated = self._check_constraint_violation(
            decision_trace, evaluation_result, detected_issues
        )
        if constraint_violated:
            return TraceDebugReport(
                selected_strategy=decision_trace.selected_strategy,
                rejected_strategies=decision_trace.rejected_strategies,
                detected_issues=detected_issues,
                root_cause=(
                    "Constraint filter failed — the selected strategy violates "
                    "one or more constraints that should have blocked it."
                ),
                recommended_fix=(
                    "Audit DecisionEngine.filter_strategies() to ensure ALL constraints "
                    "are checked before a strategy reaches the evaluator. Add unit tests "
                    "for each constraint type."
                ),
            )

        # ── Check 2: Wrong strategy selected ──────────────────────────
        # The selector picked a strategy that isn't the highest-scoring.
        # This usually means the selector logic has a bug, or scores
        # were modified after selection.
        wrong_selection = self._check_wrong_selection(
            decision_trace, evaluation_result, detected_issues
        )
        if wrong_selection:
            best_name = max(decision_trace.scores, key=decision_trace.scores.get)
            return TraceDebugReport(
                selected_strategy=decision_trace.selected_strategy,
                rejected_strategies=decision_trace.rejected_strategies,
                detected_issues=detected_issues,
                root_cause=(
                    f"Strategy selector chose '{decision_trace.selected_strategy}' "
                    f"but '{best_name}' had a higher score. "
                    f"The selector may have a bug or scores were modified post-selection."
                ),
                recommended_fix=(
                    f"Review StrategySelector.select() logic. Verify that scores dict "
                    f"is not mutated between evaluation and selection. "
                    f"Consider re-running with '{best_name}' as the selected strategy."
                ),
            )

        # ── Check 3: All strategies weak ──────────────────────────────
        # Even the best strategy has a low score.  The problem isn't
        # selection — it's that there are no good options.
        all_weak = self._check_all_weak(
            decision_trace, detected_issues
        )
        if all_weak:
            return TraceDebugReport(
                selected_strategy=decision_trace.selected_strategy,
                rejected_strategies=decision_trace.rejected_strategies,
                detected_issues=detected_issues,
                root_cause=(
                    "All available strategies scored below the quality threshold "
                    f"({WEAK_SCORE_THRESHOLD}). The problem isn't selection — "
                    "it's that no strong strategies exist for this query."
                ),
                recommended_fix=(
                    "Expand the StrategyGenerator to produce more diverse strategies. "
                    "Consider relaxing constraints to allow more candidates through "
                    "the filter. Review whether the scoring formula penalizes "
                    "certain strategy types unfairly."
                ),
            )

        # ── Check 4: Execution failures ───────────────────────────────
        # Decision was fine but execution had failures
        if evaluation_result.execution_success_score < 1.0:
            exec_issues = [
                fp for fp in evaluation_result.failure_points
                if "Execution" in fp
            ]
            detected_issues.extend(exec_issues)

            if evaluation_result.execution_success_score < 0.5:
                return TraceDebugReport(
                    selected_strategy=decision_trace.selected_strategy,
                    rejected_strategies=decision_trace.rejected_strategies,
                    detected_issues=detected_issues or ["Execution success rate below 50%."],
                    root_cause=(
                        "The strategy selection was sound, but execution encountered "
                        "significant failures. The problem is in the execution layer, "
                        "not the decision layer."
                    ),
                    recommended_fix=(
                        "Review the execution trace for failed step details. "
                        "Check if tool implementations are unreliable or if "
                        "step dependencies are misconfigured."
                    ),
                )

        # ── Check 5: No major issue detected ─────────────────────────
        return TraceDebugReport(
            selected_strategy=decision_trace.selected_strategy,
            rejected_strategies=decision_trace.rejected_strategies,
            detected_issues=detected_issues or ["No issues detected."],
            root_cause="No failure detected — the decision and execution performed well.",
            recommended_fix="No fix needed. System is operating correctly.",
        )

    # -------------------------------------------------------------------
    # Private detection methods
    # -------------------------------------------------------------------

    @staticmethod
    def _check_constraint_violation(
        dt: DecisionTrace,
        ev: EvaluationResult,
        issues: list[str],
    ) -> bool:
        """Check if constraint adherence score indicates a violation."""
        if ev.constraint_adherence_score < 1.0:
            # Pull specific violation details from failure_points
            constraint_failures = [
                fp for fp in ev.failure_points
                if "Constraint violation" in fp
            ]
            issues.extend(constraint_failures or [
                "Constraint adherence score below 1.0 — possible filter bypass."
            ])
            return True
        return False

    @staticmethod
    def _check_wrong_selection(
        dt: DecisionTrace,
        ev: EvaluationResult,
        issues: list[str],
    ) -> bool:
        """Check if the selected strategy is not the highest-scoring."""
        if ev.decision_quality_score < 0.8 and dt.scores:
            best_name = max(dt.scores, key=dt.scores.get)
            best_score = dt.scores[best_name]
            selected_score = dt.scores.get(dt.selected_strategy, 0)
            issues.append(
                f"Suboptimal selection: '{dt.selected_strategy}' "
                f"(score={selected_score:.3f}) vs best '{best_name}' "
                f"(score={best_score:.3f})."
            )
            return True
        return False

    @staticmethod
    def _check_all_weak(
        dt: DecisionTrace,
        issues: list[str],
    ) -> bool:
        """Check if all strategy scores are below the weak threshold."""
        if not dt.scores:
            issues.append("No scores available to evaluate strategy quality.")
            return True

        best_score = max(dt.scores.values())
        if best_score < WEAK_SCORE_THRESHOLD:
            issues.append(
                f"Best strategy score ({best_score:.3f}) is below "
                f"quality threshold ({WEAK_SCORE_THRESHOLD}). "
                f"All strategies are weak."
            )
            return True
        return False
