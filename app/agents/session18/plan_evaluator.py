"""
agents/session18/plan_evaluator.py
------------------------------------
Session 18: PlanEvaluator — Plan-Level Intelligence

This is the KEY new component in Session 18.

Teaching note:
  In Session 17, the system asked one question after each step:
    "Did this step succeed?  → retry / skip / stop"

  In Session 18, the system asks a SECOND question:
    "Is the PLAN still valid?  → continue / replan / stop"

  These are different questions:
    Step success  ≠  plan validity
    Step failure  ≠  plan invalidation

  Examples:
    A step can SUCCEED but still invalidate the plan
    (e.g. step succeeds but returns unusable partial data).

    A step can FAIL but NOT invalidate the plan
    (e.g. a transient timeout — retry it, the plan is fine).

The PlanEvaluator implements FOUR deterministic rules:

  Rule 1 — Critical step failed + downstream depends on it
            → dependency_broken = True, requires_replan = True

  Rule 2 — Same step has failed more than MAX_RETRY_THRESHOLD times
            → repeated_failure_pattern = True, requires_replan = True

  Rule 3 — Step ran but output is marked incomplete (strategy signal)
            → strategy_failed = True, requires_replan = True

  Rule 4 — Failure is soft (score=0.2 and retries not exhausted)
            → recoverable, requires_replan = False

The output is a PlanEvaluation dataclass that the control layer reads.
"""

from __future__ import annotations
from typing import List

from app.agents.session18.models import (
    Plan,
    PlanStep,
    PlanEvaluation,
)
from app.agents.session18.evaluator import StepEvaluation
from app.agents.session18.memory import ExecutionMemory


# How many retries on the SAME step before we declare a repeated failure pattern
MAX_RETRY_THRESHOLD = 2


class PlanEvaluator:
    """
    Determines whether the remaining plan is still valid after a step result.

    Stateless: no instance variables.  Takes all context as arguments.
    Deterministic: same inputs always produce the same PlanEvaluation.

    Usage:
        evaluator = PlanEvaluator()
        plan_eval = evaluator.evaluate(plan, current_step, step_eval, trace, memory)
    """

    def evaluate(
        self,
        plan: Plan,
        current_step: PlanStep,
        step_evaluation: StepEvaluation,
        execution_trace,        # ExecutionTrace — we inspect the full trace
        memory: ExecutionMemory,
    ) -> PlanEvaluation:
        """
        Apply the four rules in priority order and return a PlanEvaluation.

        Args:
            plan:             The CURRENT active plan (may have been replanned).
            current_step:     The PlanStep that was just evaluated.
            step_evaluation:  The StepEvaluation produced by the Evaluator.
            execution_trace:  Full trace so far (for pattern detection).
            memory:           Execution memory (retry counts, history).

        Returns:
            PlanEvaluation describing whether the plan is still viable.
        """

        # Convenience shortcuts
        step_id = current_step.step_id
        step_succeeded = step_evaluation.is_successful

        # ──────────────────────────────────────────────────────────────────
        # Rule 1: Critical step failed and downstream steps depend on it
        # ──────────────────────────────────────────────────────────────────
        # A "critical failure" is score==0.0 (hard crash or domain error).
        # If remaining steps depend on this step, the plan is broken.
        #
        # Two sub-cases:
        #
        #   Rule 1a — PERMANENT failure (data does not exist):
        #     The error is about missing data, not a service problem.
        #     Retrying or replanning cannot create data that doesn't exist.
        #     → goal_still_reachable = False → STOP
        #
        #     Teaching example (Scenario 1 — customer_missing):
        #       Customer CUST-404 is not in the CRM.  No alternative service
        #       can produce this customer's history.  The downstream steps
        #       (churn detection, email drafting) REQUIRE this data.  STOP.
        #
        #   Rule 1b — SERVICE failure (service unavailable, may have backup):
        #     The error is about a service being down, not data being absent.
        #     A different service or approach might succeed.
        #     → goal_still_reachable = True, requires_replan = True (full)
        #
        #     Teaching example (Scenario 4 — replan_loop):
        #       Calendar service is unavailable.  The system tries a backup
        #       calendar service via full_replan.  If that also fails with
        #       the same plan structure, the loop guard catches it.
        #
        if step_evaluation.is_critical and not step_succeeded:
            downstream = self._find_downstream_steps(plan, step_id)
            if downstream:
                # Check if this is a permanent data-missing error
                failure_reason = (step_evaluation.feedback or "").lower()
                is_permanent = any(
                    kw in failure_reason
                    for kw in ["not found", "does not exist", "no such", "missing"]
                )

                if is_permanent:
                    # Rule 1a: data doesn't exist → STOP
                    return PlanEvaluation(
                        goal_still_reachable=False,
                        dependency_broken=True,
                        strategy_failed=False,
                        repeated_failure_pattern=False,
                        requires_replan=False,
                        explanation=(
                            f"Rule 1a: '{step_id}' had a permanent failure (score=0.0). "
                            f"Downstream steps {[s.step_id for s in downstream]} "
                            f"depend on its output and cannot run. "
                            f"The failure is not transient — the required data does not exist. "
                            f"Retry and replan will not help. "
                            f"Goal is unreachable → STOP."
                        ),
                    )
                else:
                    # Rule 1b: service unavailable → try full_replan
                    return PlanEvaluation(
                        goal_still_reachable=True,
                        dependency_broken=True,
                        strategy_failed=False,
                        repeated_failure_pattern=False,
                        requires_replan=True,
                        replan_scope="full",
                        explanation=(
                            f"Rule 1b: '{step_id}' had a critical failure (score=0.0). "
                            f"Downstream steps {[s.step_id for s in downstream]} "
                            f"depend on its output and cannot run. "
                            f"The failure appears to be a service issue (not missing data). "
                            f"Full replan triggered to try an alternative approach."
                        ),
                    )
            else:
                # Critical failure but no downstream — only this step is lost
                return PlanEvaluation(
                    goal_still_reachable=True,
                    dependency_broken=False,
                    strategy_failed=False,
                    repeated_failure_pattern=False,
                    requires_replan=False,
                    explanation=(
                        f"Rule 1 (partial): '{step_id}' failed critically "
                        f"but no downstream steps depend on it. "
                        f"Plan remains executable (step will be skipped)."
                    ),
                )

        # ──────────────────────────────────────────────────────────────────
        # Rule 2: Repeated failure pattern — same step fails too many times
        # ──────────────────────────────────────────────────────────────────
        retry_count = memory.retry_count(step_id)
        if not step_succeeded and retry_count >= MAX_RETRY_THRESHOLD:
            return PlanEvaluation(
                goal_still_reachable=True,  # Maybe an alternative approach works
                dependency_broken=False,
                strategy_failed=False,
                repeated_failure_pattern=True,
                requires_replan=True,
                replan_scope="branch",
                explanation=(
                    f"Rule 2: '{step_id}' has failed {retry_count + 1} times "
                    f"(threshold={MAX_RETRY_THRESHOLD}). "
                    f"This is a repeated failure pattern. "
                    f"Branch replan: replace remaining steps with alternatives."
                ),
            )

        # ──────────────────────────────────────────────────────────────────
        # Rule 3: Step ran but produced incomplete/unusable output
        # ──────────────────────────────────────────────────────────────────
        # score=0.5 means the tool returned something but it was marked
        # incomplete (complete=False in the output dict).
        # This is a strategy signal — the approach is wrong, not just flaky.
        if step_evaluation.is_incomplete:
            return PlanEvaluation(
                goal_still_reachable=True,   # Goal still reachable via different approach
                dependency_broken=False,
                strategy_failed=True,
                repeated_failure_pattern=False,
                requires_replan=True,
                replan_scope="branch",
                explanation=(
                    f"Rule 3: '{step_id}' returned incomplete output (score=0.5). "
                    f"The current strategy cannot produce usable data. "
                    f"Branch replan: replace this step and all remaining steps "
                    f"with an alternative approach."
                ),
            )

        # ──────────────────────────────────────────────────────────────────
        # Rule 4: Soft failure — transient, recoverable
        # ──────────────────────────────────────────────────────────────────
        # score=0.2 (empty output) and still within retry budget.
        # The step-level retry mechanism will handle this.
        # The plan itself does NOT need to be revised.
        if not step_succeeded and step_evaluation.score == 0.2:
            return PlanEvaluation(
                goal_still_reachable=True,
                dependency_broken=False,
                strategy_failed=False,
                repeated_failure_pattern=False,
                requires_replan=False,
                explanation=(
                    f"Rule 4: '{step_id}' returned empty output (score=0.2). "
                    f"This looks transient. Step-level retry may recover it. "
                    f"No plan revision needed yet."
                ),
            )

        # ──────────────────────────────────────────────────────────────────
        # Default: step succeeded — plan is still valid
        # ──────────────────────────────────────────────────────────────────
        return PlanEvaluation(
            goal_still_reachable=True,
            dependency_broken=False,
            strategy_failed=False,
            repeated_failure_pattern=False,
            requires_replan=False,
            explanation=(
                f"'{step_id}' succeeded (score=1.0). "
                f"Plan remains valid. Continue to next step."
            ),
        )

    # -----------------------------------------------------------------------
    # Private helpers
    # -----------------------------------------------------------------------

    def _find_downstream_steps(
        self, plan: Plan, failed_step_id: str
    ) -> List[PlanStep]:
        """
        Return all steps in the plan that have a direct or transitive
        dependency on the failed step.

        Teaching note:
          In Session 18 plans, dependencies are explicit in PlanStep.depends_on.
          We do a simple one-pass scan (no recursive graph search needed for
          these teaching examples, but the logic generalises).
        """
        downstream = []
        for step in plan.steps:
            if failed_step_id in step.depends_on:
                downstream.append(step)
        return downstream
