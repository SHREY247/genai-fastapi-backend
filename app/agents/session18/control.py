"""
agents/session18/control.py
----------------------------
Session 18: Three-Level Control Hierarchy

Teaching note:
  Session 17 had a flat control policy:
    step evaluation → retry | skip | stop | continue

  Session 18 introduces a HIERARCHY of control levels:
    Level 1 — System-level  : stop  (overrides everything)
    Level 2 — Plan-level    : full_replan | branch_replan | local_replan
    Level 3 — Step-level    : retry | skip
    Level 4 — Default       : continue

  Decision precedence (evaluated top-to-bottom):
    1. stop conditions (replan limit exceeded, goal unreachable)
    2. full replan     (repeated failure pattern)
    3. branch replan   (strategy failed or severe dependency break)
    4. local replan    (single dependency broken, minor repair)
    5. step retry      (soft failure within retry budget)
    6. step skip       (soft failure exhausted retries)
    7. continue        (everything fine)

  The control function takes BOTH step and plan evaluations.
  Step evaluation alone is NOT sufficient to make the decision in Session 18.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Literal, Optional

from app.agents.session18.evaluator import StepEvaluation
from app.agents.session18.models import PlanEvaluation, ReplanDecision
from app.agents.session18.memory import ExecutionMemory


# ---------------------------------------------------------------------------
# Typed action literals
# ---------------------------------------------------------------------------

ActionType = Literal[
    "continue",
    "retry",
    "skip",
    "local_replan",
    "branch_replan",
    "full_replan",
    "stop",
]


@dataclass
class ControlDecision:
    """
    The unified decision object produced by the control layer.

    In Session 17, this only covered step-level actions.
    In Session 18, it covers the full hierarchy.

    Attributes:
        action:         What to do next.
        reason:         Human-readable explanation (for classroom display).
        target_step_id: For local replan, which step should be the repair point.
    """
    action:         ActionType
    reason:         str
    target_step_id: Optional[str] = None


# ---------------------------------------------------------------------------
# Guard constants — these can be overridden by the Orchestrator for demos
# ---------------------------------------------------------------------------

MAX_RETRIES_PER_STEP    = 1   # How many times a step may be retried before skip
MAX_TOTAL_REPLANS       = 3   # Maximum replan events allowed in one run
MAX_TOTAL_FAILURES      = 5   # Maximum cumulative step failures before hard stop


# ---------------------------------------------------------------------------
# Primary control function
# ---------------------------------------------------------------------------

def decide(
    step_evaluation: StepEvaluation,
    plan_evaluation: PlanEvaluation,
    memory: ExecutionMemory,
    max_retries: int = MAX_RETRIES_PER_STEP,
    max_replans: int = MAX_TOTAL_REPLANS,
) -> ControlDecision:
    """
    Apply the three-level control hierarchy and return a ControlDecision.

    Call this AFTER both the step evaluator and plan evaluator have run.

    Args:
        step_evaluation:  Verdict on the individual step that just ran.
        plan_evaluation:  Verdict on the current plan's ongoing validity.
        memory:           Execution memory (retry counts, replan count, etc.)
        max_retries:      Per-step retry budget (default 1).
        max_replans:      Total replan limit for this run (default 3).

    Returns:
        ControlDecision with the action and a human-readable reason.
    """

    step_id = step_evaluation.step_id
    retries  = memory.retry_count(step_id)

    # ──────────────────────────────────────────────────────────────────────
    # Level 1 — System-level STOP conditions
    # These override everything.  Once triggered, no recovery is attempted.
    # ──────────────────────────────────────────────────────────────────────

    # 1a. Replan limit exceeded
    if memory.replan_count >= max_replans:
        return ControlDecision(
            action="stop",
            reason=(
                f"System-level stop: replan limit reached "
                f"({memory.replan_count}/{max_replans}). "
                f"No further replanning allowed."
            ),
        )

    # 1b. Goal is no longer reachable (even replanning won't help)
    if not plan_evaluation.goal_still_reachable:
        return ControlDecision(
            action="stop",
            reason=(
                f"System-level stop: goal is no longer reachable. "
                f"Plan evaluator says: {plan_evaluation.explanation}"
            ),
        )

    # ──────────────────────────────────────────────────────────────────────
    # Level 2 — Plan-level REPLAN conditions
    # Check from most severe (full) to least severe (local).
    # ──────────────────────────────────────────────────────────────────────

    if plan_evaluation.requires_replan:

        # Priority: scope="full" > repeated_failure > strategy_failed/branch_scope > dependency_broken/local_scope

        # 2a. Explicit full replan scope (includes Rule 1: critical step + downstream)
        if plan_evaluation.replan_scope == "full" or plan_evaluation.repeated_failure_pattern:
            return ControlDecision(
                action="full_replan",
                reason=(
                    f"Plan-level full replan: "
                    f"{'repeated failure pattern' if plan_evaluation.repeated_failure_pattern else 'full scope triggered'}. "
                    f"{plan_evaluation.explanation}"
                ),
                target_step_id=step_id,
            )

        # 2b. Strategy failed OR explicit branch scope → branch replan
        if plan_evaluation.strategy_failed or plan_evaluation.replan_scope == "branch":
            return ControlDecision(
                action="branch_replan",
                reason=(
                    f"Plan-level branch replan: "
                    f"{'strategy failed' if plan_evaluation.strategy_failed else 'branch scope'}. "
                    f"{plan_evaluation.explanation}"
                ),
                target_step_id=step_id,
            )

        # 2c. Dependency broken (without full/branch scope) → local replan
        if plan_evaluation.dependency_broken or plan_evaluation.replan_scope == "local":
            return ControlDecision(
                action="local_replan",
                reason=(
                    f"Plan-level local replan: dependency broken at '{step_id}'. "
                    f"{plan_evaluation.explanation}"
                ),
                target_step_id=step_id,
            )

        # 2d. Fallback — requires_replan but scope unrecognised
        return ControlDecision(
            action="full_replan",
            reason=f"Plan-level full replan (fallback): {plan_evaluation.explanation}",
            target_step_id=step_id,
        )

    # ──────────────────────────────────────────────────────────────────────
    # Level 3 — Step-level RETRY / SKIP
    # Only reached when the plan is still valid.
    # ──────────────────────────────────────────────────────────────────────

    if not step_evaluation.is_successful:

        # 3a. Step failed (non-critical) and still within retry budget → retry
        if not step_evaluation.is_critical and retries < max_retries:
            return ControlDecision(
                action="retry",
                reason=(
                    f"Step-level retry: '{step_id}' soft failure (score={step_evaluation.score:.1f}). "
                    f"Retry {retries + 1}/{max_retries}."
                ),
            )

        # 3b. Out of retries → skip this step
        return ControlDecision(
            action="skip",
            reason=(
                f"Step-level skip: '{step_id}' exceeded retry budget "
                f"({retries}/{max_retries}) or had critical failure with no downstream. "
                f"Skipping and continuing."
            ),
        )

    # ──────────────────────────────────────────────────────────────────────
    # Level 4 — Default: step succeeded, plan valid → continue
    # ──────────────────────────────────────────────────────────────────────

    return ControlDecision(
        action="continue",
        reason=(
            f"'{step_id}' succeeded (score=1.0). "
            f"Plan valid. Proceeding to next step."
        ),
    )
