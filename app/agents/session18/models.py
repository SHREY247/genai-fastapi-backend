"""
agents/session18/models.py
--------------------------
Session 18: Typed Models for Plan-Level Intelligence

This file defines the NEW model types introduced in Session 18.

Teaching note:
  Session 15 introduced: PlanStep, Plan, ExecutionResult, FinalResponse
  Session 16 introduced: StepTrace, ExecutionTrace
  Session 16 introduced: StepEvaluation
  Session 17 introduced: ControlDecision

  Session 18 adds PLAN-level counterparts to those step-level types:
    • PlanEvaluation   ↔  StepEvaluation  (but for the whole plan)
    • PlanState        ↔  (validity snapshot of the current plan)
    • PlanRevision     ↔  (record of what changed when we replanned)
    • ReplanDecision   ↔  ControlDecision (but at the plan level)

  Separation is intentional — step-level and plan-level concerns
  should remain distinct even though they interact.

We import and re-export Session 16/17 types so callers only need
to import from session18.models.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, List


# ---------------------------------------------------------------------------
# Re-export upstream types so session18 code stays self-contained
# ---------------------------------------------------------------------------

from app.agents.session15.models import (   # noqa: F401
    Plan,
    PlanStep,
    ExecutionResult,
    FinalResponse,
)
from app.agents.session16.models import (   # noqa: F401
    StepTrace,
    ExecutionTrace,
)
from app.agents.session16.evaluation import StepEvaluation  # noqa: F401
from app.agents.session17.control import ControlDecision    # noqa: F401


# ---------------------------------------------------------------------------
# PlanEvaluation — the scored verdict on the CURRENT PLAN after a step result
# ---------------------------------------------------------------------------

@dataclass
class PlanEvaluation:
    """
    Represents whether the current plan is still viable after executing a step.

    The PlanEvaluator produces this after each step.  The Orchestrator uses it
    to decide whether to continue, replan, or stop.

    Attributes:
        goal_still_reachable:    Can we still reach the original goal?
                                 False ⇒ hard stop, replanning won't help.
        dependency_broken:       A critical step failed and downstream steps
                                 depend on its output.
        strategy_failed:         The approach itself is wrong (e.g. scraping
                                 returns garbage), not just one bad step.
        repeated_failure_pattern: The same step keeps failing beyond threshold.
        requires_replan:         True if ANY of the above problems exist AND
                                 replanning might help.
        replan_scope:            How much of the plan needs revision:
                                  "local"  — fix one nearby step
                                  "branch" — replace current step onwards
                                  "full"   — discard and start over
                                  None     — no replan needed
        explanation:             Human-readable summary for classroom display.
    """
    goal_still_reachable:     bool
    dependency_broken:        bool
    strategy_failed:          bool
    repeated_failure_pattern: bool
    requires_replan:          bool
    replan_scope:             Optional[str] = None   # "local" | "branch" | "full" | None
    explanation:              str = ""


# ---------------------------------------------------------------------------
# PlanState — a snapshot of current plan validity at any point in time
# ---------------------------------------------------------------------------

@dataclass
class PlanState:
    """
    A lightweight snapshot of plan validity.

    Used by the Orchestrator to track whether the plan it is executing
    is still considered valid.  Updated after every PlanEvaluation.

    Attributes:
        is_valid:             True if the plan can still produce the goal.
        confidence:           Float 0.0–1.0 expressing certainty in validity.
                              1.0 = fully valid, 0.0 = definitely broken.
        invalidation_reason:  Why the plan was invalidated (if is_valid=False).
        affected_step_ids:    Which steps triggered the invalidation.
    """
    is_valid:             bool
    confidence:           float             # 0.0 – 1.0
    invalidation_reason:  Optional[str]     = None
    affected_step_ids:    List[str]         = field(default_factory=list)


# ---------------------------------------------------------------------------
# PlanRevision — a record of HOW the plan changed during replanning
# ---------------------------------------------------------------------------

@dataclass
class PlanRevision:
    """
    Captures the before-and-after of a single replan event.

    Stored in ExecutionMemory so we can detect loops and explain
    what the system did during a classroom walkthrough.

    Attributes:
        old_plan_id:     Hash/fingerprint of the plan BEFORE revision.
        new_plan_id:     Hash/fingerprint of the plan AFTER revision.
        revision_type:   "local" | "branch" | "full"
        revision_reason: Why this replan was triggered.
        changed_steps:   Step IDs that were added, removed, or replaced.
    """
    old_plan_id:     str
    new_plan_id:     str
    revision_type:   str          # "local" | "branch" | "full"
    revision_reason: str
    changed_steps:   List[str]    = field(default_factory=list)


# ---------------------------------------------------------------------------
# ReplanDecision — the plan-level control action (mirrors ControlDecision)
# ---------------------------------------------------------------------------

@dataclass
class ReplanDecision:
    """
    The decision about WHAT to do at the plan level.

    Produced by the upgraded control layer after a PlanEvaluation.
    The Orchestrator reads this to decide whether to continue, replan,
    or stop entirely.

    Attributes:
        action:         What to do:
                          "none"          — plan is fine, keep going
                          "local_replan"  — fix one step near the failure
                          "branch_replan" — replace remaining steps from here
                          "full_replan"   — discard plan, regenerate entirely
                          "stop"          — goal unreachable, terminate
        reason:         Human-readable explanation of the decision.
        target_step_id: For local/branch replans, which step is the pivot.
                        None for full replan or stop.
    """
    action:         str           # "none" | "local_replan" | "branch_replan" | "full_replan" | "stop"
    reason:         str
    target_step_id: Optional[str] = None
