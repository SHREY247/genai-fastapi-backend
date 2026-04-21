"""
agents/session18/memory.py
--------------------------
Session 18: Execution Memory — Extended for Plan-Level State

Teaching note:
  Session 17 ExecutionMemory tracked:
    - retry_count per step
    - past evaluations per step
    - last failure reason per step

  Session 18 EXTENDS this with plan-level tracking:
    - replan_count        : how many times we've replanned this run
    - replan_history      : list of PlanRevision objects (what changed, why)
    - invalidated_step_ids: steps that triggered plan invalidation
    - last_plan_hash      : fingerprint of the most recent plan (loop detection)

  The loop guard works like this:
    After every replan, we compute a hash of the new plan's step IDs and
    descriptions.  If this hash matches the previous plan's hash, the replan
    produced the SAME plan — we are in an infinite loop and must stop.

  Design: The memory object is owned by the Orchestrator.
  Only the Orchestrator reads and writes it.
  Agents (Planner, Executor, Evaluator) never touch it.
"""

from __future__ import annotations
import hashlib
import json
from dataclasses import dataclass, field
from typing import Optional, List, TYPE_CHECKING

if TYPE_CHECKING:
    from app.agents.session18.models import PlanRevision, Plan


# ---------------------------------------------------------------------------
# Per-step runtime state (same as Session 17 StepMemory, kept identical)
# ---------------------------------------------------------------------------

@dataclass
class StepMemory:
    """
    Holds the control-relevant runtime state for a single pipeline step.

    Attributes:
        step_id:        Matches PlanStep.step_id (e.g. "step_1").
        retry_count:    How many times this step has been retried.
        past_evals:     All StepEvaluation objects in order.
        failure_reason: The most recent failure message. None = success.
    """
    step_id:        str
    retry_count:    int          = 0
    past_evals:     list         = field(default_factory=list)
    failure_reason: Optional[str] = None


# ---------------------------------------------------------------------------
# ExecutionMemory — extended for plan-level tracking
# ---------------------------------------------------------------------------

class ExecutionMemory:
    """
    Tracks both step-level and plan-level state for a single orchestration run.

    Created fresh by the Orchestrator at the start of run().
    Updated after every step evaluation AND after every replan.

    Step-level API (same as Session 17):
        get(step_id)                  → StepMemory
        record_eval(step_id, eval)    → store evaluation
        increment_retry(step_id)      → bump retry counter
        retry_count(step_id)          → current retry count
        last_failure(step_id)         → last failure reason

    Plan-level API (NEW in Session 18):
        record_replan(revision)       → store a PlanRevision
        mark_step_invalidated(step_id)→ flag a step as having caused invalidation
        update_plan_hash(plan)        → compute and store the plan fingerprint
        is_plan_loop(plan)            → True if this plan was seen before
        replan_count                  → property: how many replans so far

    Diagnostic:
        summary()                     → human-readable snapshot of all state
    """

    def __init__(self) -> None:
        # Step-level store (same structure as Session 17)
        self._step_store: dict[str, StepMemory] = {}

        # Plan-level state (NEW)
        self._replan_history: List[object] = []      # List[PlanRevision]
        self._invalidated_step_ids: List[str] = []
        self._last_plan_hash: Optional[str] = None

    # ------------------------------------------------------------------
    # Step-level methods (compatible with Session 17)
    # ------------------------------------------------------------------

    def get(self, step_id: str) -> StepMemory:
        """Return (or create) the StepMemory for step_id."""
        if step_id not in self._step_store:
            self._step_store[step_id] = StepMemory(step_id=step_id)
        return self._step_store[step_id]

    def record_eval(self, step_id: str, evaluation) -> None:
        """
        Store a StepEvaluation and update failure reason.
        Identical behaviour to Session 17.
        """
        mem = self.get(step_id)
        mem.past_evals.append(evaluation)

        if not evaluation.is_successful:
            mem.failure_reason = evaluation.feedback
        else:
            mem.failure_reason = None   # Clear on success

    def increment_retry(self, step_id: str) -> None:
        """Bump the retry counter for a step by 1."""
        self.get(step_id).retry_count += 1

    def retry_count(self, step_id: str) -> int:
        """Return how many retries have been attempted for step_id."""
        return self.get(step_id).retry_count

    def last_failure(self, step_id: str) -> Optional[str]:
        """Return the last failure reason for step_id, or None."""
        return self.get(step_id).failure_reason

    # ------------------------------------------------------------------
    # Plan-level methods (NEW in Session 18)
    # ------------------------------------------------------------------

    def record_replan(self, revision) -> None:
        """
        Store a PlanRevision describing what changed and why.
        Called by the Orchestrator after every successful replan.

        Args:
            revision: A PlanRevision dataclass instance.
        """
        self._replan_history.append(revision)

    def mark_step_invalidated(self, step_id: str) -> None:
        """
        Flag a step as having contributed to plan invalidation.
        Used in the plan evaluation and replan summaries.
        """
        if step_id not in self._invalidated_step_ids:
            self._invalidated_step_ids.append(step_id)

    def update_plan_hash(self, plan) -> str:
        """
        Compute a deterministic fingerprint of the plan and store it.

        The fingerprint is based on the ordered list of (step_id, tool_name,
        description) tuples.  Two plans with identical steps and descriptions
        get the same hash — this is how we detect replanning loops.

        Returns:
            The new hash string (also stored internally).
        """
        plan_repr = json.dumps(
            [
                {
                    "step_id": s.step_id,
                    "tool_name": s.tool_name,
                    "description": s.description,
                }
                for s in plan.steps
            ],
            sort_keys=True,
        )
        new_hash = hashlib.md5(plan_repr.encode()).hexdigest()[:12]
        self._last_plan_hash = new_hash
        return new_hash

    def is_plan_loop(self, plan) -> bool:
        """
        Return True if the given plan is identical to the one stored in memory.

        Teaching note:
          This is the loop guard.  After a replan, we call this BEFORE
          adopting the new plan.  If the hash matches, the replan
          produced the same plan we already tried — we must stop.
        """
        if self._last_plan_hash is None:
            # No previous plan stored yet — not a loop
            return False
        plan_repr = json.dumps(
            [
                {
                    "step_id": s.step_id,
                    "tool_name": s.tool_name,
                    "description": s.description,
                }
                for s in plan.steps
            ],
            sort_keys=True,
        )
        candidate_hash = hashlib.md5(plan_repr.encode()).hexdigest()[:12]
        return candidate_hash == self._last_plan_hash

    @property
    def replan_count(self) -> int:
        """How many replans have happened in this run."""
        return len(self._replan_history)

    @property
    def replan_history(self) -> list:
        """Read-only view of the replan history list."""
        return list(self._replan_history)

    @property
    def invalidated_step_ids(self) -> List[str]:
        """Read-only list of step IDs that caused plan invalidation."""
        return list(self._invalidated_step_ids)

    # ------------------------------------------------------------------
    # Diagnostics — for CLI display and classroom explanation
    # ------------------------------------------------------------------

    def summary(self) -> str:
        """
        Return a human-readable snapshot of ALL tracked state.
        Called by playground.py for post-run display.
        """
        lines = ["  ── Step-level memory ──────────────────────────────────"]

        if not self._step_store:
            lines.append("    (no steps tracked)")
        else:
            for step_id, mem in self._step_store.items():
                evals_summary = ", ".join(
                    f"score={e.score:.1f}" for e in mem.past_evals
                ) or "none"
                lines.append(
                    f"    {step_id:<20} retries={mem.retry_count}  "
                    f"evals=[{evals_summary}]  "
                    f"last_failure={mem.failure_reason or 'None'}"
                )

        lines.append("  ── Plan-level memory ───────────────────────────────")
        lines.append(f"    replan_count        : {self.replan_count}")
        lines.append(
            f"    invalidated_steps   : {self._invalidated_step_ids or 'none'}"
        )
        lines.append(
            f"    last_plan_hash      : {self._last_plan_hash or 'none'}"
        )

        if self._replan_history:
            lines.append("    replan_history:")
            for i, rev in enumerate(self._replan_history, 1):
                lines.append(
                    f"      [{i}] {rev.revision_type} replan — {rev.revision_reason}"
                )
                lines.append(
                    f"           changed: {rev.changed_steps}"
                )
        else:
            lines.append("    replan_history      : (none)")

        return "\n".join(lines)
