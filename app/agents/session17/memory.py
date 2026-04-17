"""
agents/session17/memory.py
--------------------------
Session 17: Execution Memory

Tracks the per-step runtime state that the control policy uses to decide
what to do after each evaluation.

Design principles:
  - In-memory only.  No external DB, no vector store, no embeddings.
  - Owned by the Orchestrator.  Created fresh for each run() call.
  - Agents (Planner, Executor, Validator, Evaluator) never touch memory.
    Only the Orchestrator reads and writes it.

State tracked per step_id:
  retry_count   : how many times this step has been retried so far.
  past_evals    : list of StepEvaluation objects received for this step.
  failure_reason: last failure message seen (None if step has not failed).

Teaching note:
  In Session 17, "memory" does NOT mean long-term semantic memory.
  It simply means: "what do I know about this step so far in this run?"
  That knowledge is what makes retry/skip/stop decisions possible.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional


# ---------------------------------------------------------------------------
# Per-step runtime state
# ---------------------------------------------------------------------------

@dataclass
class StepMemory:
    """
    Holds the control-relevant runtime state for a single pipeline step.

    Attributes:
        step_id:        Matches PlanStep.step_id (e.g. "step_1").
        retry_count:    How many times this step has been retried.
                        0 means the step ran once (initial) but not yet retried.
        past_evals:     All StepEvaluation objects received for this step,
                        in order (initial run first, then retry evals).
        failure_reason: The most recent failure message.  None = step succeeded.
    """
    step_id:        str
    retry_count:    int          = 0
    past_evals:     list         = field(default_factory=list)
    failure_reason: Optional[str] = None


# ---------------------------------------------------------------------------
# Execution Memory — one per orchestration run
# ---------------------------------------------------------------------------

class ExecutionMemory:
    """
    Tracks per-step state for a single orchestration run.

    Created fresh by the Orchestrator at the start of run().
    Updated after every evaluation, before every control decision.

    Public API:
        get(step_id)                  → StepMemory (created on first access)
        record_eval(step_id, eval)    → store an evaluation; update failure state
        increment_retry(step_id)      → bump the retry counter for a step
        retry_count(step_id)          → current retry count (int)
        last_failure(step_id)         → last failure reason string, or None
        summary()                     → string snapshot of all tracked steps
    """

    def __init__(self) -> None:
        # Internal store: step_id → StepMemory
        self._store: dict[str, StepMemory] = {}

    # ------------------------------------------------------------------
    # Internal: ensure a StepMemory exists for the given step_id
    # ------------------------------------------------------------------

    def get(self, step_id: str) -> StepMemory:
        """Return (or create) the StepMemory for step_id."""
        if step_id not in self._store:
            self._store[step_id] = StepMemory(step_id=step_id)
        return self._store[step_id]

    # ------------------------------------------------------------------
    # Write methods — called by the Orchestrator
    # ------------------------------------------------------------------

    def record_eval(self, step_id: str, evaluation) -> None:
        """
        Store a StepEvaluation and update the failure reason if the
        step did not succeed.

        Args:
            step_id:    The step this evaluation belongs to.
            evaluation: A StepEvaluation object (from session16/evaluation.py).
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

    # ------------------------------------------------------------------
    # Read methods — called by the control policy
    # ------------------------------------------------------------------

    def retry_count(self, step_id: str) -> int:
        """Return how many retries have been attempted for step_id."""
        return self.get(step_id).retry_count

    def last_failure(self, step_id: str) -> Optional[str]:
        """Return the last failure reason for step_id, or None."""
        return self.get(step_id).failure_reason

    # ------------------------------------------------------------------
    # Diagnostics — for cli display and teaching
    # ------------------------------------------------------------------

    def summary(self) -> str:
        """
        Return a human-readable snapshot of all tracked steps.
        Used by playground.py for post-run display.
        """
        if not self._store:
            return "  (no steps tracked)"

        lines = []
        for step_id, mem in self._store.items():
            evals_summary = ", ".join(
                f"score={e.score:.1f}" for e in mem.past_evals
            ) or "none"
            lines.append(
                f"  {step_id:<20} retries={mem.retry_count}  "
                f"evals=[{evals_summary}]  "
                f"last_failure={mem.failure_reason or 'None'}"
            )
        return "\n".join(lines)
