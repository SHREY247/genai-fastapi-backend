"""
agents/session18/orchestrator.py
----------------------------------
Session 18: Orchestrator with Plan-Level Intelligence

This is the main upgrade over Session 17.

Session 17 loop (per step):
  execute → trace → evaluate step → update memory → control → continue

Session 18 loop (per step):
  execute → trace → evaluate step → update memory
         → evaluate PLAN → decide (3-level) → replan if needed → continue

New concepts:
  • PlanEvaluator      — consulted after every step evaluation
  • ReplanEngine       — called when control says local/branch/full_replan
  • Loop guard         — plan hashing prevents replan → same plan → loop
  • MAX_RETRIES_PER_STEP, MAX_TOTAL_REPLANS — configurable hard limits

The Orchestrator is the ONLY place that:
  - holds the active plan reference (mutated by replanning)
  - writes to ExecutionMemory
  - calls the control function
  - calls the replan engine
  - advances (or resets) the step index

Every other component (Evaluator, PlanEvaluator, ReplanEngine, Control)
is stateless and receives all its context as arguments.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional

from app.agents.session18.models import (
    Plan,
    PlanStep,
    ExecutionResult,
    FinalResponse,
    StepTrace,
    ExecutionTrace,
    PlanRevision,
)
from app.agents.session18.evaluator import Evaluator, StepEvaluation
from app.agents.session18.plan_evaluator import PlanEvaluator
from app.agents.session18.memory import ExecutionMemory
from app.agents.session18.control import ControlDecision, decide
from app.agents.session18.replan_engine import ReplanEngine
from app.agents.session18.executor import ExecutorAgent, TOOL_REGISTRY
from app.agents.session18.planner import print_plan


# ---------------------------------------------------------------------------
# Run result — returned to playground.py
# ---------------------------------------------------------------------------

@dataclass
class RunResult:
    """
    The full result of one orchestration run.

    Attributes:
        success:         Overall success flag.
        goal:            The original user goal.
        final_plan:      The plan that was active when the run ended.
        execution_trace: All StepTrace objects, in order.
        memory:          Full execution memory for this run.
        final_output:    The last successful tool output, or empty dict.
        stop_reason:     Why the run stopped (if success=False).
        replan_count:    How many times replanning occurred.
    """
    success:         bool
    goal:            str
    final_plan:      Plan
    execution_trace: ExecutionTrace
    memory:          ExecutionMemory
    final_output:    dict             = field(default_factory=dict)
    stop_reason:     Optional[str]    = None
    replan_count:    int              = 0


# ---------------------------------------------------------------------------
# Print helpers — classroom-friendly console output
# ---------------------------------------------------------------------------

_W = 70   # Console width

def _divider(c: str = "─") -> None:
    print(c * _W)

def _section(tag: str, msg: str) -> None:
    print(f"  [{tag}] {msg}")

def _indent(text: str, spaces: int = 6) -> None:
    for line in str(text).strip().splitlines():
        print(" " * spaces + line)


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

class Orchestrator:
    """
    Runs a plan through the Session 18 execute → evaluate → replan loop.

    The Orchestrator owns:
      - The active plan (updated after each replan)
      - The step index (reset or advanced after each control decision)
      - The execution memory

    All stateless components (Evaluator, PlanEvaluator, ReplanEngine,
    control.decide) are injected or instantiated fresh per run.
    """

    def __init__(
        self,
        max_retries_per_step: int = 1,
        max_total_replans:    int = 3,
    ) -> None:
        self.evaluator       = Evaluator()
        self.plan_evaluator  = PlanEvaluator()
        self.replan_engine   = ReplanEngine()
        self.executor        = ExecutorAgent()
        self.max_retries     = max_retries_per_step
        self.max_replans     = max_total_replans

    def run(self, plan: Plan, tool_registry: dict) -> RunResult:
        """
        Execute the plan with the Session 18 control loop.

        Args:
            plan:          The initial plan (from planner.py).
            tool_registry: Dict mapping tool_name → callable.
                           Injected here so each scenario can provide its own tools.

        Returns:
            RunResult with the full trace, memory, and outcome.
        """
        # Inject the scenario's tools into the executor's registry
        TOOL_REGISTRY.clear()
        TOOL_REGISTRY.update(tool_registry)

        memory         = ExecutionMemory()
        execution_trace = ExecutionTrace()
        prior_results: dict[str, ExecutionResult] = {}
        failed_step_ids: set[str] = set()
        last_successful_output: dict = {}

        # Store the initial plan hash BEFORE the first step
        memory.update_plan_hash(plan)

        _divider("═")
        print(f"  ORCHESTRATOR — Goal: {plan.user_query}")
        _divider("═")
        print_plan(plan, label="INITIAL PLAN")

        step_idx = 0

        # ──────────────────────────────────────────────────────────────
        # Main loop: advance through steps, handle replans mid-run
        # ──────────────────────────────────────────────────────────────
        while step_idx < len(plan.steps):
            step = plan.steps[step_idx]

            print()
            _divider()
            retries = memory.retry_count(step.step_id)
            attempt = f" (retry {retries})" if retries > 0 else ""
            _section("EXECUTE", f"{step.step_id}{attempt} — tool={step.tool_name}")
            _indent(step.description)

            # ── Dependency check ──────────────────────────────────────
            # If a step this one depends on has failed, skip it immediately.
            blocked_by = [d for d in step.depends_on if d in failed_step_ids]
            if blocked_by:
                _section("BLOCKED", f"Dependency {blocked_by} failed — skipping step")
                skip_result = ExecutionResult(
                    step_id=step.step_id,
                    step_type=step.step_type,
                    success=False,
                    tool_name=step.tool_name,
                    input={},
                    output={},
                    error=f"Blocked by failed dependency: {blocked_by}",
                )
                failed_step_ids.add(step.step_id)
                # Create a minimal trace for the blocked step
                blocked_trace = StepTrace(
                    step_id=step.step_id,
                    input_data={},
                    output_data=None,
                    status="failed",
                    error=skip_result.error,
                )
                execution_trace.append(blocked_trace)
                # Evaluate and update memory for blocked step
                step_eval = self.evaluator.evaluate_step(blocked_trace)
                memory.record_eval(step.step_id, step_eval)
                step_idx += 1
                continue

            # ── Execute ───────────────────────────────────────────────
            result: ExecutionResult = self.executor.execute(step, prior_results)
            prior_results[step.step_id] = result

            # Update last known good output
            if result.success and result.output:
                last_successful_output = result.output

            _section("RESULT", f"success={result.success}")
            if result.output:
                _indent(str(result.output)[:200])
            if result.error:
                _indent(f"error: {result.error}")

            # ── Build StepTrace ───────────────────────────────────────
            # Always pass output_data as-is (even on failure) so the
            # evaluator can distinguish:
            #   None   → tool returned nothing (hard crash → score 0.0)
            #   {}     → empty dict (soft failure → score 0.2, retry eligible)
            #   {"error": ...} → domain error (score 0.0, is_critical=True)
            #   {"complete": False, ...} → incomplete output (score 0.5, strategy signal)
            step_trace = StepTrace(
                step_id=step.step_id,
                input_data=step.input.copy(),
                output_data=result.output,   # pass raw output — can be {}, dict with error, or None
                status="success" if result.success else "failed",
                error=result.error if not result.success else None,
            )
            execution_trace.append(step_trace)
            _print_trace(step_trace)

            # ── Evaluate step ─────────────────────────────────────────
            step_eval = self.evaluator.evaluate_step(step_trace)
            memory.record_eval(step.step_id, step_eval)
            _print_step_eval(step_eval)

            # ── Evaluate plan ─────────────────────────────────────────
            plan_eval = self.plan_evaluator.evaluate(
                plan, step, step_eval, execution_trace, memory
            )
            _print_plan_eval(plan_eval)

            # ── Control decision (3-level hierarchy) ──────────────────
            decision = decide(
                step_evaluation=step_eval,
                plan_evaluation=plan_eval,
                memory=memory,
                max_retries=self.max_retries,
                max_replans=self.max_replans,
            )
            _print_control(decision)

            # ── Act on decision ───────────────────────────────────────

            if decision.action == "continue":
                step_idx += 1
                continue

            elif decision.action == "retry":
                memory.increment_retry(step.step_id)
                # Do NOT advance step_idx — run this step again
                continue

            elif decision.action == "skip":
                failed_step_ids.add(step.step_id)
                step_idx += 1
                continue

            elif decision.action == "stop":
                _section("STOP", f"Hard stop — {decision.reason}")
                return RunResult(
                    success=False,
                    goal=plan.user_query,
                    final_plan=plan,
                    execution_trace=execution_trace,
                    memory=memory,
                    final_output=last_successful_output,
                    stop_reason=decision.reason,
                    replan_count=memory.replan_count,
                )

            elif decision.action in ("local_replan", "branch_replan", "full_replan"):
                # ── Attempt replan ────────────────────────────────────
                _section("REPLAN", f"Triggering {decision.action} at '{step.step_id}'")
                new_plan = self._do_replan(
                    action=decision.action,
                    plan=plan,
                    step_idx=step_idx,
                    reason=decision.reason,
                    memory=memory,
                )

                # ── Loop guard ────────────────────────────────────────
                if memory.is_plan_loop(new_plan):
                    _section(
                        "LOOP GUARD",
                        "New plan is identical to previous plan — stopping to prevent infinite loop",
                    )
                    return RunResult(
                        success=False,
                        goal=plan.user_query,
                        final_plan=plan,
                        execution_trace=execution_trace,
                        memory=memory,
                        final_output=last_successful_output,
                        stop_reason="Loop guard: replan produced same plan as before.",
                        replan_count=memory.replan_count,
                    )

                # Adopt the new plan
                plan = new_plan
                memory.update_plan_hash(plan)
                print_plan(plan, label="REVISED PLAN")

                # Reset step index to the first step of the new/revised plan.
                # For local/branch repairs we restart from the beginning of
                # the newly inserted steps (the fallback starts at the same position).
                # For full replan we restart from step_1.
                if decision.action == "full_replan":
                    step_idx = 0
                else:
                    # Branch/local: the repaired steps start where the old ones ended
                    step_idx = min(step_idx, len(plan.steps) - 1)

                # Clear failure tracking so new steps can run
                failed_step_ids.clear()
                prior_results.clear()
                continue

        # ── Loop exited normally — determine if the goal was actually achieved ──
        #
        # Teaching point:
        #   "All steps processed" does NOT mean "goal achieved."
        #   If every meaningful step was skipped or failed, the run
        #   is a failure even though the loop completed.
        #
        #   Example: if step_1 is skipped and step_2/step_3 were blocked
        #   by dependency checks, the loop exits normally but the goal
        #   was never achieved.
        #
        # Rule: success = at least one step actually succeeded AND
        #        no steps that produced the final deliverable were skipped.
        #
        any_succeeded = any(
            t.status == "success" for t in execution_trace.steps
        )
        all_failed_or_skipped = all(
            t.status != "success" for t in execution_trace.steps
        )

        if all_failed_or_skipped:
            _divider("═")
            _section("DONE", "All steps processed — but none succeeded. Goal not achieved.")
            _divider("═")
            return RunResult(
                success=False,
                goal=plan.user_query,
                final_plan=plan,
                execution_trace=execution_trace,
                memory=memory,
                final_output=last_successful_output,
                stop_reason="All steps were skipped or failed. Goal was not achieved.",
                replan_count=memory.replan_count,
            )

        _divider("═")
        _section("DONE", "All steps processed — goal achieved")
        _divider("═")

        return RunResult(
            success=True,
            goal=plan.user_query,
            final_plan=plan,
            execution_trace=execution_trace,
            memory=memory,
            final_output=last_successful_output,
            replan_count=memory.replan_count,
        )

    # -----------------------------------------------------------------------
    # Private: dispatch to the right replan type
    # -----------------------------------------------------------------------

    def _do_replan(
        self,
        action: str,
        plan: Plan,
        step_idx: int,
        reason: str,
        memory: ExecutionMemory,
    ) -> Plan:
        """Call the appropriate ReplanEngine method based on the action."""
        if action == "local_replan":
            return self.replan_engine.local_repair(plan, step_idx, reason, memory)
        elif action == "branch_replan":
            return self.replan_engine.branch_repair(plan, step_idx, reason, memory)
        elif action == "full_replan":
            return self.replan_engine.full_regenerate(
                goal=plan.user_query,
                reason=reason,
                memory=memory,
                current_plan=plan,
            )
        else:
            raise ValueError(f"Unknown replan action: {action}")


# ---------------------------------------------------------------------------
# Console display helpers
# ---------------------------------------------------------------------------

def _print_trace(trace: StepTrace) -> None:
    print()
    _divider("·")
    _section("TRACE", trace.step_id)
    print(f"       status : {trace.status}")
    print(f"       input  : {str(trace.input_data)[:120]}")
    print(f"       output : {str(trace.output_data)[:120]}")
    if trace.error:
        print(f"       error  : {trace.error[:120]}")
    _divider("·")


def _print_step_eval(ev: StepEvaluation) -> None:
    icon = "✓" if ev.is_successful else "✗"
    tag = "STEP EVAL"
    _section(
        tag,
        f"{ev.step_id} {icon}  score={ev.score:.1f}  | {ev.feedback}",
    )


def _print_plan_eval(pev) -> None:
    status = "✓ VALID" if not pev.requires_replan else "✗ INVALID"
    _section(
        "PLAN EVAL",
        f"{status} | {pev.explanation[:120]}",
    )


def _print_control(dec: ControlDecision) -> None:
    _section(
        "CONTROL",
        f"action={dec.action.upper()} | {dec.reason[:120]}",
    )
