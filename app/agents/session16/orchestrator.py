"""
agents/session16/orchestrator.py
---------------------------------
Session 16: Orchestrator — with Trace + Evaluation Layers

What changed from Session 15:
  ★ TRACE LAYER   — captures input/output around every executor call
                    and appends a StepTrace to an ExecutionTrace.
  ★ EVAL LAYER    — after each step, the Evaluator scores the StepTrace
                    and prints the result. No control actions taken yet.

What did NOT change:
  - Planner, Executor, Validator are identical to Session 15.
  - Orchestration rules (dependency check, retry, ineligibility) are unchanged.
  - run() still returns a FinalResponse — code that calls it still works.

New return shape:
  run() now returns a tuple: (FinalResponse, ExecutionTrace)
  Callers (playground.py) unpack both for display.

Teaching note:
  In Session 17 we will USE the evaluations to make control decisions.
  Today we only OBSERVE. Students should see that adding observability
  required zero changes to Planner, Executor, or Validator.
  The Orchestrator is the ONLY file that changed — and only in one place.

Console output tags:
  [PLAN]     — after planner produces the plan           (unchanged)
  [EXECUTE]  — before/after each executor call           (unchanged)
  [VALIDATE] — after each validator call                 (unchanged)
  ★ [TRACE]  — after each step, showing captured record  (NEW)
  ★ [EVAL]   — evaluation score and feedback per step    (NEW)
  [FINAL]    — at the end of the run                     (unchanged)
"""

from app.agents.session16.models import (
    Plan,
    PlanStep,
    ExecutionResult,
    ValidationResult,
    FinalResponse,
    StepTrace,
    ExecutionTrace,
)
from app.agents.session16.evaluation import Evaluator, StepEvaluation
from app.agents.session15.planner   import PlannerAgent, print_plan
from app.agents.session15.executor  import ExecutorAgent
from app.agents.session15.validator import ValidatorAgent


# ---------------------------------------------------------------------------
# Console logging helpers  (same as Session 15)
# ---------------------------------------------------------------------------

_WIDTH = 70


def _section(tag: str, message: str) -> None:
    """Prints a clearly labelled log line for classroom demo visibility."""
    print(f"  [{tag}] {message}")


def _divider(char: str = "-") -> None:
    print(char * _WIDTH)


def _indent(text: str, spaces: int = 6) -> None:
    """Prints a multi-line string with consistent indentation."""
    for line in str(text).strip().splitlines():
        print(" " * spaces + line)


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

class Orchestrator:
    """
    Drives the full multi-agent pipeline for one user query.

    Session 16 additions (see ★ comments inline):
      - Builds an ExecutionTrace by appending one StepTrace per step.
      - After each step, calls Evaluator.evaluate_step() and logs the result.
      - Returns (FinalResponse, ExecutionTrace) instead of just FinalResponse.

    Session 15 logic is fully preserved — only additions, no rewriting.
    """

    def __init__(self) -> None:
        self.planner   = PlannerAgent()
        self.executor  = ExecutorAgent()
        self.validator = ValidatorAgent()
        self.evaluator = Evaluator()          # ★ NEW — evaluation layer

    def run(self, user_query: str) -> tuple[FinalResponse, ExecutionTrace]:
        """
        Execute the full multi-agent pipeline for the given query.

        Args:
            user_query: Raw natural language query from the user.

        Returns:
            Tuple of (FinalResponse, ExecutionTrace).
            FinalResponse — same as Session 15 (backward compatible).
            ExecutionTrace ★ — NEW: full step-by-step trace + eval record.
        """
        _divider("=")
        print(f"  ORCHESTRATOR — Query: {user_query}")
        _divider("=")

        # ------------------------------------------------------------------
        # Phase 1: Planning  (unchanged from Session 15)
        # ------------------------------------------------------------------
        plan: Plan = self.planner.plan(user_query)
        print_plan(plan)

        executed_steps:  list[ExecutionResult]      = []
        prior_results:   dict[str, ExecutionResult] = {}
        failed_step_ids: set[str]                   = set()

        execution_trace = ExecutionTrace()           # ★ NEW — start trace

        # ------------------------------------------------------------------
        # Phase 2: Execute → Validate → Trace → Evaluate each step
        # ------------------------------------------------------------------
        for step in plan.steps:
            print()
            _divider()
            _section("EXECUTE", f"{step.step_id} — {step.tool_name or 'no-tool'}")
            _indent(step.description)

            # --------------------------------------------------------------
            # 2a. Dependency check — skip if any dependency failed
            #     (unchanged from Session 15)
            # --------------------------------------------------------------
            blocked_by = [d for d in step.depends_on if d in failed_step_ids]
            if blocked_by:
                _section(
                    "EXECUTE",
                    f"SKIPPED — blocked by failed dependency: {blocked_by}",
                )
                skip_result = ExecutionResult(
                    step_id=step.step_id,
                    step_type=step.step_type,
                    success=False,
                    tool_name=step.tool_name,
                    input={},
                    output={"skipped": True, "reason": f"Blocked by: {blocked_by}"},
                    error=f"Dependency failed: {blocked_by}. Step not executed.",
                )
                executed_steps.append(skip_result)
                failed_step_ids.add(step.step_id)

                # ★ NEW — trace even skipped steps so the trace is complete
                step_trace = StepTrace(
                    step_id=step.step_id,
                    input_data={},
                    output_data=None,
                    status="failed",
                    error=f"Dependency failed: {blocked_by}. Step skipped.",
                )
                execution_trace.append(step_trace)
                _print_trace(step_trace)             # ★ NEW

                eval_result = self.evaluator.evaluate_step(step_trace)  # ★ NEW
                _print_eval(eval_result)             # ★ NEW

                continue

            # --------------------------------------------------------------
            # 2b. ★ CAPTURE INPUT before calling the executor
            # --------------------------------------------------------------
            captured_input: dict = step.input.copy()  # ★ NEW

            # --------------------------------------------------------------
            # 2c. Execute the step  (unchanged from Session 15)
            # --------------------------------------------------------------
            result: ExecutionResult = self.executor.execute(step, prior_results)
            executed_steps.append(result)
            prior_results[step.step_id] = result

            _section("EXECUTE", f"success={result.success}")
            if result.output:
                _indent(str(result.output)[:300])

            # --------------------------------------------------------------
            # 2d. ★ BUILD StepTrace from captured input + executor output
            # --------------------------------------------------------------
            if result.success:
                step_trace = StepTrace(
                    step_id=step.step_id,
                    input_data=captured_input,
                    output_data=result.output if result.output else None,
                    status="success",
                    error=None,
                )
            else:
                step_trace = StepTrace(
                    step_id=step.step_id,
                    input_data=captured_input,
                    output_data=None,
                    status="failed",
                    error=result.error,
                )

            execution_trace.append(step_trace)   # ★ NEW — add to trace
            _print_trace(step_trace)             # ★ NEW — log trace

            # --------------------------------------------------------------
            # 2e. ★ EVALUATE the step (observe only — no control action yet)
            # --------------------------------------------------------------
            eval_result = self.evaluator.evaluate_step(step_trace)   # ★ NEW
            _print_eval(eval_result)                                   # ★ NEW

            # --------------------------------------------------------------
            # 2f. Validate the result  (unchanged from Session 15)
            # --------------------------------------------------------------
            validation: ValidationResult = self.validator.validate(result)
            _section("VALIDATE", f"approved={validation.approved} — {validation.reason[:80]}")

            # --------------------------------------------------------------
            # 2g. Retry once if validator says should_retry
            #     (unchanged from Session 15)
            # --------------------------------------------------------------
            if not validation.approved and validation.should_retry:
                _section("VALIDATE", "Retrying step once...")
                result = self.executor.execute(step, prior_results)
                prior_results[step.step_id] = result
                executed_steps[-1] = result  # Replace the last entry

                # ★ NEW — trace the retry as well
                retry_trace = StepTrace(
                    step_id=step.step_id + "_retry",
                    input_data=captured_input,
                    output_data=result.output if result.success else None,
                    status="success" if result.success else "failed",
                    error=result.error if not result.success else None,
                )
                execution_trace.append(retry_trace)
                _print_trace(retry_trace)
                eval_result = self.evaluator.evaluate_step(retry_trace)
                _print_eval(eval_result)

                validation = self.validator.validate(result)
                _section(
                    "VALIDATE",
                    f"retry result: approved={validation.approved} — {validation.reason[:80]}",
                )

            # --------------------------------------------------------------
            # 2h. Handle ineligibility  (unchanged from Session 15)
            # --------------------------------------------------------------
            if (
                not validation.approved
                and result.tool_name == "check_leave_eligibility"
                and result.success
                and not result.output.get("eligible", True)
            ):
                _section("VALIDATE", "Employee is not eligible — stopping pipeline cleanly.")
                response = self._build_response(
                    success=True,
                    plan=plan,
                    executed_steps=executed_steps,
                    note="Employee is not eligible for the requested leave.",
                )
                return response, execution_trace  # ★ CHANGED — return tuple

            # --------------------------------------------------------------
            # 2i. Handle a "skipped" conditional step  (unchanged)
            # --------------------------------------------------------------
            if not validation.approved and result.output.get("skipped"):
                _section("VALIDATE", "Conditional step skipped — recording and continuing.")
                failed_step_ids.add(step.step_id)
                continue

            # --------------------------------------------------------------
            # 2j. Hard failure — stop and return structured error  (unchanged)
            # --------------------------------------------------------------
            if not validation.approved:
                failed_step_ids.add(step.step_id)
                _section("VALIDATE", f"HARD FAILURE on {step.step_id} — stopping pipeline.")
                response = FinalResponse(
                    success=False,
                    plan_summary=_plan_summary(plan),
                    executed_steps=executed_steps,
                    final_output={},
                    error=(
                        f"Pipeline stopped at {step.step_id}: {validation.reason}"
                    ),
                )
                return response, execution_trace  # ★ CHANGED — return tuple

        # ------------------------------------------------------------------
        # Phase 3: All steps done — build the final response  (unchanged)
        # ------------------------------------------------------------------
        response = self._build_response(
            success=True,
            plan=plan,
            executed_steps=executed_steps,
        )
        return response, execution_trace  # ★ CHANGED — return tuple

    # -----------------------------------------------------------------------
    # Private helpers
    # -----------------------------------------------------------------------

    def _build_response(
        self,
        success: bool,
        plan: Plan,
        executed_steps: list[ExecutionResult],
        note: str | None = None,
    ) -> FinalResponse:
        """
        Build the FinalResponse from all executed steps.
        (Identical to Session 15 — no changes.)
        """
        final_output: dict = {}

        for result in reversed(executed_steps):
            if not result.success or not result.output:
                continue
            if result.tool_name == "draft_leave_email":
                final_output = result.output
                break
            if result.tool_name == "check_leave_eligibility":
                final_output = result.output
                break
            if result.tool_name == "get_policy_info":
                final_output = result.output
                break

        summary = _plan_summary(plan)
        if note:
            summary = f"{summary} — {note}"

        response = FinalResponse(
            success=success,
            plan_summary=summary,
            executed_steps=executed_steps,
            final_output=final_output,
        )

        print()
        _divider("=")
        _section("FINAL", f"success={response.success}")
        _section("FINAL", f"plan_summary: {response.plan_summary}")
        if final_output:
            print()
            print("  Key output:")
            _indent(str(final_output)[:600])
        _divider("=")

        return response


# ---------------------------------------------------------------------------
# ★ NEW — Trace + Eval print helpers (classroom-visible)
# ---------------------------------------------------------------------------

def _print_trace(trace: "StepTrace") -> None:
    """Print a StepTrace in readable form for classroom visibility."""
    print()
    _divider(".")
    _section("TRACE", f"{trace.step_id}")
    print(f"      Input  : {str(trace.input_data)[:120]}")
    print(f"      Output : {str(trace.output_data)[:120]}")
    print(f"      Status : {trace.status}")
    if trace.error:
        print(f"      Error  : {trace.error[:100]}")
    _divider(".")


def _print_eval(evaluation: "StepEvaluation") -> None:
    """Print a StepEvaluation in readable form for classroom visibility."""
    success_icon = "✓" if evaluation.is_successful else "✗"
    _section(
        "EVAL",
        f"{evaluation.step_id} | {success_icon} success={evaluation.is_successful}"
        f" | score={evaluation.score:.1f} | {evaluation.feedback}",
    )


# ---------------------------------------------------------------------------
# Utility  (unchanged from Session 15)
# ---------------------------------------------------------------------------

def _plan_summary(plan: Plan) -> str:
    """Produce a one-line summary of the plan from its steps."""
    tool_names = [s.tool_name for s in plan.steps if s.tool_name]
    if not tool_names:
        return "No tools required."
    return " → ".join(tool_names)
