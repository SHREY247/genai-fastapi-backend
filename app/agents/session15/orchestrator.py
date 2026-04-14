"""
agents/session15/orchestrator.py
---------------------------------
Session 15: Orchestrator

Role: Coordinate the full multi-agent pipeline.
      Drive Planner → Executor → Validator for each step.
      Manage dependencies. Build the FinalResponse.

What the Orchestrator does NOT do:
  - It does NOT plan (that's the Planner).
  - It does NOT call tools (that's the Executor).
  - It does NOT validate results (that's the Validator).
  - It ONLY coordinates the flow and makes routing decisions.

Orchestration rules:
  1. Call the Planner to produce an ordered Plan.
  2. For each step in order:
       a. Check if all dependencies have succeeded. If not, skip with structured error.
       b. Call the Executor to run the step.
       c. Call the Validator to check the result.
       d. If the Validator rejects and should_retry=True, retry once.
       e. If ineligible (not an error — just a domain outcome), stop cleanly.
       f. If validation fails, stop and return structured error.
  3. Collect all ExecutionResults into a FinalResponse.

Console output:
  The Orchestrator prints labelled sections for demo visibility:
    [PLAN]     → after planner produces the plan
    [EXECUTE]  → before each tool call
    [VALIDATE] → after each validation
    [FINAL]    → at the end of the run

Teaching note:
  All routing logic is explicit and readable.
  No hidden state machines, no magic callbacks.
  Students should be able to trace the full execution by reading this file.
"""

from app.agents.session15.models import (
    Plan,
    PlanStep,
    ExecutionResult,
    ValidationResult,
    FinalResponse,
)
from app.agents.session15.planner   import PlannerAgent, print_plan
from app.agents.session15.executor  import ExecutorAgent
from app.agents.session15.validator import ValidatorAgent


# ---------------------------------------------------------------------------
# Console logging helpers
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

    Instantiates Planner, Executor, and Validator internally.
    All state (prior_results, failed steps) is scoped to a single run() call.

    Teaching note:
      The Orchestrator is stateless between calls — each run() is independent.
      In production systems, you might add shared memory, a message bus,
      or a persistence layer here. For teaching, we keep it simple.
    """

    def __init__(self) -> None:
        self.planner   = PlannerAgent()
        self.executor  = ExecutorAgent()
        self.validator = ValidatorAgent()

    def run(self, user_query: str) -> FinalResponse:
        """
        Execute the full multi-agent pipeline for the given query.

        Args:
            user_query: Raw natural language query from the user.

        Returns:
            FinalResponse with all execution results and a top-level verdict.
        """
        _divider("=")
        print(f"  ORCHESTRATOR — Query: {user_query}")
        _divider("=")

        # ------------------------------------------------------------------
        # Phase 1: Planning
        # ------------------------------------------------------------------
        plan: Plan = self.planner.plan(user_query)
        print_plan(plan)  # Classroom-visible plan display

        executed_steps: list[ExecutionResult]    = []
        prior_results:  dict[str, ExecutionResult] = {}
        failed_step_ids: set[str]                = set()

        # ------------------------------------------------------------------
        # Phase 2: Execute → Validate each step
        # ------------------------------------------------------------------
        for step in plan.steps:
            print()
            _divider()
            _section("EXECUTE", f"{step.step_id} — {step.tool_name or 'no-tool'}")
            _indent(step.description)

            # --------------------------------------------------------------
            # 2a. Dependency check — skip if any dependency failed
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
                continue

            # --------------------------------------------------------------
            # 2b. Execute the step
            # --------------------------------------------------------------
            result: ExecutionResult = self.executor.execute(step, prior_results)
            executed_steps.append(result)
            prior_results[step.step_id] = result

            _section("EXECUTE", f"success={result.success}")
            if result.output:
                _indent(str(result.output)[:300])

            # --------------------------------------------------------------
            # 2c. Validate the result
            # --------------------------------------------------------------
            validation: ValidationResult = self.validator.validate(result)
            _section("VALIDATE", f"approved={validation.approved} — {validation.reason[:80]}")

            # --------------------------------------------------------------
            # 2d. Retry once if validator says should_retry
            # --------------------------------------------------------------
            if not validation.approved and validation.should_retry:
                _section("VALIDATE", "Retrying step once...")
                result = self.executor.execute(step, prior_results)
                prior_results[step.step_id] = result
                executed_steps[-1] = result  # Replace the last entry
                validation = self.validator.validate(result)
                _section(
                    "VALIDATE",
                    f"retry result: approved={validation.approved} — {validation.reason[:80]}",
                )

            # --------------------------------------------------------------
            # 2e. Handle ineligibility — clean stop, not an error
            # --------------------------------------------------------------
            if (
                not validation.approved
                and result.tool_name == "check_leave_eligibility"
                and result.success
                and not result.output.get("eligible", True)
            ):
                # The employee exists but is not eligible.
                # This is a valid outcome — stop here, don't draft an email.
                _section("VALIDATE", "Employee is not eligible — stopping pipeline cleanly.")
                return self._build_response(
                    success=True,   # The system worked correctly; the answer is just "no"
                    plan=plan,
                    executed_steps=executed_steps,
                    note="Employee is not eligible for the requested leave.",
                )

            # --------------------------------------------------------------
            # 2f. Handle a "skipped" conditional step gracefully
            # --------------------------------------------------------------
            if not validation.approved and result.output.get("skipped"):
                _section("VALIDATE", "Conditional step skipped — recording and continuing.")
                failed_step_ids.add(step.step_id)
                continue

            # --------------------------------------------------------------
            # 2g. Hard failure — stop and return structured error
            # --------------------------------------------------------------
            if not validation.approved:
                failed_step_ids.add(step.step_id)
                _section("VALIDATE", f"HARD FAILURE on {step.step_id} — stopping pipeline.")
                return FinalResponse(
                    success=False,
                    plan_summary=_plan_summary(plan),
                    executed_steps=executed_steps,
                    final_output={},
                    error=(
                        f"Pipeline stopped at {step.step_id}: {validation.reason}"
                    ),
                )

        # ------------------------------------------------------------------
        # Phase 3: All steps done — build the final response
        # ------------------------------------------------------------------
        return self._build_response(
            success=True,
            plan=plan,
            executed_steps=executed_steps,
        )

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

        Extracts the "most important" output to surface as final_output.
        Priority: email draft > eligibility result > policy info.
        """
        final_output: dict = {}

        # Walk steps in reverse to find the highest-priority result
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

        # ------------------------------------------------------------------
        # Phase 3 console output
        # ------------------------------------------------------------------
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
# Utility
# ---------------------------------------------------------------------------

def _plan_summary(plan: Plan) -> str:
    """Produce a one-line summary of the plan from its steps."""
    tool_names = [s.tool_name for s in plan.steps if s.tool_name]
    if not tool_names:
        return "No tools required."
    return " → ".join(tool_names)
