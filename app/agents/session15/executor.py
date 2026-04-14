"""
agents/session15/executor.py
-----------------------------
Session 15: ExecutorAgent

Role: Accept a single PlanStep and invoke the appropriate tool.
      Return a structured ExecutionResult — success or failure.

What the Executor does NOT do:
  - It does NOT decide which steps to run or in what order.
  - It does NOT validate whether the result is correct or acceptable.
  - It does NOT retry on failure.
  - It ONLY dispatches one step to one tool and captures the result.

Design decisions:
  - Tool dispatch uses a registry lookup (not a chain of if/elif).
    This is more extensible and easier to read.
  - Errors are returned as structured ExecutionResult objects, not raised.
    The Orchestrator decides what to do with failures.
  - The "conditional_tool_call" step type requires a prior result from
    a dependency step. The Executor resolves placeholders using that result.

Teaching note:
  The Executor is the only agent that actually calls tools.
  The Planner decides WHAT to do. The Executor knows HOW to do it.
  The Validator decides IF the result is acceptable.
"""

from typing import Any

from app.agents.session15.models import PlanStep, ExecutionResult

# Reuse the same tool functions from Session 14 — no changes needed.
# The tools themselves are domain logic, not agent logic.
from app.agents.session14.tools import (
    get_policy_info,
    check_leave_eligibility,
    draft_leave_email,
)


# ---------------------------------------------------------------------------
# Tool registry — maps tool name → callable
# ---------------------------------------------------------------------------
# Using a dict registry instead of if/elif chains:
#   - Adding a new tool = add one line to this dict
#   - No nested conditionals
#   - Clear and inspectable at runtime

TOOL_REGISTRY: dict[str, Any] = {
    "get_policy_info":       get_policy_info,
    "check_leave_eligibility": check_leave_eligibility,
    "draft_leave_email":     draft_leave_email,
}


# ---------------------------------------------------------------------------
# ExecutorAgent
# ---------------------------------------------------------------------------

class ExecutorAgent:
    """
    Executes a single PlanStep by calling the associated tool.

    Args:
        prior_results: Dict mapping step_id → ExecutionResult for dependency resolution.
                       Provided by the Orchestrator before each execute() call.
    """

    def execute(
        self,
        step: PlanStep,
        prior_results: dict[str, ExecutionResult],
    ) -> ExecutionResult:
        """
        Dispatches the step to the appropriate tool and returns the result.

        Args:
            step:          The PlanStep to execute.
            prior_results: Dict of already-executed step results, keyed by step_id.
                           Used to resolve placeholder inputs for conditional steps.

        Returns:
            ExecutionResult with success=True on success, or success=False with
            an error message if the tool was not found, skipped, or raised an error.
        """
        if step.tool_name is None:
            # Step has no tool — treat as a no-op pass-through
            return ExecutionResult(
                step_id=step.step_id,
                step_type=step.step_type,
                success=True,
                tool_name=None,
                input={},
                output={"info": "No tool required for this step."},
            )

        if step.tool_name not in TOOL_REGISTRY:
            return ExecutionResult(
                step_id=step.step_id,
                step_type=step.step_type,
                success=False,
                tool_name=step.tool_name,
                input=step.input,
                output={},
                error=(
                    f"Unknown tool '{step.tool_name}'. "
                    f"Available: {list(TOOL_REGISTRY.keys())}"
                ),
            )

        # ------------------------------------------------------------------
        # Resolve input — handle conditional steps that depend on prior output
        # ------------------------------------------------------------------
        tool_input = self._resolve_input(step, prior_results)

        # ------------------------------------------------------------------
        # Short-circuit: if this is a conditional step and the dependency
        # says not eligible, do NOT call the tool.
        # ------------------------------------------------------------------
        if step.step_type == "conditional_tool_call" and step.depends_on:
            skip_result = self._check_eligibility_guard(step, prior_results)
            if skip_result is not None:
                return skip_result

        # ------------------------------------------------------------------
        # Dispatch to the tool
        # ------------------------------------------------------------------
        tool_fn = TOOL_REGISTRY[step.tool_name]
        try:
            output = tool_fn(**tool_input)
            # A result dict containing an "error" key indicates a domain-level
            # failure (e.g., employee not found). This is still a successful call
            # but we surface it so the validator can reject it.
            success = "error" not in output
            return ExecutionResult(
                step_id=step.step_id,
                step_type=step.step_type,
                success=success,
                tool_name=step.tool_name,
                input=tool_input,
                output=output,
                error=output.get("error") if not success else None,
            )
        except TypeError as exc:
            return ExecutionResult(
                step_id=step.step_id,
                step_type=step.step_type,
                success=False,
                tool_name=step.tool_name,
                input=tool_input,
                output={},
                error=f"Tool argument error: {exc}",
            )
        except Exception as exc:
            return ExecutionResult(
                step_id=step.step_id,
                step_type=step.step_type,
                success=False,
                tool_name=step.tool_name,
                input=tool_input,
                output={},
                error=f"Unexpected tool error: {exc}",
            )

    # -----------------------------------------------------------------------
    # Private helpers
    # -----------------------------------------------------------------------

    def _resolve_input(
        self,
        step: PlanStep,
        prior_results: dict[str, ExecutionResult],
    ) -> dict[str, Any]:
        """
        Build the final tool input dict for this step.

        For "conditional_tool_call" steps that have a "_resolve_from" key,
        we extract employee_name and manager_name from the prior eligibility
        result so draft_leave_email gets the real names, not placeholders.
        """
        if step.step_type != "conditional_tool_call":
            return step.input

        resolve_from = step.input.get("_resolve_from")
        if resolve_from is None or resolve_from not in prior_results:
            # Cannot resolve — return input as-is and let the tool fail safely
            return {k: v for k, v in step.input.items() if not k.startswith("_")}

        prior_output = prior_results[resolve_from].output

        # Build the email input from the eligibility output
        resolved = {
            "employee_name": prior_output.get("employee_name", "Unknown Employee"),
            "manager_name":  prior_output.get("manager_name",  "Unknown Manager"),
            "requested_days": step.input.get("requested_days", 1),
            "reason":         step.input.get("reason", "personal reasons"),
        }
        return resolved

    def _check_eligibility_guard(
        self,
        step: PlanStep,
        prior_results: dict[str, ExecutionResult],
    ) -> ExecutionResult | None:
        """
        For conditional steps (e.g. draft_leave_email), check that the
        dependency step's output has eligible=True.

        Returns a 'skipped' ExecutionResult if blocked, or None to proceed.

        Teaching note:
          This guard lives in the Executor (not the Orchestrator) because
          the skip decision is tightly coupled to what the tool would do.
          The Orchestrator already checked that the dependency succeeded;
          this is a domain-level check on the *content* of that result.
        """
        for dep_id in step.depends_on:
            dep_result = prior_results.get(dep_id)
            if dep_result is None:
                continue
            dep_output = dep_result.output
            # If the dependency result has an explicit `eligible` flag,
            # respect it before calling the downstream tool.
            if "eligible" in dep_output and dep_output["eligible"] is False:
                reason = dep_output.get(
                    "reason",
                    "Employee is not eligible for leave.",
                )
                return ExecutionResult(
                    step_id=step.step_id,
                    step_type=step.step_type,
                    success=False,
                    tool_name=step.tool_name,
                    input={},
                    output={"skipped": True, "reason": reason},
                    error=f"Step skipped: employee not eligible. {reason}",
                )
        return None  # No guard triggered — proceed normally
