"""
agents/session18/executor.py
-----------------------------
Session 18: Standalone Executor

This executor is adapted from Session 15 but works with the Session 18
tool registry instead of the leave-management tools.

Key difference from Session 15:
  - TOOL_REGISTRY is populated by the Orchestrator at runtime
    (injected from scenarios.py) rather than being hardcoded here.
  - This makes it easy to hot-swap mock tools for each demo scenario.

Teaching note:
  The Executor's job hasn't changed from Session 15:
    "Accept a PlanStep, call the right tool, return an ExecutionResult."
  What CHANGED is who controls which tools are registered —
  now the Orchestrator injects the scenario's tool set before running.
"""

from __future__ import annotations
from typing import Any

from app.agents.session18.models import PlanStep, ExecutionResult


# ---------------------------------------------------------------------------
# Tool registry — populated externally by the Orchestrator before each run
# ---------------------------------------------------------------------------
# This starts empty.  The Orchestrator (or playground.py) fills it with the
# mock tools specific to the current teaching scenario.

TOOL_REGISTRY: dict[str, Any] = {}


# ---------------------------------------------------------------------------
# ExecutorAgent
# ---------------------------------------------------------------------------

class ExecutorAgent:
    """
    Executes a single PlanStep by calling the matching tool from TOOL_REGISTRY.

    Returns an ExecutionResult — never raises.  All errors are captured and
    returned as structured failure objects for the Orchestrator to handle.
    """

    def execute(
        self,
        step: PlanStep,
        prior_results: dict[str, ExecutionResult],
    ) -> ExecutionResult:
        """
        Dispatch the step to its tool and capture the result.

        Args:
            step:          The PlanStep to execute.
            prior_results: Outputs from already-executed steps,
                           keyed by step_id.  Used to resolve dependencies.

        Returns:
            ExecutionResult with success=True on success, or
            success=False with an error message on failure.
        """
        # No tool assigned — pass-through step
        if step.tool_name is None:
            return ExecutionResult(
                step_id=step.step_id,
                step_type=step.step_type,
                success=True,
                tool_name=None,
                input={},
                output={"info": "No tool required for this step."},
            )

        # Tool not in registry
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
                    f"Registered tools: {list(TOOL_REGISTRY.keys())}"
                ),
            )

        # Build the input dict (may merge prior results if step has dependencies)
        tool_input = self._resolve_input(step, prior_results)

        # Execute the tool, capturing any exception as a failure
        tool_fn = TOOL_REGISTRY[step.tool_name]
        try:
            output = tool_fn(**tool_input)

            # output == None is a hard crash signal
            if output is None:
                return ExecutionResult(
                    step_id=step.step_id,
                    step_type=step.step_type,
                    success=False,
                    tool_name=step.tool_name,
                    input=tool_input,
                    output={},
                    error=f"Tool '{step.tool_name}' returned None (hard crash).",
                )

            # An 'error' key in the output dict = domain-level failure
            domain_error = output.get("error") if isinstance(output, dict) else None
            success = domain_error is None

            return ExecutionResult(
                step_id=step.step_id,
                step_type=step.step_type,
                success=success,
                tool_name=step.tool_name,
                input=tool_input,
                output=output,
                error=domain_error if not success else None,
            )

        except Exception as exc:
            return ExecutionResult(
                step_id=step.step_id,
                step_type=step.step_type,
                success=False,
                tool_name=step.tool_name,
                input=tool_input,
                output={},
                error=f"Tool execution error: {exc}",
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
        Build the final input dict for this step.

        For Session 18 scenarios, most steps don't need dependency resolution
        (the mock tools ignore their kwargs).  This method is here to support
        more realistic scenarios and to mirror Session 15 architecture.
        """
        # Start with the step's declared input
        resolved = dict(step.input)

        # If the step declares a dependency, make prior outputs available
        # under the key 'prior_output_<dep_id>' for the tool to read if needed.
        for dep_id in step.depends_on:
            if dep_id in prior_results:
                dep_out = prior_results[dep_id].output
                if isinstance(dep_out, dict):
                    resolved[f"prior_output_{dep_id}"] = dep_out

        return resolved
