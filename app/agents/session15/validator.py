"""
agents/session15/validator.py
------------------------------
Session 15: ValidatorAgent

Role: Validate a single ExecutionResult and return a ValidationResult.
      Approve or reject based on deterministic rules.

What the Validator does NOT do:
  - It does NOT call any tools.
  - It does NOT decide which step to validate next.
  - It does NOT retry or re-execute steps.
  - It ONLY inspects one ExecutionResult and returns a verdict.

Teaching note — Session 15 uses DETERMINISTIC validation.
  This is intentional. Not every agent in a multi-agent system needs to
  be an LLM call. Rule-based validation is:
    - Faster (no API latency)
    - Cheaper (no token cost)
    - Predictable (same input → same verdict, every time)
    - Easier to test and debug

  More advanced systems may combine rule-based + LLM-based validation:
    - Rule-based: catches structural errors (missing fields, wrong types)
    - LLM-based:  catches semantic errors (output is malformed logic)

  For this session, deterministic rules are sufficient and far more
  instructive as a teaching example.

Validation rules per tool:
  get_policy_info         → must have "policy_type" in output
  check_leave_eligibility → must have "eligible" (bool) + "employee_id"
  draft_leave_email       → must have "subject" + "body" in output
  skipped steps           → treated as a clean informational rejection
  failed executions       → always rejected
"""

from app.agents.session15.models import ExecutionResult, ValidationResult


# ---------------------------------------------------------------------------
# ValidatorAgent
# ---------------------------------------------------------------------------

class ValidatorAgent:
    """
    Validates a single ExecutionResult against tool-specific rules.

    Teaching note:
      The Validator is stateless — it validates one result at a time.
      It does not know about other steps or the overall plan.
      Context-awareness is the Orchestrator's responsibility.
    """

    def validate(self, result: ExecutionResult) -> ValidationResult:
        """
        Inspect the ExecutionResult and return a ValidationResult.

        Args:
            result: The ExecutionResult produced by the ExecutorAgent.

        Returns:
            ValidationResult with approved=True if the result is acceptable,
            or approved=False with a reason and retry recommendation.
        """
        # ------------------------------------------------------------------
        # Rule 1: If the tool execution failed outright, always reject.
        # ------------------------------------------------------------------
        if not result.success:
            # Check if this was a "skipped" step — that is not a failure
            # worth retrying; it's an intentional guard decision.
            if result.output.get("skipped"):
                return ValidationResult(
                    step_id=result.step_id,
                    approved=False,
                    reason=(
                        f"Step was intentionally skipped: "
                        f"{result.output.get('reason', 'no reason provided')}"
                    ),
                    should_retry=False,
                )

            # True execution failure — reject and suggest retry if transient
            return ValidationResult(
                step_id=result.step_id,
                approved=False,
                reason=f"Execution failed: {result.error}",
                should_retry=_is_retryable_error(result.error),
            )

        # ------------------------------------------------------------------
        # Rule 2: Tool-specific structural validation
        # ------------------------------------------------------------------
        return self._validate_output(result)

    # -----------------------------------------------------------------------
    # Private helpers
    # -----------------------------------------------------------------------

    def _validate_output(self, result: ExecutionResult) -> ValidationResult:
        """
        Dispatch to the appropriate tool-specific validation rule.
        """
        tool = result.tool_name

        if tool == "get_policy_info":
            return self._validate_policy_info(result)

        if tool == "check_leave_eligibility":
            return self._validate_eligibility(result)

        if tool == "draft_leave_email":
            return self._validate_email_draft(result)

        # Unknown tool — approve with a warning (don't block unknown steps)
        return ValidationResult(
            step_id=result.step_id,
            approved=True,
            reason=f"No validation rule defined for tool '{tool}'. Approved by default.",
            should_retry=False,
        )

    def _validate_policy_info(self, result: ExecutionResult) -> ValidationResult:
        """
        Validates get_policy_info output.
        Required: "policy_type" must be present in the output.
        """
        output = result.output

        if "error" in output:
            return ValidationResult(
                step_id=result.step_id,
                approved=False,
                reason=f"Policy lookup returned an error: {output['error']}",
                should_retry=False,
            )

        if "policy_type" not in output:
            return ValidationResult(
                step_id=result.step_id,
                approved=False,
                reason="Policy output is missing required field: 'policy_type'.",
                should_retry=True,
            )

        return ValidationResult(
            step_id=result.step_id,
            approved=True,
            reason=(
                f"Policy info for '{output['policy_type']}' is valid "
                f"and contains all required fields."
            ),
        )

    def _validate_eligibility(self, result: ExecutionResult) -> ValidationResult:
        """
        Validates check_leave_eligibility output.
        Required: "eligible" (bool) and "employee_id" must be present.
        If eligible=False, we still approve — the Orchestrator decides how to
        handle ineligibility; that's not a validation failure.
        """
        output = result.output

        if "error" in output:
            return ValidationResult(
                step_id=result.step_id,
                approved=False,
                reason=f"Eligibility check returned an error: {output['error']}",
                should_retry=False,
            )

        missing = [f for f in ("eligible", "employee_id") if f not in output]
        if missing:
            return ValidationResult(
                step_id=result.step_id,
                approved=False,
                reason=f"Eligibility output missing required fields: {missing}.",
                should_retry=True,
            )

        # Result is structurally valid. Note whether the employee is eligible.
        eligible = output["eligible"]
        emp_id   = output["employee_id"]
        days     = output.get("requested_days", "?")
        if eligible:
            msg = f"{emp_id} is ELIGIBLE to take {days} day(s) of annual leave."
        else:
            msg = (
                f"{emp_id} is NOT eligible to take {days} day(s). "
                f"{output.get('reason', '')}"
            )

        return ValidationResult(
            step_id=result.step_id,
            approved=True,
            reason=msg,
        )

    def _validate_email_draft(self, result: ExecutionResult) -> ValidationResult:
        """
        Validates draft_leave_email output.
        Required: "subject" and "body" must both be present and non-empty.
        """
        output = result.output

        missing = [
            f for f in ("subject", "body")
            if f not in output or not output[f]
        ]
        if missing:
            return ValidationResult(
                step_id=result.step_id,
                approved=False,
                reason=f"Email draft is missing required fields: {missing}.",
                should_retry=True,
            )

        return ValidationResult(
            step_id=result.step_id,
            approved=True,
            reason=(
                f"Email draft is complete. "
                f"Subject: '{output['subject'][:60]}...'"
                if len(output.get("subject", "")) > 60
                else f"Email draft is complete. Subject: '{output.get('subject', '')}'"
            ),
        )


# ---------------------------------------------------------------------------
# Helper: is this error worth retrying?
# ---------------------------------------------------------------------------

def _is_retryable_error(error: str | None) -> bool:
    """
    Very simple heuristic: some errors are transient (e.g. network issues),
    others are permanent (e.g. employee not found).

    Teaching note:
      In a real system, you'd have richer error categorisation here.
      For this session we keep it simple: unknown errors are retryable,
      domain errors (not found, ineligible) are not.
    """
    if error is None:
        return False
    permanent_signals = [
        "not found",
        "not eligible",
        "unknown tool",
        "argument error",
    ]
    error_lower = error.lower()
    return not any(sig in error_lower for sig in permanent_signals)
