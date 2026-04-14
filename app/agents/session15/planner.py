"""
agents/session15/planner.py
----------------------------
Session 15: PlannerAgent

Role: Decompose a natural language user query into an ordered list of PlanSteps.

What the Planner does NOT do:
  - It does NOT call any tools.
  - It does NOT validate results.
  - It does NOT execute anything.
  - It ONLY decides: "what steps are needed, and in what order?"

Teaching note:
  This planner is deterministic (rule-based). This is intentional.
  It makes the ARCHITECTURE visible to students — they can clearly see
  how decomposition works without an LLM call obfuscating the logic.

  In production multi-agent systems, you would replace (or augment)
  the rule-matching here with an LLM call that returns a structured
  plan (e.g., a JSON list of steps). The interface stays identical.

  [LLM PLANNER PLACEHOLDER — see bottom of this file]

Supported query patterns:
  A. Policy information query
     e.g., "What is the sick leave policy?"

  B. Leave eligibility query
     e.g., "Can EMP-1001 take 3 days of annual leave?"

  C. Leave eligibility + email drafting query (multi-step)
     e.g., "Check whether EMP-1002 can take 3 days of annual leave
            and draft an email to the manager if eligible."
"""

import re
from app.agents.session15.models import Plan, PlanStep


# ---------------------------------------------------------------------------
# Pattern matchers — explicit and readable
# ---------------------------------------------------------------------------

# Matches queries that mention drafting/writing/composing an email
_EMAIL_PATTERN = re.compile(
    r"\b(draft|write|compose|send|prepare)\b.*\b(email|mail|message|letter)\b",
    re.IGNORECASE,
)

# Matches queries about employee eligibility / leave check
_ELIGIBILITY_PATTERN = re.compile(
    r"\b(EMP-\d+)\b.*\b(\d+)\s*day",
    re.IGNORECASE,
)

# Matches queries about policy rules (not specific employees)
_POLICY_PATTERN = re.compile(
    r"\b(policy|policies|rule|rules|regulation|entitled|entitlement)\b",
    re.IGNORECASE,
)

# Supported policy types that a user might mention
_POLICY_TYPES = {
    "annual":    "annual_leave",
    "pto":       "annual_leave",
    "sick":      "sick_leave",
    "maternity": "maternity_leave",
    "paternity": "paternity_leave",
}


def _extract_employee_info(query: str) -> tuple[str | None, int | None]:
    """
    Extracts employee ID and requested days from a query string.

    Returns:
        (employee_id, requested_days) or (None, None) if not found.
    """
    match = _ELIGIBILITY_PATTERN.search(query)
    if match:
        return match.group(1).upper(), int(match.group(2))
    return None, None


def _extract_policy_type(query: str) -> str:
    """
    Extracts the leave policy type from a query string.
    Defaults to 'annual_leave' if no specific type is found.
    """
    query_lower = query.lower()
    for keyword, policy_type in _POLICY_TYPES.items():
        if keyword in query_lower:
            return policy_type
    return "annual_leave"


# ---------------------------------------------------------------------------
# PlannerAgent
# ---------------------------------------------------------------------------

class PlannerAgent:
    """
    Decomposes a user query into a structured Plan.

    Teaching note:
      The planner is stateless — it produces a new Plan object for every call.
      It does NOT remember past plans or results.
      Memory and state management are the Orchestrator's responsibility.
    """

    def plan(self, user_query: str) -> Plan:
        """
        Analyse the user query and return a structured Plan.

        Args:
            user_query: The raw natural language query from the user.

        Returns:
            A Plan containing an ordered list of PlanSteps.
        """
        query = user_query.strip()

        wants_email = bool(_EMAIL_PATTERN.search(query))
        employee_id, requested_days = _extract_employee_info(query)
        is_eligibility_query = employee_id is not None
        policy_type = _extract_policy_type(query)

        # ------------------------------------------------------------------
        # Pattern C: Eligibility check + Email drafting (multi-step)
        # "Check whether EMP-1002 can take 3 days … and draft an email"
        # ------------------------------------------------------------------
        if is_eligibility_query and wants_email:
            steps = [
                PlanStep(
                    step_id="step_1",
                    step_type="tool_call",
                    description=(
                        f"Check whether {employee_id} is eligible to take "
                        f"{requested_days} day(s) of annual leave."
                    ),
                    tool_name="check_leave_eligibility",
                    input={
                        "employee_id": employee_id,
                        "requested_days": requested_days,
                    },
                    depends_on=[],
                ),
                PlanStep(
                    step_id="step_2",
                    step_type="conditional_tool_call",
                    description=(
                        "Draft a leave request email to the manager — "
                        "only if step_1 confirms the employee is eligible."
                    ),
                    tool_name="draft_leave_email",
                    input={
                        # These are resolved at execution time using step_1's output.
                        # The executor fills in employee_name and manager_name from
                        # the eligibility result. We mark them as placeholders here.
                        "_resolve_from": "step_1",
                        "reason": "personal reasons",
                        "requested_days": requested_days,
                    },
                    depends_on=["step_1"],
                ),
            ]
            return Plan(user_query=query, steps=steps)

        # ------------------------------------------------------------------
        # Pattern B: Eligibility check only (no email)
        # "Can EMP-1001 take 3 days of annual leave?"
        # ------------------------------------------------------------------
        if is_eligibility_query:
            steps = [
                PlanStep(
                    step_id="step_1",
                    step_type="tool_call",
                    description=(
                        f"Check whether {employee_id} is eligible to take "
                        f"{requested_days} day(s) of annual leave."
                    ),
                    tool_name="check_leave_eligibility",
                    input={
                        "employee_id": employee_id,
                        "requested_days": requested_days,
                    },
                    depends_on=[],
                ),
            ]
            return Plan(user_query=query, steps=steps)

        # ------------------------------------------------------------------
        # Pattern A: Policy information query (no specific employee)
        # "What is the sick leave policy?"
        # ------------------------------------------------------------------
        steps = [
            PlanStep(
                step_id="step_1",
                step_type="tool_call",
                description=f"Look up the company policy for '{policy_type}'.",
                tool_name="get_policy_info",
                input={"policy_type": policy_type},
                depends_on=[],
            ),
        ]
        return Plan(user_query=query, steps=steps)


# ---------------------------------------------------------------------------
# Print helper — classroom demo utility
# ---------------------------------------------------------------------------

def print_plan(plan: Plan) -> None:
    """
    Prints a Plan in a clear, instructor-friendly format.
    Called by the playground and orchestrator for demo visibility.
    """
    width = 70
    print("\n" + "=" * width)
    print("  [PLAN] Decomposed Query")
    print("=" * width)
    print(f"  Query : {plan.user_query}")
    print(f"  Steps : {len(plan.steps)}")
    print("-" * width)
    for step in plan.steps:
        deps = f"  depends on: {step.depends_on}" if step.depends_on else ""
        print(f"  {step.step_id}: [{step.step_type}] {step.description}")
        if step.tool_name:
            print(f"    tool  : {step.tool_name}")
        if deps:
            print(f"    {deps.strip()}")
    print("=" * width)


# ---------------------------------------------------------------------------
# [LLM PLANNER PLACEHOLDER]
# ---------------------------------------------------------------------------
# In a production system, you could replace the rule-matching above with
# an LLM call that returns a structured plan. Example sketch:
#
#   def llm_plan(user_query: str, llm_caller) -> Plan:
#       prompt = f"""
#       You are a planning agent. Given the user query below, output a JSON list
#       of steps. Each step must have: step_id, step_type, description, tool_name,
#       input (dict), depends_on (list of step_ids).
#
#       Available tools: get_policy_info, check_leave_eligibility, draft_leave_email
#
#       User query: {user_query}
#       """
#       raw = llm_caller.generate(prompt)
#       steps_data = json.loads(raw)   # parse and validate
#       steps = [PlanStep(**s) for s in steps_data]
#       return Plan(user_query=user_query, steps=steps)
#
# The rest of the system (executor, validator, orchestrator) is unchanged.
# ---------------------------------------------------------------------------
