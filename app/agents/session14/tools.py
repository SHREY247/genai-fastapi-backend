"""
agents/session14/tools.py
--------------------------
Session 14: Tool Definitions + Tool Registry

Reused almost verbatim from Session 13.
The only addition is TOOL_SCHEMAS — a dict that formally describes each tool's
expected argument names and types.  This powers the validation layer in parser.py.

Teaching note:
  In Session 13, tool descriptions lived only in the prompt string.
  In Session 14, we also store them as structured metadata so the validation
  layer can check inputs *before* calling the function — not just report
  errors after the call blows up.
"""

from typing import Any


# ---------------------------------------------------------------------------
# Mock data store  (identical to Session 13)
# ---------------------------------------------------------------------------

_POLICY_STORE: dict[str, dict] = {
    "annual_leave": {
        "policy_type": "annual_leave",
        "display_name": "Annual Paid Time Off (PTO)",
        "annual_cap_days": 18,
        "accrual": "Accrued monthly; prorated for mid-year joiners.",
        "carry_over": "Up to 5 unused days may carry over to the next calendar year.",
        "notice_required": "Minimum 3 business days notice for planned leave.",
        "approval": "Manager approval required for leave exceeding 5 consecutive days.",
        "notes": "National holidays (10 days per year) are separate from PTO.",
    },
    "sick_leave": {
        "policy_type": "sick_leave",
        "display_name": "Sick Leave",
        "annual_cap_days": 12,
        "accrual": "Available from Day 1. Does not roll over.",
        "carry_over": "Unused sick leave does not carry over.",
        "notice_required": "Notify manager as early as possible on the day of absence.",
        "approval": "Doctor's note required for absences exceeding 3 consecutive days.",
        "notes": "Sick leave cannot be used as a substitute for annual leave.",
    },
    "maternity_leave": {
        "policy_type": "maternity_leave",
        "display_name": "Maternity Leave",
        "duration_weeks": 26,
        "paid_weeks": 16,
        "unpaid_weeks": 10,
        "eligibility": "Employees who have completed at least 6 months of continuous service.",
        "notice_required": "Submit application at least 8 weeks before expected start date.",
        "approval": "HR approval required. Supporting medical documents must be provided.",
        "notes": "Maternity leave cannot be combined with annual leave without prior HR approval.",
    },
    "paternity_leave": {
        "policy_type": "paternity_leave",
        "display_name": "Paternity Leave",
        "duration_weeks": 2,
        "paid_weeks": 2,
        "eligibility": "Employees who have completed at least 3 months of continuous service.",
        "notice_required": "Submit application at least 4 weeks before expected start date.",
        "approval": "Manager and HR approval required.",
        "notes": "Must be taken within 90 days of the child's birth.",
    },
}

_EMPLOYEE_LEAVE_RECORDS: dict[str, dict] = {
    "EMP-1001": {"name": "Alice Sharma",  "manager": "Sarah Chen",   "annual_leave_taken": 15},
    "EMP-1002": {"name": "Bob Meyers",    "manager": "Sarah Chen",   "annual_leave_taken": 5},
    "EMP-1003": {"name": "Priya Nair",    "manager": "James Wright", "annual_leave_taken": 18},
    "EMP-1004": {"name": "Carlos Mendez", "manager": "James Wright", "annual_leave_taken": 0},
}


# ---------------------------------------------------------------------------
# Tool 1: get_policy_info
# ---------------------------------------------------------------------------

def get_policy_info(policy_type: str) -> dict[str, Any]:
    """
    Returns the structured policy object for the given policy type.

    Args:
        policy_type: One of "annual_leave", "sick_leave", "maternity_leave", "paternity_leave".
    """
    key = policy_type.lower().strip().replace(" ", "_")
    policy = _POLICY_STORE.get(key)
    if policy is None:
        return {
            "error": f"Policy type '{policy_type}' not found.",
            "available_policy_types": list(_POLICY_STORE.keys()),
        }
    return policy


# ---------------------------------------------------------------------------
# Tool 2: check_leave_eligibility
# ---------------------------------------------------------------------------

def check_leave_eligibility(employee_id: str, requested_days: int) -> dict[str, Any]:
    """
    Checks whether an employee is eligible to take additional annual leave days.

    Args:
        employee_id:    The employee's ID string, e.g. "EMP-1001".
        requested_days: Number of additional leave days requested.
    """
    policy = get_policy_info("annual_leave")
    annual_cap = policy["annual_cap_days"]

    record = _EMPLOYEE_LEAVE_RECORDS.get(employee_id.upper().strip())
    if record is None:
        return {
            "error": f"Employee '{employee_id}' not found in the leave records.",
            "available_employee_ids": list(_EMPLOYEE_LEAVE_RECORDS.keys()),
        }

    taken = record["annual_leave_taken"]
    remaining_before = annual_cap - taken
    remaining_after = remaining_before - requested_days
    eligible = remaining_after >= 0

    return {
        "employee_id": employee_id.upper().strip(),
        "employee_name": record["name"],
        "manager_name": record["manager"],
        "annual_leave_taken": taken,
        "annual_leave_cap": annual_cap,
        "requested_days": requested_days,
        "remaining_before_request": remaining_before,
        "remaining_after_request": max(remaining_after, 0),
        "eligible": eligible,
        "reason": (
            f"Request is within the annual leave cap. {remaining_after} day(s) will remain."
            if eligible
            else f"Request exceeds the annual leave cap. Employee has only {remaining_before} day(s) remaining."
        ),
    }


# ---------------------------------------------------------------------------
# Tool 3: draft_leave_email
# ---------------------------------------------------------------------------

def draft_leave_email(
    employee_name: str,
    manager_name: str,
    requested_days: int,
    reason: str,
) -> dict[str, Any]:
    """
    Drafts a professional leave request email.

    Args:
        employee_name:  Full name of the employee requesting leave.
        manager_name:   Full name of the employee's direct manager.
        requested_days: Number of leave days being requested.
        reason:         Short description of the reason for leave.
    """
    subject = f"Leave Request: {requested_days} Day(s) — {employee_name}"

    body = f"""Dear {manager_name},

I hope this message finds you well.

I am writing to formally request {requested_days} day(s) of annual paid leave.

Reason: {reason}

I will ensure all pending tasks are handed over appropriately before my leave begins.
Please let me know if you need any additional information or have any concerns.

Thank you for your consideration.

Best regards,
{employee_name}"""

    return {
        "status": "draft_ready",
        "subject": subject,
        "body": body,
    }


# ---------------------------------------------------------------------------
# Tool registry and schemas
# ---------------------------------------------------------------------------

# Registry: maps exact tool name → function.
TOOL_REGISTRY: dict[str, Any] = {
    "get_policy_info": get_policy_info,
    "check_leave_eligibility": check_leave_eligibility,
    "draft_leave_email": draft_leave_email,
}

# NEW in Session 14: machine-readable tool schemas.
# Used by the validation layer (parser.py) to verify LLM-supplied inputs
# before the tool is even called — rather than catching TypeError at runtime.
#
# Each entry lists:
#   "required" — argument names that must be present
#   "types"    — expected Python type for each argument
TOOL_SCHEMAS: dict[str, dict] = {
    "get_policy_info": {
        "required": ["policy_type"],
        "types": {"policy_type": str},
    },
    "check_leave_eligibility": {
        "required": ["employee_id", "requested_days"],
        "types": {"employee_id": str, "requested_days": int},
    },
    "draft_leave_email": {
        "required": ["employee_name", "manager_name", "requested_days", "reason"],
        "types": {
            "employee_name": str,
            "manager_name": str,
            "requested_days": int,
            "reason": str,
        },
    },
}

# Human-readable descriptions injected into the system prompt.
# Updated for Session 14 to match the new JSON output format.
TOOL_DESCRIPTIONS = """Available tools (use EXACT names and argument keys as shown):

1. Tool name: get_policy_info
   Purpose: Look up the company policy rules for a given leave type.
   Arguments:
     - policy_type (string, required): MUST be one of:
         "annual_leave", "sick_leave", "maternity_leave", "paternity_leave"
   Returns: Policy rules including the annual cap, accrual, carry-over, and approval requirements.
   Use ONLY when: The user is asking about policy rules or regulations (not checking a specific employee).
   Do NOT use this tool to check employee eligibility — use check_leave_eligibility for that.

2. Tool name: check_leave_eligibility
   Purpose: Check whether a specific employee can take more annual leave days.
   Arguments:
     - employee_id (string, required): Employee ID, e.g. "EMP-1001"
     - requested_days (integer, required): Number of leave days being requested
   Returns: Full eligibility result including days taken, cap, remaining, and eligible flag.
   Use ONLY when: You need to determine if a specific employee can take leave.
   IMPORTANT: This tool is SELF-CONTAINED. Do NOT call get_policy_info first.
              The eligibility tool already applies policy rules internally.

3. Tool name: draft_leave_email
   Purpose: Generate a professional leave request email draft.
   Arguments:
     - employee_name (string, required): Full name of the employee
     - manager_name (string, required): Full name of the manager
     - requested_days (integer, required): Number of leave days
     - reason (string, required): Reason for the leave request
   Returns: A ready-to-send email with subject and body.
   Use ONLY when: The user explicitly asks to draft, write, or compose a leave email.
"""
