"""
agents/session15/playground.py
--------------------------------
Session 15: Classroom CLI Playground

Run from the repo root:

    # Default: run the 3-scenario demo sequence
    python -m app.agents.session15.playground

    # Ad-hoc query
    python -m app.agents.session15.playground --query "What is the sick leave policy?"

    # Full demo mode (explicit)
    python -m app.agents.session15.playground --demo

Designed for live instructor use:
  - Each demo prints a clear header explaining what to watch for.
  - The [PLAN] / [EXECUTE] / [VALIDATE] / [FINAL] tags come from the
    Orchestrator — students can see the full multi-agent trace.
  - The post-run summary shows execution results in a readable table.
"""

import sys
import json
from app.agents.session15.orchestrator import Orchestrator
from app.agents.session15.models import FinalResponse, ExecutionResult


# ---------------------------------------------------------------------------
# Curated classroom demo scenarios
# ---------------------------------------------------------------------------

DEMO_SCENARIOS: list[dict] = [
    {
        "label": "DEMO 1 — Policy-Only Query",
        "description": (
            "Single-step plan: one tool call (get_policy_info). "
            "Shows the simplest multi-agent flow: Planner→Executor→Validator."
        ),
        "query": "What is the annual leave policy at Acme Corp?",
    },
    {
        "label": "DEMO 2 — Eligibility Check (Employee Eligible)",
        "description": (
            "Single-step plan: check_leave_eligibility. "
            "EMP-1002 has only taken 5 days — they ARE eligible. "
            "Watch the Validator confirm the structured result."
        ),
        "query": "Can EMP-1002 take 3 days of annual leave?",
    },
    {
        "label": "DEMO 3 — Eligibility + Email Draft (Multi-Step)",
        "description": (
            "Two-step plan with a dependency. "
            "Step 1: check eligibility. Step 2: draft email (depends on Step 1). "
            "This is the flagship multi-agent demo — two tools, one coherent result."
        ),
        "query": (
            "Check whether EMP-1002 can take 3 days of annual leave "
            "and draft an email to the manager if eligible."
        ),
    },
    {
        "label": "DEMO 4 — Ineligible Employee (Clean Stop)",
        "description": (
            "EMP-1003 has already taken 18 days (at the annual cap). "
            "Watch how the Orchestrator stops cleanly without drafting an email. "
            "The result is success=True — the system worked; the answer is just 'no'."
        ),
        "query": (
            "Check whether EMP-1003 can take 3 days of annual leave "
            "and draft an email to the manager if eligible."
        ),
    },
]


# ---------------------------------------------------------------------------
# Print helpers
# ---------------------------------------------------------------------------

_WIDTH = 70


def _banner(title: str) -> None:
    print("\n" + "#" * _WIDTH)
    print(f"#  {title}")
    print("#" * _WIDTH)


def _demo_header(label: str, description: str, query: str) -> None:
    print("\n" + "=" * _WIDTH)
    print(f"  {label}")
    print("=" * _WIDTH)
    print(f"  Description: {description}")
    print(f"  Query: {query}")
    print("-" * _WIDTH)


def _print_final_summary(response: FinalResponse) -> None:
    """
    Prints the post-run summary table for a FinalResponse.
    Designed for classroom readability.
    """
    status = "✓ SUCCESS" if response.success else "✗ FAILED"
    print(f"\n  ┌── POST-RUN SUMMARY {'─' * 46}┐")
    print(f"  │  Status          : {status}")
    print(f"  │  Plan summary    : {response.plan_summary[:55]}")
    print(f"  │  Steps executed  : {len(response.executed_steps)}")

    for result in response.executed_steps:
        step_status = "✓" if result.success else "✗"
        print(f"  │    {step_status} {result.step_id}: {result.tool_name or 'no-tool'}")

    if response.error:
        print(f"  │  Error           : {response.error[:55]}")

    print(f"  └{'─' * 67}┘")


def _print_key_output(response: FinalResponse) -> None:
    """Print the most important result for students to see."""
    if not response.final_output:
        print("\n  [No final output to display]")
        return

    print("\n  ─── Key Output ─────────────────────────────────────────────")

    # Email draft — pretty print subject + body
    if "subject" in response.final_output and "body" in response.final_output:
        print(f"  Subject: {response.final_output['subject']}")
        print("\n  Body:")
        for line in response.final_output["body"].splitlines():
            print(f"    {line}")

    # Eligibility result — highlight the key fields
    elif "eligible" in response.final_output:
        out = response.final_output
        eligibility_str = "YES ✓" if out.get("eligible") else "NO ✗"
        print(f"  Employee  : {out.get('employee_name', '?')} ({out.get('employee_id', '?')})")
        print(f"  Eligible  : {eligibility_str}")
        print(f"  Days taken: {out.get('annual_leave_taken', '?')} / {out.get('annual_leave_cap', '?')}")
        print(f"  Reason    : {out.get('reason', '?')}")

    # Policy info — print as compact JSON
    else:
        print(json.dumps(response.final_output, indent=4))

    print("  ─────────────────────────────────────────────────────────────")


# ---------------------------------------------------------------------------
# Run modes
# ---------------------------------------------------------------------------

def run_demo(orchestrator: Orchestrator) -> None:
    """Run all curated classroom demo scenarios."""
    _banner("SESSION 15: MULTI-AGENT SYSTEMS — CLASSROOM DEMO")
    print("""
  Architecture:  Planner → Executor → Validator → Orchestrator
  Domain:        HR Leave Management (Acme Corp)
  Teaching goal: Show role separation, structured handoffs, task decomposition

  Each demo shows:
    [PLAN]     → what the Planner decomposed the query into
    [EXECUTE]  → which tool the Executor called and what it returned
    [VALIDATE] → what the Validator approved or rejected
    [FINAL]    → the assembled result
""")

    for scenario in DEMO_SCENARIOS:
        _demo_header(
            label=scenario["label"],
            description=scenario["description"],
            query=scenario["query"],
        )
        try:
            response = orchestrator.run(scenario["query"])
            _print_final_summary(response)
            _print_key_output(response)
        except Exception as exc:
            print(f"\n  [UNEXPECTED ERROR] {exc}")
            print("  Continuing to next scenario...")

    _banner("DEMO COMPLETE — SESSION 15")
    print("""
  What students should take away:

  SINGLE AGENT (Session 14)        MULTI-AGENT SYSTEM (Session 15)
  ┌─────────────────────────────┬─────────────────────────────────────┐
  │ One agent does everything   │ Each agent has ONE clear role        │
  │ Plan + Execute + Validate   │ Planner / Executor / Validator /     │
  │   are tangled               │   Orchestrator are separate          │
  │ Hard to extend              │ Add a new agent → new file           │
  │ Hard to test in isolation   │ Test each agent independently        │
  │ Single point of failure     │ Validate before each next step       │
  └─────────────────────────────┴─────────────────────────────────────┘

  The domain is identical to Session 14.
  The ARCHITECTURE is what changed.
""")


def run_single_query(orchestrator: Orchestrator, query: str) -> None:
    """Run a single ad-hoc query."""
    _banner("SESSION 15: MULTI-AGENT SYSTEMS — AD-HOC QUERY")
    print(f"\n  Query: {query}\n")
    try:
        response = orchestrator.run(query)
        _print_final_summary(response)
        _print_key_output(response)
    except Exception as exc:
        print(f"\n  [UNEXPECTED ERROR] {exc}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """
    Parse CLI arguments and run the appropriate mode.

    Usage:
        python -m app.agents.session15.playground
        python -m app.agents.session15.playground --demo
        python -m app.agents.session15.playground --query "Your question here"
    """
    args = sys.argv[1:]
    orchestrator = Orchestrator()

    if "--query" in args:
        idx = args.index("--query")
        if idx + 1 >= len(args):
            print("Error: --query requires a query string.")
            print('Usage: python -m app.agents.session15.playground --query "Your question"')
            sys.exit(1)
        query = args[idx + 1]
        run_single_query(orchestrator, query)
    else:
        # Both --demo and bare invocation run the curated demos
        run_demo(orchestrator)


if __name__ == "__main__":
    main()
