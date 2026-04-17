"""
agents/session16/playground.py
--------------------------------
Session 16: Classroom CLI Playground — Control Layer Part 1

Run from the repo root:

    # Full demo (4 curated scenarios)
    python -m app.agents.session16.playground

    # Ad-hoc query
    python -m app.agents.session16.playground --query "What is the sick leave policy?"

    # Explicit demo flag
    python -m app.agents.session16.playground --demo

What's new vs Session 15:
  - After each scenario, prints a STEP TRACE table (input / output / status).
  - After the trace, prints an EVALUATION table (score / feedback per step).
  - The Orchestrator now returns (FinalResponse, ExecutionTrace).
  - playground.py unpacks both and displays them clearly.

Teaching goal:
  Students can see EXACTLY what each step received, what it returned,
  and whether the Evaluator considered it a success — all in one place.
"""

import sys
import json
from app.agents.session16.orchestrator import Orchestrator
from app.agents.session16.evaluation   import Evaluator, StepEvaluation
from app.agents.session16.models       import FinalResponse, ExecutionTrace, StepTrace


# ---------------------------------------------------------------------------
# Curated classroom demo scenarios  (same 4 from Session 15)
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
            "Watch the Trace + Eval confirm the structured result."
        ),
        "query": "Can EMP-1002 take 3 days of annual leave?",
    },
    {
        "label": "DEMO 3 — Eligibility + Email Draft (Multi-Step)",
        "description": (
            "Two-step plan with a dependency. "
            "Step 1: check eligibility. Step 2: draft email (depends on Step 1). "
            "Trace shows BOTH steps' inputs and outputs. Eval scores each independently."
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
            "Pipeline stops cleanly. Trace shows the eligibility step with its output. "
            "Eval still scores it — and the email step is traced as a skipped/none entry."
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
    print(f"  Description : {description}")
    print(f"  Query       : {query}")
    print("-" * _WIDTH)


def _print_final_summary(response: FinalResponse) -> None:
    """Post-run status table — same as Session 15."""
    status = "✓ SUCCESS" if response.success else "✗ FAILED"
    print(f"\n  ┌── POST-RUN SUMMARY {'─' * 46}┐")
    print(f"  │  Status          : {status}")
    print(f"  │  Plan summary    : {response.plan_summary[:55]}")
    print(f"  │  Steps executed  : {len(response.executed_steps)}")
    for result in response.executed_steps:
        step_icon = "✓" if result.success else "✗"
        print(f"  │    {step_icon} {result.step_id}: {result.tool_name or 'no-tool'}")
    if response.error:
        print(f"  │  Error           : {response.error[:55]}")
    print(f"  └{'─' * 67}┘")


def _print_key_output(response: FinalResponse) -> None:
    """Print the most important result — same as Session 15."""
    if not response.final_output:
        print("\n  [No final output to display]")
        return

    print("\n  ─── Key Output ─────────────────────────────────────────────")

    if "subject" in response.final_output and "body" in response.final_output:
        print(f"  Subject: {response.final_output['subject']}")
        print("\n  Body:")
        for line in response.final_output["body"].splitlines():
            print(f"    {line}")

    elif "eligible" in response.final_output:
        out = response.final_output
        eligibility_str = "YES ✓" if out.get("eligible") else "NO ✗"
        print(f"  Employee  : {out.get('employee_name', '?')} ({out.get('employee_id', '?')})")
        print(f"  Eligible  : {eligibility_str}")
        print(f"  Days taken: {out.get('annual_leave_taken', '?')} / {out.get('annual_leave_cap', '?')}")
        print(f"  Reason    : {out.get('reason', '?')}")

    else:
        print(json.dumps(response.final_output, indent=4))

    print("  ─────────────────────────────────────────────────────────────")


# ---------------------------------------------------------------------------
# ★ NEW — Trace + Evaluation display helpers
# ---------------------------------------------------------------------------

def _print_step_trace(trace: ExecutionTrace) -> None:
    """
    Print the full ExecutionTrace in a readable table for classroom display.

    This is shown AFTER the Orchestrator finishes — it's a clean summary
    of all steps, separate from the inline [TRACE] logs printed during run.

    Teaching note:
      Students can compare the inline logs (printed as they happen)
      with this clean post-run summary to see the full trace at a glance.
    """
    print("\n" + "─" * _WIDTH)
    print("  ★ STEP TRACE SUMMARY")
    print("─" * _WIDTH)

    if not trace.steps:
        print("  (no steps recorded)")
        return

    for i, step in enumerate(trace.steps, start=1):
        print(f"\n  Step {i}: {step.step_id}")
        print(f"    Input  : {str(step.input_data)[:100]}")

        if step.output_data is None:
            print(f"    Output : (none)")
        else:
            print(f"    Output : {str(step.output_data)[:100]}")

        status_icon = "✓" if step.status == "success" else "✗"
        print(f"    Status : {status_icon} {step.status}")

        if step.error:
            print(f"    Error  : {step.error[:80]}")

    print("\n" + "─" * _WIDTH)


def _print_evaluation_summary(trace: ExecutionTrace) -> None:
    """
    Run the Evaluator over all StepTraces and display the results.

    Teaching note:
      This is post-hoc evaluation — done in the playground purely for display.
      The Orchestrator already called Evaluator inline (during execution).
      Here we re-evaluate cleanly so students see a tidy summary table.
    """
    evaluator = Evaluator()

    print("\n" + "─" * _WIDTH)
    print("  ★ EVALUATION SUMMARY")
    print("─" * _WIDTH)
    print(f"  {'Step ID':<20} {'Success':<10} {'Score':<8} Feedback")
    print(f"  {'─'*20} {'─'*9} {'─'*7} {'─'*30}")

    for step in trace.steps:
        evaluation = evaluator.evaluate_step(step)
        success_icon = "✓" if evaluation.is_successful else "✗"
        print(
            f"  {evaluation.step_id:<20} "
            f"{success_icon + ' ' + str(evaluation.is_successful):<10} "
            f"{evaluation.score:<8.1f} "
            f"{evaluation.feedback[:45]}"
        )

    print("─" * _WIDTH)


# ---------------------------------------------------------------------------
# Run modes
# ---------------------------------------------------------------------------

def run_demo(orchestrator: Orchestrator) -> None:
    """Run all curated classroom demo scenarios."""
    _banner("SESSION 16: CONTROL LAYER (PART 1) — CLASSROOM DEMO")
    print("""
  Architecture:  Planner → Executor → Validator → Orchestrator
  NEW in S16:    + Trace Layer  (captures step input/output)
                 + Eval Layer   (scores each step deterministically)
  Domain:        HR Leave Management (Acme Corp)

  Each demo shows:
    [PLAN]     → what the Planner decomposed the query into
    [EXECUTE]  → which tool the Executor called and what it returned
    [TRACE] ★  → input, output, and status captured for the step
    [EVAL]  ★  → deterministic score + feedback for the step
    [VALIDATE] → what the Validator approved or rejected
    [FINAL]    → the assembled result

  After each run:
    ★ STEP TRACE SUMMARY   → clean table of all step inputs/outputs/statuses
    ★ EVALUATION SUMMARY   → score and feedback for every step
""")

    for scenario in DEMO_SCENARIOS:
        _demo_header(
            label=scenario["label"],
            description=scenario["description"],
            query=scenario["query"],
        )
        try:
            response, trace = orchestrator.run(scenario["query"])  # ★ unpack tuple
            _print_final_summary(response)
            _print_key_output(response)
            _print_step_trace(trace)              # ★ NEW
            _print_evaluation_summary(trace)      # ★ NEW
        except Exception as exc:
            print(f"\n  [UNEXPECTED ERROR] {exc}")
            print("  Continuing to next scenario...")

    _banner("DEMO COMPLETE — SESSION 16")
    print("""
  What students should take away:

  SESSION 15                           SESSION 16 (adds)
  ┌──────────────────────────────────┬──────────────────────────────────────┐
  │ Planner / Executor / Validator   │ Everything from S15 (unchanged)      │
  │ Orchestrator coordinates flow    │ + Trace layer wraps each step        │
  │ FinalResponse at the end         │ + Evaluator scores every StepTrace   │
  │                                  │ + ExecutionTrace returned with result │
  │                                  │ Agents are STILL stateless           │
  │                                  │ Evaluator only OBSERVES (no control) │
  └──────────────────────────────────┴──────────────────────────────────────┘

  Session 17 will USE these evaluations to make CONTROL decisions:
    retry / skip / replan
""")


def run_single_query(orchestrator: Orchestrator, query: str) -> None:
    """Run a single ad-hoc query."""
    _banner("SESSION 16: CONTROL LAYER — AD-HOC QUERY")
    print(f"\n  Query: {query}\n")
    try:
        response, trace = orchestrator.run(query)  # ★ unpack tuple
        _print_final_summary(response)
        _print_key_output(response)
        _print_step_trace(trace)          # ★ NEW
        _print_evaluation_summary(trace)  # ★ NEW
    except Exception as exc:
        print(f"\n  [UNEXPECTED ERROR] {exc}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """
    Parse CLI arguments and run the appropriate mode.

    Usage:
        python -m app.agents.session16.playground
        python -m app.agents.session16.playground --demo
        python -m app.agents.session16.playground --query "Your question here"
    """
    args = sys.argv[1:]
    orchestrator = Orchestrator()

    if "--query" in args:
        idx = args.index("--query")
        if idx + 1 >= len(args):
            print("Error: --query requires a query string.")
            print('Usage: python -m app.agents.session16.playground --query "Your question"')
            sys.exit(1)
        query = args[idx + 1]
        run_single_query(orchestrator, query)
    else:
        run_demo(orchestrator)


if __name__ == "__main__":
    main()
