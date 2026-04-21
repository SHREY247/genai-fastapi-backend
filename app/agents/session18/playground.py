"""
agents/session18/playground.py
--------------------------------
Session 18: CLI Playground

Usage:
  python -m app.agents.session18.playground --scenario customer_missing
  python -m app.agents.session18.playground --scenario transient_timeout
  python -m app.agents.session18.playground --scenario strategy_failure
  python -m app.agents.session18.playground --scenario replan_loop
  python -m app.agents.session18.playground            # runs all four

Output includes:
  • Original plan (step list)
  • Per-step: execution result, step evaluation, plan evaluation, control action
  • Replan events (what changed, why)
  • Loop guard events (if triggered)
  • Final outcome summary
  • Execution memory snapshot

This output is designed to be readable in a classroom setting where the
instructor is projecting the terminal and walking through each component.
"""

from __future__ import annotations
import sys

from app.agents.session18.planner import build_plan
from app.agents.session18.orchestrator import Orchestrator, RunResult
from app.agents.session18.memory import ExecutionMemory
from app.agents.session18.scenarios import SCENARIOS, reset_counters


# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------

_W = 70


def _banner(title: str) -> None:
    print("\n" + "█" * _W)
    print(f"█{'':^{_W - 2}}█")
    print(f"█  {title:<{_W - 4}}█")
    print(f"█{'':^{_W - 2}}█")
    print("█" * _W)


def _section_header(title: str) -> None:
    print("\n" + "─" * _W)
    print(f"  ▶  {title}")
    print("─" * _W)


def _print_scenario_intro(key: str, scenario: dict) -> None:
    width = _W
    print("\n" + "=" * width)
    print(f"  {scenario['label']}")
    print("=" * width)
    print(f"  Description : {scenario['description']}")
    print(f"  Expected    : {scenario['expected']}")
    print("─" * width)


def _print_run_summary(result: RunResult) -> None:
    """Print the post-run summary in a classroom-friendly format."""
    status = "✓ SUCCESS" if result.success else "✗ FAILED"
    width = _W

    print()
    print(f"  ┌── POST-RUN SUMMARY {'─' * (width - 22)}┐")
    print(f"  │  Status          : {status}")
    print(f"  │  Goal            : {result.goal[:50]}")
    print(f"  │  Replan count    : {result.replan_count}")
    print(f"  │  Steps in plan   : {len(result.final_plan.steps)}")
    print(f"  │  Steps traced    : {len(result.execution_trace.steps)}")

    for trace in result.execution_trace.steps:
        icon = "✓" if trace.status == "success" else "✗"
        print(f"  │    {icon} {trace.step_id}: {trace.status}")

    if result.stop_reason:
        # Word-wrap the stop reason at 55 chars
        reason = result.stop_reason
        print(f"  │  Stop reason     : {reason[:55]}")
        if len(reason) > 55:
            print(f"  │                    {reason[55:110]}")

    if result.final_output:
        output_str = str(result.final_output)[:60]
        print(f"  │  Final output    : {output_str}")

    print(f"  └{'─' * (width - 4)}┘")


def _print_memory(memory: ExecutionMemory) -> None:
    print()
    print("─" * _W)
    print("  ★ EXECUTION MEMORY SNAPSHOT")
    print("─" * _W)
    print(memory.summary())
    print("─" * _W)


def _print_replan_log(result: RunResult) -> None:
    """Show a clean log of all replan events."""
    revisions = result.memory.replan_history
    if not revisions:
        return
    print()
    print("─" * _W)
    print("  ⟳ REPLAN EVENT LOG")
    print("─" * _W)
    for i, rev in enumerate(revisions, 1):
        print(f"  [{i}] type={rev.revision_type.upper()}")
        print(f"       reason: {rev.revision_reason[:80]}")
        print(f"       changed steps: {rev.changed_steps}")
        print(f"       plan hash: {rev.old_plan_id} → {rev.new_plan_id}")
    print("─" * _W)


# ---------------------------------------------------------------------------
# Scenario runner
# ---------------------------------------------------------------------------

def run_scenario(key: str) -> None:
    """Run a single teaching scenario end-to-end."""
    scenario = SCENARIOS[key]
    _print_scenario_intro(key, scenario)

    # Reset any module-level counters in scenarios.py
    reset_counters()

    # Build the initial plan for this scenario
    plan = build_plan(scenario["plan_key"])

    # Run through the orchestrator
    orchestrator = Orchestrator(max_retries_per_step=1, max_total_replans=3)
    result = orchestrator.run(plan=plan, tool_registry=scenario["tools"])

    # Output post-run summaries
    _print_run_summary(result)
    _print_replan_log(result)
    _print_memory(result.memory)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    args = sys.argv[1:]

    _banner("SESSION 18: PLAN VALIDITY, FAILURE PROPAGATION & REPLANNING")

    if "--scenario" in args:
        idx = args.index("--scenario")
        try:
            key = args[idx + 1]
        except IndexError:
            print("Error: --scenario requires a value.")
            print("Valid options:", ", ".join(SCENARIOS.keys()))
            sys.exit(1)

        if key not in SCENARIOS:
            print(f"Error: unknown scenario '{key}'")
            print("Valid options:", ", ".join(SCENARIOS.keys()))
            sys.exit(1)

        run_scenario(key)

    else:
        # No --scenario flag → run all four in sequence
        print("\n  Running all four teaching scenarios in sequence...\n")
        for key in SCENARIOS:
            run_scenario(key)
            print()

    print()
    _banner("SESSION 18 COMPLETE")
    print()


if __name__ == "__main__":
    main()
