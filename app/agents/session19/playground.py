"""
agents/session19/playground.py
--------------------------------
Session 19: CLI Playground — Decision Layer Demo

Usage:
  python3 -m app.agents.session19.playground
  python3 -m app.agents.session19.playground --query "Summarize a policy document"

Output includes:
  • Generated strategies (with cost, latency, risk)
  • Evaluation scores for each strategy
  • Selected strategy and reasoning
  • Converted plan (strategy → PlanSteps)
  • Execution result (delegated to Session 18)
  • Final summary

This is designed for classroom projection — every output is labelled
and formatted so the instructor can walk through each stage.
"""

from __future__ import annotations
import sys

from app.agents.session19.orchestrator import Orchestrator, RunResult
from app.agents.session19.decision_engine import DecisionEngine
from app.agents.session19.models import DecisionTrace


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


def _print_strategies_detail(dt: DecisionTrace) -> None:
    """Print detailed strategy information for the classroom."""
    _section_header("GENERATED STRATEGIES")

    for i, strategy in enumerate(dt.strategies, 1):
        print(f"\n  Strategy {i}: {strategy.name}")
        print(f"  {'─' * 40}")
        print(f"    Estimated Cost:    {strategy.estimated_cost:.1f} / 10")
        print(f"    Estimated Latency: {strategy.estimated_latency:.1f} / 10")
        print(f"    Risk Level:        {strategy.risk_level}")
        print(f"    Steps:")
        for j, step in enumerate(strategy.steps, 1):
            print(f"      {j}. {step}")


def _print_constraint_filter(dt: DecisionTrace) -> None:
    """Print the constraint filtering results."""
    _section_header("CONSTRAINT FILTERING")

    # Show the constraints that were applied
    if dt.constraints_applied:
        print(f"\n  Constraints:")
        for key, val in dt.constraints_applied.items():
            print(f"    {key}: {val}")

    # Show rejected strategies with reasons
    if dt.rejected_strategies:
        print(f"\n  Rejected ({len(dt.rejected_strategies)}):")
        for name in dt.rejected_strategies:
            reason = dt.rejection_reasons.get(name, "unknown")
            print(f"    ✗ {name}")
            print(f"      → {reason}")
    else:
        print(f"\n  No strategies rejected — all passed constraints.")

    surviving = len(dt.strategies) - len(dt.rejected_strategies)
    print(f"\n  Surviving: {surviving} of {len(dt.strategies)} strategies")


def _print_scores(dt: DecisionTrace) -> None:
    """Print the scoring breakdown."""
    _section_header("STRATEGY SCORES (surviving only)")

    sorted_scores = sorted(dt.scores.items(), key=lambda x: x[1], reverse=True)
    print()
    for rank, (name, score) in enumerate(sorted_scores, 1):
        bar_len = int(score * 8)  # Visual bar scaled to score
        bar = "█" * bar_len + "░" * max(0, 20 - bar_len)
        marker = " ← SELECTED" if name == dt.selected_strategy else ""
        print(f"    {rank}. {name:<30} {score:.3f}  {bar}{marker}")
    print()


def _print_selection(dt: DecisionTrace) -> None:
    """Print the selection result."""
    _section_header("STRATEGY SELECTION")
    print(f"\n  ✅ Selected: {dt.selected_strategy}")
    print(f"\n  Reasoning:")
    for line in dt.reasoning.split("\n"):
        print(f"    {line}")


def _print_run_summary(result: RunResult) -> None:
    """Print the final run summary."""
    status = "✓ SUCCESS" if result.success else "✗ FAILED"

    print()
    print(f"  ┌── FINAL SUMMARY {'─' * (_W - 19)}┐")
    print(f"  │  Status           : {status}")
    print(f"  │  Goal             : {result.goal[:50]}")
    print(f"  │  Strategy Used    : {result.decision_trace.selected_strategy}")
    print(f"  │  Replan Count     : {result.replan_count}")
    print(f"  │  Steps in Plan    : {len(result.final_plan.steps)}")
    print(f"  │  Steps Traced     : {len(result.execution_trace.steps)}")

    for trace in result.execution_trace.steps:
        icon = "✓" if trace.status == "success" else "✗"
        print(f"  │    {icon} {trace.step_id}: {trace.status}")

    if result.stop_reason:
        print(f"  │  Stop Reason      : {result.stop_reason[:55]}")

    print(f"  └{'─' * (_W - 4)}┘")


# ---------------------------------------------------------------------------
# Demo runner
# ---------------------------------------------------------------------------

def run_demo(query: str) -> None:
    """Run the full Decision Layer demo for a single query."""

    # ── Step 1: Show the Decision Engine in isolation ─────────────────
    _section_header("PHASE 1: DECISION ENGINE (standalone)")
    print(f"\n  Query: \"{query}\"")

    engine = DecisionEngine()
    decision = engine.decide(query)

    _print_strategies_detail(decision)
    _print_constraint_filter(decision)
    _print_scores(decision)
    _print_selection(decision)

    # ── Step 2: Run full orchestration (Decision + Execution) ─────────
    #
    # Teaching note:
    #   We pass an empty dict as tool_registry.  The Session 19
    #   orchestrator auto-creates mock tools for every tool_name
    #   in the generated plan.  This lets us demo the full pipeline
    #   without pre-registering tools.
    #
    _section_header("PHASE 2: FULL ORCHESTRATION (Decision → Execution)")
    print(f"\n  Running the selected strategy through the execution pipeline...\n")

    orchestrator = Orchestrator(max_retries_per_step=1, max_total_replans=3)
    result = orchestrator.run(
        query=query,
        tool_registry={},   # empty → orchestrator auto-builds mock tools
    )

    # ── Step 3: Final summary ─────────────────────────────────────────
    _section_header("PHASE 3: RESULTS")
    _print_run_summary(result)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    args = sys.argv[1:]

    _banner("SESSION 19: DECISION LAYER — STRATEGY GENERATION & SELECTION")

    # Default demo query
    default_query = "Best way to evaluate LLM performance"

    if "--query" in args:
        idx = args.index("--query")
        try:
            query = args[idx + 1]
        except IndexError:
            print("Error: --query requires a value.")
            sys.exit(1)
    else:
        query = default_query

    # Run the main demo
    run_demo(query)

    # ── Bonus: show a second query to demonstrate domain adaptation ───
    if "--query" not in args:
        print("\n\n")
        _banner("BONUS DEMO: DIFFERENT DOMAIN")
        run_demo("Generate customer retention email")

    print()
    _banner("SESSION 19 COMPLETE")
    print()


if __name__ == "__main__":
    main()
