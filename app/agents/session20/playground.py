"""
agents/session20/playground.py
--------------------------------
Session 20: CLI Playground — Evaluation & Trace Debugging Demo

Usage:
  python3 -m app.agents.session20.playground

Output includes:
  • Decision Trace (from Session 19 DecisionEngine)
  • Execution result (from Session 18 via Session 19 Orchestrator)
  • Evaluation Result (three-score breakdown + overall)
  • Trace Debug Report (root-cause analysis)

Two demo scenarios:
  Demo 1 — Normal case: everything works, evaluation passes
  Demo 2 — Debug case:  artificially bad decision triggers debugging

This is designed for classroom projection where the instructor walks
through each output section and explains what the system "sees."
"""

from __future__ import annotations
import sys

# Session 19 imports — reuse the decision + execution pipeline
from app.agents.session19.decision_engine import DecisionEngine
from app.agents.session19.orchestrator import Orchestrator, RunResult
from app.agents.session19.models import DecisionTrace, Strategy

# Session 20 imports — the new evaluation + debugging layer
from app.agents.session20.models import EvaluationResult, TraceDebugReport
from app.agents.session20.evaluation_engine import EvaluationEngine
from app.agents.session20.trace_debugger import TraceDebugger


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


def _print_decision_summary(dt: DecisionTrace) -> None:
    """Compact decision trace — full detail was shown in Session 19."""
    _section_header("DECISION TRACE (summary)")

    print(f"\n  Strategies generated: {len(dt.strategies)}")
    if dt.rejected_strategies:
        print(f"  Rejected by constraints: {', '.join(dt.rejected_strategies)}")

    # Show scores
    sorted_scores = sorted(dt.scores.items(), key=lambda x: x[1], reverse=True)
    print(f"\n  Strategy Scores:")
    for rank, (name, score) in enumerate(sorted_scores, 1):
        marker = " ★" if name == dt.selected_strategy else ""
        print(f"    {rank}. {name:<30} {score:.3f}{marker}")

    print(f"\n  ✅ Selected: {dt.selected_strategy}")


def _print_execution_summary(result: RunResult) -> None:
    """Compact execution summary."""
    _section_header("EXECUTION SUMMARY")

    status = "✓ SUCCESS" if result.success else "✗ FAILED"
    print(f"\n  Status: {status}")
    print(f"  Steps traced: {len(result.execution_trace.steps)}")

    for trace in result.execution_trace.steps:
        icon = "✓" if trace.status == "success" else "✗"
        print(f"    {icon} {trace.step_id}: {trace.status}")

    if result.stop_reason:
        print(f"  Stop reason: {result.stop_reason[:60]}")


def _print_evaluation_result(ev: EvaluationResult) -> None:
    """Print the three-score evaluation breakdown."""
    _section_header("EVALUATION RESULT")

    def _bar(score: float) -> str:
        filled = int(score * 20)
        return "█" * filled + "░" * (20 - filled)

    print()
    print(f"    Decision Quality:     {ev.decision_quality_score:.3f}  {_bar(ev.decision_quality_score)}")
    print(f"    Constraint Adherence: {ev.constraint_adherence_score:.3f}  {_bar(ev.constraint_adherence_score)}")
    print(f"    Execution Success:    {ev.execution_success_score:.3f}  {_bar(ev.execution_success_score)}")
    print()
    print(f"    Overall Score:        {ev.overall_score:.3f}  {_bar(ev.overall_score)}")
    print(f"    (weights: decision=40%, constraint=30%, execution=30%)")

    if ev.failure_points:
        print(f"\n  Failure Points:")
        for fp in ev.failure_points:
            print(f"    ⚠ {fp}")

    if ev.recommendations:
        print(f"\n  Recommendations:")
        for rec in ev.recommendations:
            print(f"    💡 {rec}")


def _print_debug_report(report: TraceDebugReport) -> None:
    """Print the trace debug report."""
    _section_header("TRACE DEBUG REPORT")

    print(f"\n  Selected Strategy:  {report.selected_strategy}")
    if report.rejected_strategies:
        print(f"  Rejected Strategies: {', '.join(report.rejected_strategies)}")

    print(f"\n  Detected Issues:")
    for issue in report.detected_issues:
        print(f"    🔍 {issue}")

    print(f"\n  Root Cause:")
    print(f"    🎯 {report.root_cause}")

    print(f"\n  Recommended Fix:")
    print(f"    🔧 {report.recommended_fix}")


# ---------------------------------------------------------------------------
# Demo 1 — Normal Case (happy path)
# ---------------------------------------------------------------------------

def run_normal_demo() -> None:
    """
    Demo 1: Everything works correctly.

    The decision engine selects the best strategy, execution succeeds,
    and the evaluation confirms the decision was good.

    Teaching point:
      "When everything works, the evaluation is boring — and that's
      exactly what you want.  A clean trace debug report means the
      system is operating correctly."
    """
    _section_header("DEMO 1: NORMAL CASE — Good Decision, Successful Execution")
    query = "Best way to evaluate LLM performance"
    print(f"\n  Query: \"{query}\"")

    # Step 1: Run the full Session 19 pipeline (decide + execute)
    orchestrator = Orchestrator(max_retries_per_step=1, max_total_replans=3)
    result = orchestrator.run(query=query, tool_registry={})

    _print_decision_summary(result.decision_trace)
    _print_execution_summary(result)

    # Step 2: Session 20 — Evaluate the decision
    evaluator = EvaluationEngine()
    evaluation = evaluator.evaluate(
        decision_trace=result.decision_trace,
        execution_trace=result.execution_trace,
    )
    _print_evaluation_result(evaluation)

    # Step 3: Session 20 — Debug the trace
    debugger = TraceDebugger()
    report = debugger.debug(
        decision_trace=result.decision_trace,
        evaluation_result=evaluation,
    )
    _print_debug_report(report)


# ---------------------------------------------------------------------------
# Demo 2 — Debug Case (artificially bad decision)
# ---------------------------------------------------------------------------

def run_debug_demo() -> None:
    """
    Demo 2: Simulate a suspicious decision to trigger debugging.

    We tamper with the DecisionTrace to simulate a scenario where
    the WRONG strategy was selected — as if the selector had a bug.

    Teaching point:
      "This is why traces exist.  Without the trace, you'd see 'it
      worked' and move on.  With the trace, the evaluator catches
      that a suboptimal strategy was chosen — even though execution
      succeeded.  That's the difference between LOGGING and DEBUGGING."
    """
    _section_header("DEMO 2: DEBUG CASE — Suboptimal Decision Detected")
    query = "Best way to evaluate LLM performance"
    print(f"\n  Query: \"{query}\"")

    # Step 1: Run the normal pipeline
    orchestrator = Orchestrator(max_retries_per_step=1, max_total_replans=3)
    result = orchestrator.run(query=query, tool_registry={})

    # Step 2: TAMPER with the decision trace to simulate a bug
    # We swap the selected strategy to a lower-scoring one.
    # This simulates what would happen if the selector had a bug.
    tampered_trace = _tamper_decision_trace(result.decision_trace)

    print("\n  ⚠ SIMULATED BUG: selected_strategy was changed to a lower-scoring option.\n")
    _print_decision_summary(tampered_trace)
    _print_execution_summary(result)

    # Step 3: Evaluate with the tampered trace
    evaluator = EvaluationEngine()
    evaluation = evaluator.evaluate(
        decision_trace=tampered_trace,
        execution_trace=result.execution_trace,
    )
    _print_evaluation_result(evaluation)

    # Step 4: Debug the tampered trace
    debugger = TraceDebugger()
    report = debugger.debug(
        decision_trace=tampered_trace,
        evaluation_result=evaluation,
    )
    _print_debug_report(report)


def _tamper_decision_trace(original: DecisionTrace) -> DecisionTrace:
    """
    Create a copy of the DecisionTrace with a deliberately wrong selection.

    We pick the LOWEST-scoring strategy as the selected one,
    simulating a selector bug.

    Teaching note:
      In production, this kind of bug might come from:
        - A race condition in async code
        - A sorting error (ascending instead of descending)
        - Score mutation between evaluation and selection
    """
    if len(original.scores) < 2:
        # Can't create a mismatch with fewer than 2 strategies
        return original

    # Pick the lowest-scoring strategy instead of the highest
    worst_name = min(original.scores, key=original.scores.get)

    return DecisionTrace(
        strategies=original.strategies,
        scores=original.scores,
        selected_strategy=worst_name,    # ← THE BUG: wrong strategy
        reasoning=f"[TAMPERED] Selector chose '{worst_name}' instead of the best.",
        rejected_strategies=original.rejected_strategies,
        rejection_reasons=original.rejection_reasons,
        constraints_applied=original.constraints_applied,
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    _banner("SESSION 20: EVALUATION & TRACE DEBUGGING")

    # Demo 1: Normal case
    run_normal_demo()

    print("\n\n")
    _banner("SWITCHING TO DEBUG SCENARIO")

    # Demo 2: Debug case
    run_debug_demo()

    print()
    _banner("SESSION 20 COMPLETE")
    print()


if __name__ == "__main__":
    main()
