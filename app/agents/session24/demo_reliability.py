"""
Session 24 — Demo: Production Reliability for Agentic Systems
===============================================================
This demo does NOT build a new agent workflow.
It traces, evaluates, and replays the Session 23 multi-agent graph.

Run from project root:
    python -m app.agents.session24.demo_reliability
"""

from app.agents.session24.eval_cases import DEFAULT_HUMAN_FEEDBACK, EVAL_CASES
from app.agents.session24.evaluator import (
    evaluate_final_state,
    print_evaluation_result,
    print_evaluation_summary,
)
from app.agents.session24.replay import (
    compare_runs,
    print_comparison,
    replay_case,
    run_case,
)
from app.agents.session24.trace import build_trace_from_state, print_workflow_trace
from app.agents.session23.graph import compile_graph


def _section(title: str) -> None:
    print(f"\n\n{'=' * 70}")
    print(f"  {title}")
    print(f"{'=' * 70}")


def main() -> None:
    _section("Session 24: Production Reliability for Agentic Systems")
    print(
        "\n  We are NOT building a new agent.\n"
        "  We are tracing and evaluating the Session 23 multi-agent workflow.\n"
        "\n  Key insight:\n"
        "    State tells what the system knows.\n"
        "    Trace tells how it got there.\n"
        "    Evaluation tells whether it was correct.\n"
    )

    graph = compile_graph()

    # ── Demo 1: Trace Low-Risk Run ──
    _section("Demo 1: Trace Low-Risk Run")
    low_risk_case = EVAL_CASES[0]
    print(f"\n  Input: \"{low_risk_case.input_message}\"")

    lr_state = run_case(low_risk_case, graph=graph)
    lr_trace = build_trace_from_state(
        lr_state, run_id="demo-low-risk",
        was_interrupted=lr_state.get("_was_interrupted", False),
    )
    print_workflow_trace(lr_trace)

    lr_eval = evaluate_final_state(low_risk_case, lr_state, lr_trace)
    print_evaluation_result(lr_eval)

    # ── Demo 2: Trace High-Risk Run with Resume ──
    _section("Demo 2: Trace High-Risk Run with Resume")
    high_risk_case = EVAL_CASES[1]
    print(f"\n  Input: \"{high_risk_case.input_message}\"")
    print(f"  Human feedback: \"{DEFAULT_HUMAN_FEEDBACK}\"")

    hr_state = run_case(high_risk_case, graph=graph)
    hr_trace = build_trace_from_state(
        hr_state, run_id="demo-high-risk",
        was_interrupted=hr_state.get("_was_interrupted", False),
    )
    print_workflow_trace(hr_trace)

    print(f"\n  Category:       {hr_state.get('category')}")
    print(f"  Risk Level:     {hr_state.get('risk_level')}")
    print(f"  Human Review:   {hr_state.get('requires_human_review')}")
    print(f"  Final Status:   {hr_state.get('status')}")
    print(f"  Was Interrupted: {hr_state.get('_was_interrupted')}")

    hr_eval = evaluate_final_state(high_risk_case, hr_state, hr_trace)
    print_evaluation_result(hr_eval)

    # ── Demo 3: Run Evaluation Suite ──
    _section("Demo 3: Run Evaluation Suite (All Cases)")
    print(f"\n  Running {len(EVAL_CASES)} evaluation cases...")

    all_results = []
    for case in EVAL_CASES:
        state = run_case(case, graph=graph)
        result = evaluate_final_state(case, state)
        all_results.append(result)

    print_evaluation_summary(all_results)

    # ── Demo 4: Replay Concept ──
    _section("Demo 4: Replay — Regression Detection")
    replay_case_obj = EVAL_CASES[1]
    print(f"\n  Replaying: \"{replay_case_obj.name}\"")
    print(f"  Running the same case twice to verify consistency...")

    run1 = run_case(replay_case_obj, graph=graph)
    run2 = run_case(replay_case_obj, graph=graph)

    comparison = compare_runs(run1, run2)
    print_comparison(comparison)

    if comparison["consistent"]:
        print("\n  Deterministic behavior confirmed — same input produces same route/risk/HITL.")
    else:
        print("\n  WARNING: Runs diverged! Investigate non-determinism.")

    # ── Teaching Summary ──
    _section("Session 24 Key Teaching Points")
    print("  \u2022 Logs tell you what happened. Traces show how the system moved.")
    print("  \u2022 State tells what the system knows. Trace tells how it got there.")
    print("  \u2022 Evaluation tells whether it was correct.")
    print("  \u2022 Agentic evaluation checks the path, not only the final response.")
    print("  \u2022 Do not use LLM-as-judge for things deterministic code can verify.")
    print("  \u2022 Replay requires storing enough information to reproduce the run.")
    print("  \u2022 Session 24 does not build a new agent.")
    print("  \u2022 It makes the existing agentic system inspectable and testable.")
    print(f"{'=' * 70}")
    print("Demo complete.\n")


if __name__ == "__main__":
    main()
