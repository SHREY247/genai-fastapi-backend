"""
agents/session14/playground.py
--------------------------------
Session 14: Interactive Playground / Entry Point

Run from repo root:

    # Curated demo mode (3 pre-defined examples)
    python -m app.agents.session14.playground

    # Ad-hoc query mode (single custom prompt)
    python -m app.agents.session14.playground --query "What is the sick leave policy?"

    # Comparison mode: run the same query on Session 13 and 14 side by side
    python -m app.agents.session14.playground --compare

This playground is designed for live classroom use:
  - Each demo prints a clear header so students know which example is running.
  - The agent trace (THOUGHT, ACTION, OBSERVATION, FINAL ANSWER) is printed
    by the agent itself — enhanced with iteration numbers, retry counts, and
    validation error details (Session 14 upgrades).

Teaching context:
  After Session 13 (basic ReAct loop), this playground demonstrates
  the *reliability upgrades*:
    Session 13: the agent works
    Session 14: the agent behaves predictably and fails safely
"""

import sys

from app.agents.session14.agent import ReliablePolicyAgent


# ---------------------------------------------------------------------------
# Curated demo examples
# ---------------------------------------------------------------------------

DEMO_EXAMPLES = [
    {
        "label": "DEMO A — Simple Policy Lookup",
        "description": (
            "A single-tool call. The agent retrieves the annual leave policy "
            "and answers directly. Notice: structured JSON output, validated "
            "before tool dispatch."
        ),
        "goal": "What is the annual leave policy at Acme Corp?",
    },
    {
        "label": "DEMO B — Eligibility Decision",
        "description": (
            "The agent calls check_leave_eligibility to evaluate a specific "
            "employee's situation. Watch the validation layer confirm the tool "
            "name and input schema before execution."
        ),
        "goal": (
            "Employee EMP-1001 has already taken 15 leave days this year. "
            "Can they take 3 more days of annual leave?"
        ),
    },
    {
        "label": "DEMO C — Multi-Step: Eligibility + Draft Email",
        "description": (
            "Multi-tool chain: check eligibility first, then if eligible, "
            "draft an email to the manager. Demonstrates the full reliable "
            "agent loop with structured outputs at every step."
        ),
        "goal": (
            "Employee EMP-1002 has already taken 5 days of annual leave this year. "
            "Check if they can take 3 more days. "
            "If eligible, draft a leave request email to their manager. "
            "The reason for leave is a family vacation."
        ),
    },
]


# ---------------------------------------------------------------------------
# Print helpers
# ---------------------------------------------------------------------------

_WIDTH = 70

def _banner(text: str) -> None:
    """Prints a top-level banner for a section."""
    print("\n" + "#" * _WIDTH)
    print(f"#  {text}")
    print("#" * _WIDTH)


def _demo_header(label: str, description: str, goal: str) -> None:
    """Prints a structured header before each demo run."""
    print("\n" + "=" * _WIDTH)
    print(f"  {label}")
    print("=" * _WIDTH)
    print(f"  Description: {description}")
    print(f"  Goal:        {goal}")
    print("-" * _WIDTH)


def _demo_summary(result: dict) -> None:
    """Prints a post-run summary with Session 14 extra fields."""
    status = "✓ SUCCESS" if result["success"] else "✗ FAILED"
    print(f"\n  [{status}]")
    print(f"    Iterations:         {result['iterations']}")
    print(f"    Total LLM calls:    {result['total_llm_calls']}")
    print(f"    Termination reason: {result['termination_reason']}")

    # Show retry count if any step had retries
    retry_steps = [s for s in result["steps"] if s.get("format_retries", 0) > 0]
    if retry_steps:
        total_retries = sum(s["format_retries"] for s in retry_steps)
        print(f"    Format retries:     {total_retries}")


# ---------------------------------------------------------------------------
# Run modes
# ---------------------------------------------------------------------------

def run_curated_demos(agent: ReliablePolicyAgent) -> None:
    """Runs all 3 pre-defined classroom examples."""
    _banner("SESSION 14: AGENT RELIABILITY — CURATED DEMOS")
    print("""
  Session 14 upgrades the Session 13 agent with:
    1. Structured JSON outputs   (not free-text parsing)
    2. Validation layer          (catch errors before tool calls)
    3. Bounded retry/fallback    (correction prompts, not infinite loops)
    4. Tool selection control    (prompt constraints + validation)
    5. Observability             (iteration, raw output, retries, trace)

  Watch how the agent:
    - Returns JSON on every step       (STRUCTURED OUTPUT)
    - Gets validated before dispatch    (VALIDATION)
    - Self-corrects on format errors    (RETRY)
    - Stops cleanly on completion       (BOUNDED EXECUTION)
""")

    for example in DEMO_EXAMPLES:
        _demo_header(
            label=example["label"],
            description=example["description"],
            goal=example["goal"],
        )
        try:
            result = agent.run(example["goal"])
            _demo_summary(result)
        except Exception as exc:
            print(f"\n  [UNEXPECTED ERROR] {exc}")
            print("  Continuing to next demo...")

    _banner("PLAYGROUND COMPLETE")
    print("""
  Key takeaways for students:

    SESSION 13 → SESSION 14 UPGRADES:
    ┌─────────────────────┬───────────────────────────────────────┐
    │ Session 13          │ Session 14                            │
    ├─────────────────────┼───────────────────────────────────────┤
    │ Free-text parsing   │ JSON-first with text fallback         │
    │ No validation       │ Schema-based validation before call   │
    │ Crash on bad format │ Retry with correction prompt          │
    │ Basic error count   │ Separate format vs tool error tracking│
    │ Simple result dict  │ Structured trace with termination why │
    └─────────────────────┴───────────────────────────────────────┘

  The core loop is the same. The *edges* are what changed.
  Reliability = handling the cases where things go wrong.
""")


def run_single_query(agent: ReliablePolicyAgent, query: str) -> None:
    """Runs a single ad-hoc query."""
    _banner("SESSION 14: AGENT RELIABILITY — AD-HOC QUERY")
    print(f"\n  Query: {query}\n")
    try:
        result = agent.run(query)
        _demo_summary(result)
    except Exception as exc:
        print(f"\n  [UNEXPECTED ERROR] {exc}")


def run_comparison() -> None:
    """
    Runs the same query on Session 13 and Session 14 agents side by side.
    Shows the difference in output format, validation, and observability.
    """
    _banner("SESSION 14: COMPARISON MODE — Session 13 vs Session 14")

    query = (
        "Employee EMP-1001 has already taken 15 days of annual leave this year. "
        "Check if they can take 3 more days."
    )

    print(f"\n  Query: {query}\n")

    # --- Session 13 ---
    print("\n" + "=" * _WIDTH)
    print("  RUNNING: Session 13 (free-text ReAct)")
    print("=" * _WIDTH)
    try:
        from app.agents.session13.agent import PolicyAgent
        agent_v13 = PolicyAgent(max_iterations=6)
        result_v13 = agent_v13.run(query)
        status = "SUCCESS" if result_v13["success"] else "FAILED"
        print(f"\n  [Session 13 {status}] {result_v13['iterations']} iteration(s)")
    except Exception as exc:
        print(f"\n  [Session 13 ERROR] {exc}")

    # --- Session 14 ---
    print("\n" + "=" * _WIDTH)
    print("  RUNNING: Session 14 (structured + validated)")
    print("=" * _WIDTH)
    try:
        agent_v14 = ReliablePolicyAgent(max_iterations=5, max_format_retries=2)
        result_v14 = agent_v14.run(query)
        status = "✓ SUCCESS" if result_v14["success"] else "✗ FAILED"
        print(f"\n  [Session 14 {status}]")
        print(f"    Iterations:         {result_v14['iterations']}")
        print(f"    Total LLM calls:    {result_v14['total_llm_calls']}")
        print(f"    Termination reason: {result_v14['termination_reason']}")
    except Exception as exc:
        print(f"\n  [Session 14 ERROR] {exc}")

    _banner("COMPARISON COMPLETE")
    print("""
  What to notice:
    - Session 13 uses Thought: / Action: / Action Input: (free text)
    - Session 14 uses JSON objects with validation
    - Session 14 reports *why* it stopped (termination_reason)
    - Session 14 counts total LLM calls including retries
    - Both produce the same answer — but Session 14 is more predictable
""")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """
    Parses CLI arguments and runs the appropriate demo mode.

    Usage:
        python -m app.agents.session14.playground
        python -m app.agents.session14.playground --query "Your question here"
        python -m app.agents.session14.playground --compare
    """
    args = sys.argv[1:]

    if "--compare" in args:
        run_comparison()
    elif "--query" in args:
        idx = args.index("--query")
        if idx + 1 >= len(args):
            print("Error: --query requires a query string argument.")
            print('Usage: python -m app.agents.session14.playground --query "Your question"')
            sys.exit(1)
        query = args[idx + 1]
        agent = ReliablePolicyAgent(max_iterations=5, max_format_retries=2)
        run_single_query(agent, query)
    else:
        agent = ReliablePolicyAgent(max_iterations=5, max_format_retries=2)
        run_curated_demos(agent)


if __name__ == "__main__":
    main()
