"""
agents/session13/playground.py
--------------------------------
Session 13: Interactive Playground / Entry Point

Run from repo root:

    # Curated demo mode (3 pre-defined examples)
    python -m app.agents.session13.playground

    # Ad-hoc query mode (single custom prompt)
    python -m app.agents.session13.playground --query "What is the sick leave policy?"

This script is designed for live classroom use:
  - Each example prints a clear header so students know which demo is running.
  - The agent trace (THOUGHT, ACTION, OBSERVATION, FINAL ANSWER) is printed by the agent itself.
  - Errors in one example do not abort the rest.

Teaching context:
  After seeing Sessions 7–12 (RAG pipelines, retrieval, evaluation),
  this playground demonstrates the architectural shift:
    RAG: retrieve → answer
    Agent: decide → act → observe → decide → ... → answer
"""

import sys

from app.agents.session13.agent import PolicyAgent


# ---------------------------------------------------------------------------
# Curated demo examples
# ---------------------------------------------------------------------------

# Each entry is a dict with a label (displayed as a header) and the goal string.
DEMO_EXAMPLES = [
    {
        "label": "DEMO A — Simple Policy Lookup",
        "description": (
            "A single-tool call. The agent retrieves the annual leave policy "
            "and answers directly. Demonstrates the simplest agentic step."
        ),
        "goal": "What is the annual leave policy at Acme Corp?",
    },
    {
        "label": "DEMO B — Eligibility Check",
        "description": (
            "The agent calls check_leave_eligibility to evaluate a specific "
            "employee's situation. Shows policy-driven decision making."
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
            "draft an email to the manager. This is the full agentic loop."
        ),
        "goal": (
            "Employee EMP-1001 has already taken 15 days of annual leave this year. "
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
    """Prints a top-level banner for a demo section."""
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
    """Prints a short post-run summary."""
    status = "SUCCESS" if result["success"] else "FAILED"
    print(f"\n  [{status}] Completed in {result['iterations']} iteration(s).")


# ---------------------------------------------------------------------------
# Run modes
# ---------------------------------------------------------------------------

def run_curated_demos(agent: PolicyAgent) -> None:
    """Runs all 3 pre-defined classroom examples."""
    _banner("SESSION 13: AGENTIC FOUNDATIONS — CURATED DEMOS")
    print("""
  This playground demonstrates the ReAct (Reason + Act) agent loop.
  Watch how the agent:
    1. Reasons about which tool to call  (THOUGHT)
    2. Calls the tool                    (ACTION)
    3. Reads the result                  (OBSERVATION)
    4. Decides what to do next
    5. Eventually produces               (FINAL ANSWER)

  Compare this to RAG: retrieve → answer (no iteration, no decision).
""")

    for i, example in enumerate(DEMO_EXAMPLES, 1):
        _demo_header(
            label=example["label"],
            description=example["description"],
            goal=example["goal"],
        )
        try:
            result = agent.run(example["goal"])
            _demo_summary(result)
        except Exception as exc:
            # Catch-all so one failed demo does not abort the rest
            print(f"\n  [UNEXPECTED ERROR] {exc}")
            print("  Continuing to next demo...")

    # Final wrap-up
    _banner("PLAYGROUND COMPLETE")
    print("""
  Key takeaways for students:
    - An agent is a control loop, not a single LLM call.
    - Tools are plain Python functions — the LLM decides which to call.
    - The scratchpad (Thought/Action/Observation) is the agent's "working memory".
    - Safety: max_iterations and consecutive-failure caps prevent infinite loops.
    - Architecture: agent module is entirely separate from app/rag/ — no coupling.
""")


def run_single_query(agent: PolicyAgent, query: str) -> None:
    """Runs a single ad-hoc query."""
    _banner("SESSION 13: AGENTIC FOUNDATIONS — AD-HOC QUERY")
    print(f"\n  Query: {query}\n")
    try:
        result = agent.run(query)
        _demo_summary(result)
    except Exception as exc:
        print(f"\n  [UNEXPECTED ERROR] {exc}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """
    Parses CLI arguments and runs the appropriate demo mode.

    Usage:
        python -m app.agents.session13.playground
        python -m app.agents.session13.playground --query "Your question here"
    """
    args = sys.argv[1:]

    # Initialise the agent (shared across all examples)
    agent = PolicyAgent(max_iterations=6)

    if "--query" in args:
        # Ad-hoc mode: extract the query string after --query
        idx = args.index("--query")
        if idx + 1 >= len(args):
            print("Error: --query requires a query string argument.")
            print('Usage: python -m app.agents.session13.playground --query "Your question"')
            sys.exit(1)
        query = args[idx + 1]
        run_single_query(agent, query)
    else:
        # Default: curated demo mode
        run_curated_demos(agent)


if __name__ == "__main__":
    main()
