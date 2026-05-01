"""
Session 22 — Demo: Resume After Human Review
==============================================
This demo shows the full interrupt → resume cycle in a single process.

It demonstrates:
    1. Start a high-risk case → graph interrupts at human_review
    2. Inspect the paused state
    3. Resume with human feedback via Command(resume=...)
    4. Graph continues: draft_response → finalize_case → END
    5. Final response incorporates the human feedback
    6. Audit log is continuous from start to finish

Production note:
    In a real system, steps 1 and 3 would happen in DIFFERENT processes
    (e.g., the graph runs in a backend worker, the human reviews in a UI,
    and the resume call comes from an API endpoint). This works because
    the checkpointer persists state durably (PostgreSQL, Redis, etc.).

    Here we use MemorySaver (in-memory), so the entire cycle must happen
    in one process. The pattern is identical — only the storage backend
    changes in production.

Run from project root:
    python -m app.agents.session22.demo_resume
"""

from langgraph.types import Command

from app.agents.session22.graph import compile_graph
from app.agents.session22.state import create_initial_state


def main() -> None:
    print("=" * 70)
    print("Session 22 — Resume Demo (Full Interrupt → Resume Cycle)")
    print("=" * 70)

    # ── 1. Build initial state (same high-risk case) ──
    initial_state = create_initial_state(
        case_id="CASE-3001",
        thread_id="thread-resume-demo-001",
        customer_message=(
            "I was charged twice. If this is not fixed, "
            "I will file a legal complaint."
        ),
    )

    print(f"\n📋 Case ID:  {initial_state['case_id']}")
    print(f"🧵 Thread:   {initial_state['thread_id']}")
    print(f"💬 Message:  {initial_state['customer_message']}")

    # ── 2. Compile graph (shared checkpointer for the full cycle) ──
    graph = compile_graph()
    config = {"configurable": {"thread_id": initial_state["thread_id"]}}

    # ── 3. First invoke — will interrupt at human_review ──
    print("\n" + "─" * 70)
    print("PHASE 1: Initial execution → interrupt")
    print("─" * 70)

    result1 = graph.invoke(initial_state, config=config)
    interrupts = result1.get("__interrupt__", [])

    if not interrupts:
        print("⚠️  Expected interrupt but graph completed!")
        return

    print("⏸️  Graph paused at human_review.")
    print(f"   Category:     {result1.get('category')}")
    print(f"   Risk Level:   {result1.get('risk_level')}")
    print(f"   Audit entries: {len(result1.get('audit_log', []))}")

    # ── 4. Human provides feedback ──
    human_feedback = (
        "Apologize for the billing issue, do not admit legal fault, "
        "and say the billing team will verify the duplicate charge."
    )

    print("\n" + "─" * 70)
    print("PHASE 2: Human review")
    print("─" * 70)
    print(f"👤 Human feedback:\n   \"{human_feedback}\"")

    # ── 5. Resume — graph continues from the interrupt point ──
    print("\n" + "─" * 70)
    print("PHASE 3: Resume → draft_response → finalize_case → END")
    print("─" * 70)

    print("▶ Resuming graph with Command(resume=feedback)...")
    result2 = graph.invoke(Command(resume=human_feedback), config=config)

    # ── 6. Display final results ──
    print("\n" + "─" * 70)
    print("✅ GRAPH COMPLETED — Final State")
    print("─" * 70)
    print(f"  Case ID:        {result2.get('case_id')}")
    print(f"  Category:       {result2.get('category')}")
    print(f"  Risk Level:     {result2.get('risk_level')}")
    print(f"  Human Review:   {result2.get('requires_human_review')}")
    print(f"  Human Feedback: {result2.get('human_feedback', '(none)')[:60]}...")
    print(f"  Status:         {result2.get('status')}")

    print("\n📝 Final Response:")
    print("─" * 40)
    print(result2.get("final_response", "(none)"))

    # ── 7. Full audit log (continuous from start) ──
    print("\n📜 Full Audit Log (continuous across interrupt/resume):")
    print("─" * 40)
    for i, entry in enumerate(result2.get("audit_log", []), 1):
        print(f"  {i}. {entry}")

    # ── 8. Teaching summary ──
    print("\n" + "─" * 70)
    print("🔑 Key Teaching Points:")
    print("  • Resume continued the SAME execution — it did not restart.")
    print("  • The audit log is continuous across the interrupt/resume boundary.")
    print("  • Human feedback was injected into state via Command(resume=...).")
    print("  • draft_response used the feedback to shape the final response.")
    print("  • The thread_id identifies this specific execution instance.")
    print("  • With a durable checkpointer (PostgreSQL), this would work")
    print("    across process restarts — the pattern is identical.")
    print("─" * 70)

    print("\n" + "=" * 70)
    print("Demo complete.")
    print("=" * 70)


if __name__ == "__main__":
    main()
