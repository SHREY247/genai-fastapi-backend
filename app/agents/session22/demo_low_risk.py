"""
Session 22 — Demo: Low-Risk Case (No Interrupt)
=================================================
This demo runs a low-risk customer message through the full graph.

Expected behavior:
    1. classify_case → billing/refund
    2. check_policy  → billing policy retrieved
    3. assess_risk   → low risk, no human review needed
    4. route_by_risk → skips human_review, goes to draft_response
    5. draft_response → generates a helpful billing response
    6. finalize_case  → seals the case

The graph runs to completion with no interrupts.

Run from project root:
    python -m app.agents.session22.demo_low_risk
"""

from app.agents.session22.graph import compile_graph
from app.agents.session22.state import create_initial_state


def main() -> None:
    print("=" * 70)
    print("Session 22 — Low-Risk Demo (No Interrupt)")
    print("=" * 70)

    # ── 1. Build initial state ──
    initial_state = create_initial_state(
        case_id="CASE-1001",
        thread_id="thread-low-risk-001",
        customer_message="Hi, can you tell me the status of my refund?",
    )

    print(f"\n📋 Case ID:  {initial_state['case_id']}")
    print(f"🧵 Thread:   {initial_state['thread_id']}")
    print(f"💬 Message:  {initial_state['customer_message']}")

    # ── 2. Compile graph with checkpointer ──
    graph = compile_graph()
    config = {"configurable": {"thread_id": initial_state["thread_id"]}}

    # ── 3. Invoke — should run to completion (no interrupt) ──
    print("\n▶ Running graph...")
    result = graph.invoke(initial_state, config=config)

    # ── 4. Display results ──
    print("\n" + "─" * 70)
    print("✅ GRAPH COMPLETED — Final State")
    print("─" * 70)
    print(f"  Category:       {result.get('category')}")
    print(f"  Policy:         {result.get('policy_decision', '')[:60]}...")
    print(f"  Risk Level:     {result.get('risk_level')}")
    print(f"  Human Review:   {result.get('requires_human_review')}")
    print(f"  Status:         {result.get('status')}")

    print("\n📝 Final Response:")
    print("─" * 40)
    print(result.get("final_response", "(none)"))

    print("\n📜 Audit Log:")
    print("─" * 40)
    for entry in result.get("audit_log", []):
        print(f"  {entry}")

    # ── 5. Show that no interrupt occurred ──
    if "__interrupt__" not in result or not result["__interrupt__"]:
        print("\n✅ No interrupt — low-risk case completed automatically.")
    else:
        print("\n⚠️  Unexpected interrupt in low-risk case!")

    print("\n" + "=" * 70)
    print("Demo complete.")
    print("=" * 70)


if __name__ == "__main__":
    main()
