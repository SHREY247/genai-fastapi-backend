"""
Session 22 — Demo: High-Risk Case with Interrupt
==================================================
This demo runs a high-risk customer message that triggers the interrupt.

Expected behavior:
    1. classify_case → escalation/legal
    2. check_policy  → legal policy retrieved
    3. assess_risk   → high risk, human review required
    4. route_by_risk → routes to human_review node
    5. human_review  → interrupt() pauses the graph
    6. Graph returns partial state with __interrupt__ marker

The workflow is PAUSED, not crashed. State is preserved in the
checkpointer. A human can inspect the state and decide what to do.

Note: Because MemorySaver is in-memory, a separate script cannot resume
this exact paused state. Run demo_resume.py to see the full interrupt →
resume pattern in one process using the same in-memory graph/checkpointer.

Run from project root:
    python -m app.agents.session22.demo_high_risk_interrupt
"""

from app.agents.session22.graph import compile_graph
from app.agents.session22.state import create_initial_state


def main() -> None:
    print("=" * 70)
    print("Session 22 — High-Risk Demo (Interrupt)")
    print("=" * 70)

    # ── 1. Build initial state ──
    initial_state = create_initial_state(
        case_id="CASE-2001",
        thread_id="thread-high-risk-001",
        customer_message=(
            "I was charged twice. If this is not fixed, "
            "I will file a legal complaint."
        ),
    )

    print(f"\n📋 Case ID:  {initial_state['case_id']}")
    print(f"🧵 Thread:   {initial_state['thread_id']}")
    print(f"💬 Message:  {initial_state['customer_message']}")

    # ── 2. Compile graph with checkpointer ──
    graph = compile_graph()
    config = {"configurable": {"thread_id": initial_state["thread_id"]}}

    # ── 3. Invoke — should interrupt at human_review ──
    print("\n▶ Running graph...")
    result = graph.invoke(initial_state, config=config)

    # ── 4. Check for interrupt ──
    interrupts = result.get("__interrupt__", [])

    if interrupts:
        print("\n" + "─" * 70)
        print("⏸️  WORKFLOW PAUSED — Human Review Required")
        print("─" * 70)

        # Display the interrupt payload
        interrupt_data = interrupts[0]
        print(f"\n  Interrupt ID:   {interrupt_data.id}")
        if isinstance(interrupt_data.value, dict):
            for key, value in interrupt_data.value.items():
                print(f"  {key:18s}: {value}")
        else:
            print(f"  Interrupt value: {interrupt_data.value}")

        # Show current state via checkpointer
        print("\n📊 Current State (preserved in checkpoint):")
        print("─" * 40)
        snapshot = graph.get_state(config)
        state_values = snapshot.values
        print(f"  Case ID:        {state_values.get('case_id')}")
        print(f"  Category:       {state_values.get('category')}")
        print(f"  Risk Level:     {state_values.get('risk_level')}")
        print(f"  Human Review:   {state_values.get('requires_human_review')}")
        print(f"  Policy:         {state_values.get('policy_decision', '')[:60]}...")
        print(f"  Status:         {state_values.get('status')}")
        print(f"  Interrupted At: {state_values.get('interrupted_at')}")
        print(f"  Human Feedback: {state_values.get('human_feedback')}")
        print(f"  Draft Response: {state_values.get('draft_response')}")
        print(f"  Final Response: {state_values.get('final_response')}")

        print("\n📜 Audit Log (so far):")
        print("─" * 40)
        for entry in state_values.get("audit_log", []):
            print(f"  {entry}")

        print("\n" + "─" * 70)
        print("🔑 Key Teaching Points:")
        print("  • The graph is PAUSED, not stopped or crashed.")
        print("  • State is preserved in the checkpointer.")
        print("  • No draft_response or final_response yet.")
        print("  • The audit log shows exactly where we stopped.")
        print("  • To resume: invoke the graph with Command(resume=feedback).")
        print("  • Run demo_resume.py to see the full interrupt → resume")
        print("    cycle in one process (MemorySaver is in-memory).")
        print("─" * 70)
    else:
        print("\n⚠️  Expected interrupt but graph completed!")
        print("Final state:", result)

    print("\n" + "=" * 70)
    print("Demo complete.")
    print("Run demo_resume.py to see interrupt → resume in a single process.")
    print("=" * 70)


if __name__ == "__main__":
    main()
