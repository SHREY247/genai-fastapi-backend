"""
Session 23 — Demo: Supervisor-Worker Multi-Agent Orchestration
===============================================================
This demo runs two scenarios through the multi-agent workflow:

Demo A: Low-risk case — full flow, no interrupt
Demo B: High-risk case — interrupt at human_review, resume with feedback

Both demos use the same graph. The routing decision is made by
risk_evaluator_agent based on message content and category.

Run from project root:
    python -m app.agents.session23.demo_supervisor_worker
"""

from langgraph.types import Command

from app.agents.session23.graph import compile_graph
from app.agents.session23.state import create_initial_state


# ---------------------------------------------------------------------------
# Helper — print worker outputs cleanly
# ---------------------------------------------------------------------------

def _print_worker_outputs(worker_outputs: dict) -> None:
    """Print structured worker outputs for classroom visibility."""
    print("\n📦 Worker Outputs:")
    print("─" * 50)
    for agent_name, output in worker_outputs.items():
        print(f"\n  🔧 {agent_name}:")
        if isinstance(output, dict):
            for key, value in output.items():
                val_str = str(value)
                if len(val_str) > 80:
                    val_str = val_str[:77] + "..."
                print(f"     {key}: {val_str}")
        else:
            print(f"     {output}")


# ---------------------------------------------------------------------------
# Helper — print audit log cleanly
# ---------------------------------------------------------------------------

def _print_audit_log(audit_log: list[str]) -> None:
    """Print numbered audit log for classroom visibility."""
    print("\n📜 Audit Log:")
    print("─" * 50)
    for i, entry in enumerate(audit_log, 1):
        print(f"  {i}. {entry}")


# ---------------------------------------------------------------------------
# Demo A: Low-risk case
# ---------------------------------------------------------------------------

def run_demo_a(graph) -> None:
    """Low-risk case — completes without interrupt."""
    print("\n" + "=" * 70)
    print("  Demo A: Low-Risk Supervisor-Worker Flow")
    print("=" * 70)

    initial_state = create_initial_state(
        case_id="CASE-A001",
        thread_id="thread-demo-a-low-risk",
        customer_message="Can you tell me the status of my refund?",
    )

    print(f"\n📋 Case ID:  {initial_state['case_id']}")
    print(f"🧵 Thread:   {initial_state['thread_id']}")
    print(f"💬 Message:  {initial_state['customer_message']}")

    config = {"configurable": {"thread_id": initial_state["thread_id"]}}
    print("\n▶ Running multi-agent graph...")
    result = graph.invoke(initial_state, config=config)

    # Display results
    print("\n" + "─" * 70)
    print("✅ GRAPH COMPLETED — Final State")
    print("─" * 70)
    print(f"  Category:       {result.get('category')}")
    print(f"  Risk Level:     {result.get('risk_level')}")
    print(f"  Human Review:   {result.get('requires_human_review')}")
    print(f"  Status:         {result.get('status')}")
    print(f"  Supervisor:     {result.get('supervisor_decision', '')[:70]}...")

    print("\n📝 Final Response:")
    print("─" * 40)
    print(result.get("final_response", "(none)"))

    _print_worker_outputs(result.get("worker_outputs", {}))
    _print_audit_log(result.get("audit_log", []))

    print("\n✅ No interrupt — low-risk case completed automatically.")


# ---------------------------------------------------------------------------
# Demo B: High-risk case with interrupt/resume
# ---------------------------------------------------------------------------

def run_demo_b(graph) -> None:
    """High-risk case — interrupt at human_review, resume with feedback."""
    print("\n\n" + "=" * 70)
    print("  Demo B: High-Risk Supervisor-Worker Flow (Interrupt → Resume)")
    print("=" * 70)

    initial_state = create_initial_state(
        case_id="CASE-B002",
        thread_id="thread-demo-b-high-risk",
        customer_message=(
            "I was charged twice. If this is not fixed, "
            "I will file a legal complaint."
        ),
    )

    print(f"\n📋 Case ID:  {initial_state['case_id']}")
    print(f"🧵 Thread:   {initial_state['thread_id']}")
    print(f"💬 Message:  {initial_state['customer_message']}")

    config = {"configurable": {"thread_id": initial_state["thread_id"]}}

    # ── Phase 1: Run to interrupt ──
    print("\n" + "─" * 70)
    print("PHASE 1: Initial execution → interrupt")
    print("─" * 70)
    print("▶ Running multi-agent graph...")

    result1 = graph.invoke(initial_state, config=config)
    interrupts = result1.get("__interrupt__", [])

    if not interrupts:
        print("⚠️  Expected interrupt but graph completed!")
        return

    print("\n⏸️  WORKFLOW PAUSED — Human Review Required")

    # Show interrupt payload
    interrupt_data = interrupts[0]
    if isinstance(interrupt_data.value, dict):
        for key, value in interrupt_data.value.items():
            val_str = str(value)
            if len(val_str) > 80:
                val_str = val_str[:77] + "..."
            print(f"  {key:22s}: {val_str}")

    # Show preserved state
    print("\n📊 Preserved State:")
    print("─" * 40)
    snapshot = graph.get_state(config)
    sv = snapshot.values
    print(f"  Category:       {sv.get('category')}")
    print(f"  Risk Level:     {sv.get('risk_level')}")
    print(f"  Status:         {sv.get('status')}")
    print(f"  Interrupted At: {sv.get('interrupted_at')}")
    print(f"  Human Feedback: {sv.get('human_feedback')}")
    print(f"  Final Response: {sv.get('final_response')}")

    # ── Phase 2: Human feedback ──
    human_feedback = (
        "Apologize for the billing issue, do not admit legal fault, "
        "and say the billing team will verify the duplicate charge."
    )

    print("\n" + "─" * 70)
    print("PHASE 2: Human review")
    print("─" * 70)
    print(f"👤 Human feedback:\n   \"{human_feedback}\"")

    # ── Phase 3: Resume ──
    print("\n" + "─" * 70)
    print("PHASE 3: Resume → response_agent → finalizer_node → END")
    print("─" * 70)
    print("▶ Resuming graph with Command(resume=feedback)...")

    result2 = graph.invoke(Command(resume=human_feedback), config=config)

    # Display final results
    print("\n" + "─" * 70)
    print("✅ GRAPH COMPLETED — Final State")
    print("─" * 70)
    print(f"  Case ID:        {result2.get('case_id')}")
    print(f"  Category:       {result2.get('category')}")
    print(f"  Risk Level:     {result2.get('risk_level')}")
    print(f"  Human Review:   {result2.get('requires_human_review')}")
    print(f"  Status:         {result2.get('status')}")
    print(f"  Supervisor:     {result2.get('supervisor_decision', '')[:70]}...")

    print("\n📝 Final Response:")
    print("─" * 40)
    print(result2.get("final_response", "(none)"))

    _print_worker_outputs(result2.get("worker_outputs", {}))
    _print_audit_log(result2.get("audit_log", []))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 70)
    print("  Session 23 — Controlled Multi-Agent Orchestration Demo")
    print("  Supervisor-Worker Pattern with Specialist Agent Nodes")
    print("=" * 70)

    graph = compile_graph()

    run_demo_a(graph)
    run_demo_b(graph)

    # ── Teaching summary ──
    print("\n\n" + "=" * 70)
    print("🔑 Session 23 Key Teaching Points")
    print("=" * 70)
    print("  • Multi-agent ≠ multiple chatbots randomly talking.")
    print("  • Multi-agent = decomposition by responsibility.")
    print("  • Supervisor plans. Workers execute bounded tasks.")
    print("  • Shared state is the contract between agents.")
    print("  • The graph controls execution order — not the agents.")
    print("  • worker_outputs makes each agent's contribution inspectable.")
    print("  • Audit log proves continuous flow across interrupt/resume.")
    print("  • Framework choice matters less than architecture discipline.")
    print("=" * 70)
    print("Demo complete.\n")


if __name__ == "__main__":
    main()
