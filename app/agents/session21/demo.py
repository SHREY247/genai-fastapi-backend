"""
Session 21 — Demo
==================
Runnable demonstration of the stateful customer support workflow.

Run from project root:
    python -m app.agents.session21.demo

This demo processes three customer cases:
    A. Delivery delay       → low risk, auto-completes
    B. Damaged item refund  → medium risk, evidence required, auto-completes
    C. Angry VIP threat     → high risk, requires human approval
        - Run once with approve=None  (pauses)
        - Run once with approve=True  (approved)
        - Run once with approve=False (rejected)

It also demonstrates short-term and long-term memory usage.
"""

from __future__ import annotations

from app.agents.session21.memory import LongTermMemory, ShortTermMemory
from app.agents.session21.models import SupportCase, WorkflowResult
from app.agents.session21.workflow import run_support_workflow


# ---------------------------------------------------------------------------
# Pretty-printing helpers
# ---------------------------------------------------------------------------

def print_separator(char: str = "═", width: int = 80) -> None:
    print(char * width)


def print_header(title: str) -> None:
    print()
    print_separator("═")
    print(f"  {title}")
    print_separator("═")


def print_result(result: WorkflowResult) -> None:
    """Print a complete workflow result in a clean, instructor-friendly format."""
    case = result.case
    metrics = result.metrics

    print(f"\n  📋 Case ID:             {case.case_id}")
    print(f"  💬 Customer Message:    {case.customer_message[:70]}...")
    print(f"  🏷️  Issue Type:          {case.issue_type}")
    print(f"  ⚡ Priority:            {case.priority}")
    print(f"  📊 Status:              {case.status}")
    print(f"  🎯 Recommended Action:  {case.recommended_action}")
    print(f"  ⚠️  Risk Level:          {case.risk_level}")
    print(f"  🧑 Human Approval:      {'Yes' if case.requires_human_approval else 'No'}"
          f" ({case.approval_status})")

    # Final response
    print_separator("─")
    print("  📨 Final Response:")
    if case.final_response:
        for line in case.final_response.split("\n"):
            print(f"     {line}")
    else:
        print("     (none — awaiting human approval)")

    # Tools used
    print_separator("─")
    print(f"  🔧 Tools Used:          {case.tools_used}")
    print(f"  🔧 Expected Tools:      {case.expected_tools}")

    # Metrics
    print_separator("─")
    print("  📈 Workflow Metrics:")
    print(f"     Tool Selection Accuracy:  {metrics.tool_selection_accuracy:.0%}")
    print(f"     Task Completion Rate:     {metrics.task_completion_rate:.0%}")
    print(f"     Human Intervention Rate:  {metrics.human_intervention_rate:.0%}")
    print(f"     Step Efficiency:          {metrics.step_efficiency:.0%}")

    # Trace timeline
    print_separator("─")
    print("  🕐 Trace Timeline:")
    for i, event in enumerate(case.trace, 1):
        ts_short = event.timestamp.split("T")[1][:8] if "T" in event.timestamp else event.timestamp
        print(f"     {i:2d}. [{ts_short}] {event.step}: {event.message}")

    print_separator("─")


# ---------------------------------------------------------------------------
# Demo cases
# ---------------------------------------------------------------------------

def run_demo() -> None:
    """Execute all demo scenarios."""

    # Initialize memory stores
    short_term = ShortTermMemory()
    long_term = LongTermMemory()

    # ===================================================================
    # CASE A: Delivery Delay — simple, low risk, auto-completes
    # ===================================================================
    print_header("CASE A: Delivery Delay (Low Risk → Auto-Complete)")

    case_a = SupportCase(
        case_id="CASE-A001",
        customer_id="CUST-001",
        order_id="ORD-1001",
        customer_message="My order is late. Can you tell me when it will arrive? "
                         "I placed it last week and it hasn't arrived yet.",
    )

    result_a = run_support_workflow(case_a)
    short_term.save_case_state(result_a.case)
    long_term.record_interaction(
        result_a.case.customer_id,
        result_a.case.issue_type,
        result_a.case.status,
    )
    print_result(result_a)

    # ===================================================================
    # CASE B: Damaged Item — medium risk, evidence required
    # ===================================================================
    print_header("CASE B: Damaged Item (High-Value → Evidence Required)")

    case_b = SupportCase(
        case_id="CASE-B002",
        customer_id="CUST-002",
        order_id="ORD-2002",
        customer_message="My product arrived damaged. The 4K monitor screen is cracked. "
                         "I want a refund for this.",
    )

    result_b = run_support_workflow(case_b)
    short_term.save_case_state(result_b.case)
    long_term.record_interaction(
        result_b.case.customer_id,
        result_b.case.issue_type,
        result_b.case.status,
    )
    print_result(result_b)

    # ===================================================================
    # CASE C: Angry VIP — high risk, requires human approval
    # ===================================================================

    # --- C1: Without approval (pauses) ---
    print_header("CASE C1: Angry VIP Threat (Human Approval → PENDING)")

    case_c1 = SupportCase(
        case_id="CASE-C003",
        customer_id="CUST-003",
        order_id="ORD-3003",
        customer_message="I want a refund now or I'll post this on Twitter. "
                         "This is unacceptable service for a VIP customer!",
    )

    result_c1 = run_support_workflow(case_c1, approve=None)
    short_term.save_case_state(result_c1.case)
    print_result(result_c1)

    # --- C2: With approval=True ---
    print_header("CASE C2: Angry VIP Threat (Human Approval → APPROVED)")

    case_c2 = SupportCase(
        case_id="CASE-C004",
        customer_id="CUST-003",
        order_id="ORD-3003",
        customer_message="I want a refund now or I'll post this on Twitter. "
                         "This is unacceptable service for a VIP customer!",
    )

    result_c2 = run_support_workflow(case_c2, approve=True)
    short_term.save_case_state(result_c2.case)
    long_term.record_interaction(
        result_c2.case.customer_id,
        result_c2.case.issue_type,
        result_c2.case.status,
    )
    print_result(result_c2)

    # --- C3: With approval=False ---
    print_header("CASE C3: Angry VIP Threat (Human Approval → REJECTED)")

    case_c3 = SupportCase(
        case_id="CASE-C005",
        customer_id="CUST-003",
        order_id="ORD-3003",
        customer_message="I want a refund now or I'll post this on Twitter. "
                         "This is unacceptable service for a VIP customer!",
    )

    result_c3 = run_support_workflow(case_c3, approve=False)
    short_term.save_case_state(result_c3.case)
    long_term.record_interaction(
        result_c3.case.customer_id,
        result_c3.case.issue_type,
        result_c3.case.status,
    )
    print_result(result_c3)

    # ===================================================================
    # Memory demonstration
    # ===================================================================
    print_header("MEMORY DEMONSTRATION")

    print("\n  🧠 Short-Term Memory (active cases in session):")
    for cid in short_term.list_active_cases():
        cached = short_term.get_case_state(cid)
        if cached:
            print(f"     • {cid}: status={cached.status}, issue={cached.issue_type}")

    print("\n  🗄️  Long-Term Memory (customer history — persists across sessions):")
    for customer_id in ["CUST-001", "CUST-002", "CUST-003"]:
        memory = long_term.get_customer_memory(customer_id)
        if memory:
            print(f"     • {customer_id}: {memory}")

    print()
    print_separator("═")
    print("  ✅ Session 21 Demo Complete")
    print_separator("═")
    print()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    run_demo()
