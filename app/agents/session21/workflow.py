"""
Session 21 — Workflow Engine
==============================
The complete stateful customer support workflow.

This is the heart of the session.  Each function represents one step
in the workflow pipeline.  Every step:
    1. Reads from the SupportCase state
    2. Performs its logic
    3. Updates the state
    4. Appends a trace event

Key teaching points:
    - State flows through every step — it's the single source of truth.
    - Trace is built incrementally — you can debug by reading it.
    - Human-in-the-loop is a *gate*, not a suggestion.  If required,
      the workflow pauses and returns control to the caller.
    - Risk-based autonomy: low-risk → auto-resolve; high-risk → human approval.
    - Policy-grounded: actions cite policy, not invented rules.
"""

from __future__ import annotations

from datetime import datetime, timezone

from app.agents.session21.metrics import calculate_workflow_metrics
from app.agents.session21.models import (
    SupportCase,
    TraceEvent,
    WorkflowResult,
)
from app.agents.session21.policy_store import retrieve_policy
from app.agents.session21.tools import (
    create_support_ticket,
    draft_customer_response,
    lookup_customer,
    lookup_order,
)


# ---------------------------------------------------------------------------
# Helper — append a trace event to the case
# ---------------------------------------------------------------------------

def add_trace(
    case: SupportCase,
    step: str,
    message: str,
    metadata: dict | None = None,
) -> None:
    """
    Append a TraceEvent to the case's trace log.

    Every workflow step calls this so we get a complete,
    ordered record of what happened and why.
    """
    event = TraceEvent(
        step=step,
        timestamp=datetime.now(timezone.utc).isoformat(),
        message=message,
        metadata=metadata or {},
    )
    case.trace.append(event)
    case.current_step = step


# ---------------------------------------------------------------------------
# Step 1: Classify the issue
# ---------------------------------------------------------------------------

def classify_issue(case: SupportCase) -> SupportCase:
    """
    Determine the issue type from the customer message.

    In production: an LLM classifier or fine-tuned model.
    Here: keyword-based deterministic classification.
    """
    message_lower = case.customer_message.lower()

    if any(kw in message_lower for kw in ["late", "delay", "when will", "hasn't arrived", "where is"]):
        case.issue_type = "delivery_delay"
    elif any(kw in message_lower for kw in ["damaged", "broken", "defective", "cracked"]):
        case.issue_type = "damaged_item"
    elif any(kw in message_lower for kw in ["refund", "money back", "return"]):
        case.issue_type = "refund_request"
    else:
        case.issue_type = "escalation"

    add_trace(case, "classify_issue", f"Classified as: {case.issue_type}")

    # Set expected tools based on issue type
    # This lets metrics compare expected vs actual tool usage
    base_tools = ["lookup_order", "lookup_customer", "create_support_ticket", "draft_customer_response"]
    case.expected_tools = base_tools

    return case


# ---------------------------------------------------------------------------
# Step 2: Determine priority
# ---------------------------------------------------------------------------

def determine_priority(case: SupportCase) -> SupportCase:
    """
    Set priority based on issue type, message sentiment, and customer tier.

    Uses simple heuristics:
        - Threatening language → critical
        - Damaged items → medium (may escalate after enrichment)
        - Delivery delays → low
        - Default → medium
    """
    message_lower = case.customer_message.lower()

    # Check for escalation signals
    threat_keywords = ["twitter", "lawyer", "sue", "bbb", "media", "public", "viral", "report"]
    has_threat = any(kw in message_lower for kw in threat_keywords)

    anger_keywords = ["furious", "unacceptable", "disgusting", "worst", "terrible", "angry"]
    is_angry = any(kw in message_lower for kw in anger_keywords)

    if has_threat:
        case.priority = "critical"
    elif is_angry:
        case.priority = "high"
    elif case.issue_type == "delivery_delay":
        case.priority = "low"
    elif case.issue_type == "damaged_item":
        case.priority = "medium"
    else:
        case.priority = "medium"

    add_trace(
        case, "determine_priority",
        f"Priority set to: {case.priority}",
        {"has_threat": has_threat, "is_angry": is_angry},
    )
    return case


# ---------------------------------------------------------------------------
# Step 3: Attach policy context
# ---------------------------------------------------------------------------

def attach_policy(case: SupportCase) -> SupportCase:
    """
    Retrieve and attach the relevant policy to the case.

    The policy grounds all downstream decisions — the agent
    should *cite* policy, never invent rules.
    """
    case.policy_context = retrieve_policy(case.issue_type, case.priority)

    add_trace(
        case, "attach_policy",
        f"Attached policy: {case.policy_context.policy_name}",
        {"applies_to_tier": case.policy_context.applies_to_tier},
    )
    return case


# ---------------------------------------------------------------------------
# Step 4: Enrich with business data (tool calls)
# ---------------------------------------------------------------------------

def enrich_with_business_data(case: SupportCase) -> SupportCase:
    """
    Call business tools to fetch order and customer details.

    The tools_used list is updated so metrics can track tool usage.
    """
    # Lookup order
    try:
        case.order_details = lookup_order(case.order_id)
        case.tools_used.append("lookup_order")
        add_trace(
            case, "lookup_order",
            f"Found order: {case.order_details.item_name} "
            f"(${case.order_details.amount:,.2f}, status={case.order_details.status})",
        )
    except KeyError as e:
        add_trace(case, "lookup_order", f"Order not found: {e}")

    # Lookup customer
    try:
        case.customer_details = lookup_customer(case.customer_id)
        case.tools_used.append("lookup_customer")
        add_trace(
            case, "lookup_customer",
            f"Found customer: {case.customer_details.name} "
            f"(tier={case.customer_details.tier}, "
            f"past_complaints={case.customer_details.past_complaints})",
        )
    except KeyError as e:
        add_trace(case, "lookup_customer", f"Customer not found: {e}")

    # VIP escalation: if customer is VIP and priority was low/medium, bump it
    if case.customer_details and case.customer_details.tier == "vip":
        if case.priority in ("low", "medium"):
            case.priority = "high"
            add_trace(
                case, "priority_escalation",
                f"Priority escalated to high — VIP customer",
            )

    return case


# ---------------------------------------------------------------------------
# Step 5: Decide resolution
# ---------------------------------------------------------------------------

def decide_resolution(case: SupportCase) -> SupportCase:
    """
    Recommend an action based on issue type, order amount, and policy.

    Teaching note:
        The system RECOMMENDS — it never auto-executes refunds.
        This is policy-grounded decision-making, not autonomous action.
    """
    case.status = "in_progress"

    amount = case.order_details.amount if case.order_details else 0.0

    if case.issue_type == "delivery_delay":
        case.recommended_action = "provide_tracking_update"
        add_trace(case, "decide_resolution", "Recommend: provide tracking update and revised ETA")

    elif case.issue_type == "damaged_item":
        if amount > 2000:
            # Policy: require evidence before refund/replacement for high-value items
            case.recommended_action = "request_evidence_then_refund"
            add_trace(
                case, "decide_resolution",
                f"Recommend: request evidence then refund (amount ${amount:,.2f} > $2,000 threshold)",
            )
        else:
            case.recommended_action = "send_replacement"
            add_trace(
                case, "decide_resolution",
                f"Recommend: send replacement (amount ${amount:,.2f} ≤ $2,000 threshold)",
            )

    elif case.issue_type == "refund_request":
        if amount > 5000:
            case.recommended_action = "issue_refund"
            add_trace(
                case, "decide_resolution",
                f"Recommend: issue refund (amount ${amount:,.2f} > $5,000 — requires human approval)",
            )
        else:
            case.recommended_action = "issue_refund"
            add_trace(
                case, "decide_resolution",
                f"Recommend: issue refund (amount ${amount:,.2f})",
            )

    else:
        # Escalation / unknown
        case.recommended_action = "escalate_to_manager"
        add_trace(case, "decide_resolution", "Recommend: escalate to manager")

    return case


# ---------------------------------------------------------------------------
# Step 6: Apply risk guard
# ---------------------------------------------------------------------------

def apply_risk_guard(case: SupportCase) -> SupportCase:
    """
    Evaluate risk and decide whether human approval is needed.

    Risk-based autonomy rules:
        LOW risk:    auto-complete (delivery updates, low-value replacements)
        MEDIUM risk: auto-complete with logging
        HIGH risk:   require human approval before executing action

    Triggers for HIGH risk:
        - Refund amount > $5,000
        - VIP customer with critical priority
        - Damaged item evidence required for amount > $2,000
        - Public threat / escalation
    """
    amount = case.order_details.amount if case.order_details else 0.0
    is_vip = case.customer_details and case.customer_details.tier == "vip"

    # Evaluate risk level
    if case.priority == "critical":
        case.risk_level = "high"
    elif amount > 5000 and case.recommended_action == "issue_refund":
        case.risk_level = "high"
    elif amount > 2000 and case.issue_type == "damaged_item":
        case.risk_level = "medium"
    elif is_vip and case.priority == "high":
        case.risk_level = "high"
    elif case.recommended_action == "escalate_to_manager":
        case.risk_level = "high"
    else:
        case.risk_level = "low"

    # Decide if human approval is needed
    if case.risk_level == "high":
        case.requires_human_approval = True
        case.approval_status = "pending"
    else:
        case.requires_human_approval = False
        case.approval_status = "not_required"

    add_trace(
        case, "apply_risk_guard",
        f"Risk level: {case.risk_level} | "
        f"Human approval: {'REQUIRED' if case.requires_human_approval else 'not required'}",
        {"amount": amount, "is_vip": is_vip, "priority": case.priority},
    )
    return case


# ---------------------------------------------------------------------------
# Step 7: Human approval gate
# ---------------------------------------------------------------------------

def human_approval_gate(
    case: SupportCase,
    approve: bool | None = None,
) -> SupportCase:
    """
    Human-in-the-loop approval gate.

    If approval is not required, this step is a no-op.

    If approval IS required:
        - approve=True   → mark approved, continue workflow
        - approve=False  → mark rejected, set status to "rejected"
        - approve=None   → leave as pending, set status to "waiting_for_human"

    Teaching note:
        This is a *synchronous gate* — the workflow pauses here and
        returns control to the caller.  In production, this would be
        an async notification (Slack, email, dashboard) with a callback.
    """
    if not case.requires_human_approval:
        add_trace(case, "human_approval_gate", "No human approval needed — auto-proceeding")
        return case

    if approve is True:
        case.approval_status = "approved"
        add_trace(case, "human_approval_gate", "✅ Human APPROVED the recommended action")
    elif approve is False:
        case.approval_status = "rejected"
        case.status = "rejected"
        add_trace(case, "human_approval_gate", "❌ Human REJECTED the recommended action")
    else:
        case.status = "waiting_for_human"
        add_trace(
            case, "human_approval_gate",
            "⏸️  Workflow PAUSED — awaiting human approval",
        )

    return case


# ---------------------------------------------------------------------------
# Step 8: Draft response
# ---------------------------------------------------------------------------

def draft_response(case: SupportCase) -> SupportCase:
    """
    Generate the customer-facing response.

    Only drafts if the case is not rejected.
    """
    if case.status == "rejected":
        case.final_response = (
            "Your case has been reviewed and the recommended action was not approved. "
            "A senior representative will contact you with an alternative solution."
        )
        add_trace(case, "draft_response", "Drafted rejection follow-up response")
        return case

    if case.status == "waiting_for_human":
        # Don't draft yet — still waiting
        add_trace(case, "draft_response", "Skipped — case awaiting human approval")
        return case

    case.final_response = draft_customer_response(case)
    case.tools_used.append("draft_customer_response")
    add_trace(case, "draft_response", "Drafted customer response")
    return case


# ---------------------------------------------------------------------------
# Step 9: Create / log ticket
# ---------------------------------------------------------------------------

def create_or_log_ticket(case: SupportCase) -> SupportCase:
    """
    Create a support ticket for tracking and audit purposes.

    Always creates a ticket, regardless of approval status —
    even rejected cases need a paper trail.
    """
    ticket = create_support_ticket(case)
    case.tools_used.append("create_support_ticket")

    # Mark as completed if not waiting or rejected
    if case.status not in ("waiting_for_human", "rejected"):
        case.status = "completed"

    add_trace(
        case, "create_ticket",
        f"Ticket created: {ticket['ticket_id']} (status={ticket['status']})",
        {"ticket": ticket},
    )
    return case


# ---------------------------------------------------------------------------
# Orchestrator — run the full workflow
# ---------------------------------------------------------------------------

def run_support_workflow(
    case: SupportCase,
    approve: bool | None = None,
) -> WorkflowResult:
    """
    Execute the complete customer support workflow.

    Steps:
        1. classify_issue        →  what kind of problem is this?
        2. determine_priority    →  how urgent is it?
        3. attach_policy         →  what rules apply?
        4. enrich_with_data      →  fetch order & customer details
        5. decide_resolution     →  what should we do?
        6. apply_risk_guard      →  is this safe to auto-resolve?
        7. human_approval_gate   →  does a human need to sign off?
        8. draft_response        →  write the customer message
        9. create_or_log_ticket  →  log everything

    Args:
        case:    The SupportCase to process.
        approve: For human-approval gate.
                 True = approved, False = rejected, None = pause.

    Returns:
        WorkflowResult with the final case state and computed metrics.
    """
    add_trace(case, "workflow_start", f"Workflow started for case {case.case_id}")

    # --- Execute pipeline ---
    case = classify_issue(case)
    case = determine_priority(case)
    case = attach_policy(case)
    case = enrich_with_business_data(case)
    case = decide_resolution(case)
    case = apply_risk_guard(case)
    case = human_approval_gate(case, approve=approve)
    case = draft_response(case)
    case = create_or_log_ticket(case)

    add_trace(case, "workflow_end", f"Workflow completed — status: {case.status}")

    # --- Compute metrics ---
    metrics = calculate_workflow_metrics(case)

    return WorkflowResult(case=case, metrics=metrics)
