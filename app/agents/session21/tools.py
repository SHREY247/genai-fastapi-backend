"""
Session 21 — Tools
====================
Deterministic mock tools that simulate external service calls.

Key teaching point:
    In production, these would call real APIs (order management system,
    CRM, ticketing system).  By using deterministic mocks we keep the
    demo reproducible and classroom-safe — no API keys, no flaky networks.

    Each tool is a plain function.  The workflow tracks which tools
    were used (tools_used) so metrics can compare against expected_tools.
"""

from __future__ import annotations

from app.agents.session21.models import CustomerProfile, OrderDetails, SupportCase


# ---------------------------------------------------------------------------
# Fake data stores
# ---------------------------------------------------------------------------

_ORDERS: dict[str, OrderDetails] = {
    "ORD-1001": OrderDetails(
        order_id="ORD-1001",
        item_name="Wireless Headphones",
        amount=149.99,
        status="in_transit",
        expected_delivery="2026-05-03",
        delivered_date=None,
    ),
    "ORD-2002": OrderDetails(
        order_id="ORD-2002",
        item_name="4K Monitor",
        amount=2499.00,
        status="delivered",
        expected_delivery="2026-04-20",
        delivered_date="2026-04-19",
    ),
    "ORD-3003": OrderDetails(
        order_id="ORD-3003",
        item_name="Ergonomic Office Chair",
        amount=5899.00,
        status="delivered",
        expected_delivery="2026-04-15",
        delivered_date="2026-04-14",
    ),
}

_CUSTOMERS: dict[str, CustomerProfile] = {
    "CUST-001": CustomerProfile(
        customer_id="CUST-001",
        name="Alice Chen",
        tier="standard",
        preferred_language="en",
        past_complaints=1,
    ),
    "CUST-002": CustomerProfile(
        customer_id="CUST-002",
        name="Bob Martinez",
        tier="gold",
        preferred_language="en",
        past_complaints=3,
    ),
    "CUST-003": CustomerProfile(
        customer_id="CUST-003",
        name="Priya Kapoor",
        tier="vip",
        preferred_language="en",
        past_complaints=8,
    ),
}


# ---------------------------------------------------------------------------
# Tool functions
# ---------------------------------------------------------------------------

def lookup_order(order_id: str) -> OrderDetails:
    """
    Look up order details by order ID.

    In production: calls the Order Management System API.
    Here: returns from an in-memory dict.

    Raises KeyError if the order is not found.
    """
    if order_id not in _ORDERS:
        raise KeyError(f"Order {order_id} not found")
    return _ORDERS[order_id]


def lookup_customer(customer_id: str) -> CustomerProfile:
    """
    Look up customer profile by customer ID.

    In production: calls the CRM API.
    Here: returns from an in-memory dict.

    Raises KeyError if the customer is not found.
    """
    if customer_id not in _CUSTOMERS:
        raise KeyError(f"Customer {customer_id} not found")
    return _CUSTOMERS[customer_id]


def create_support_ticket(case: SupportCase) -> dict:
    """
    Create a support ticket in the ticketing system.

    In production: calls Zendesk / Jira Service Desk API.
    Here: returns a mock ticket payload.

    Returns:
        dict with ticket_id, status, and summary.
    """
    ticket = {
        "ticket_id": f"TKT-{case.case_id[-4:]}",
        "case_id": case.case_id,
        "customer_id": case.customer_id,
        "issue_type": case.issue_type,
        "priority": case.priority,
        "recommended_action": case.recommended_action,
        "risk_level": case.risk_level,
        "status": "created",
        "requires_human_review": case.requires_human_approval,
    }
    return ticket


def draft_customer_response(case: SupportCase) -> str:
    """
    Draft a customer-facing response based on the resolved case state.

    In production: an LLM would generate this using the policy context
    and case details.  Here we use deterministic templates so the demo
    is reproducible.

    Returns:
        A formatted response string.
    """
    customer_name = case.customer_details.name if case.customer_details else "Valued Customer"

    # --- Delivery delay ---
    if case.issue_type == "delivery_delay":
        eta = "soon"
        if case.order_details and case.order_details.expected_delivery:
            eta = case.order_details.expected_delivery
        return (
            f"Dear {customer_name},\n\n"
            f"We sincerely apologize for the delay with your order {case.order_id}. "
            f"Your updated estimated delivery date is {eta}. "
            f"We are actively monitoring your shipment and will notify you of any changes.\n\n"
            f"If the delay exceeds our service commitment, we will proactively reach out "
            f"with additional options.\n\n"
            f"Thank you for your patience.\n"
            f"— Customer Support Team"
        )

    # --- Damaged item ---
    if case.issue_type == "damaged_item":
        amount_str = ""
        if case.order_details:
            amount_str = f" (${case.order_details.amount:,.2f})"
        action_text = {
            "issue_refund": "process a full refund",
            "send_replacement": "send a replacement item",
            "request_evidence_then_refund": (
                "process your refund once we receive photo evidence of the damage"
            ),
            "request_evidence_then_replace": (
                "send a replacement once we receive photo evidence of the damage"
            ),
            "escalate_to_manager": "escalate your case to a senior support manager",
        }.get(case.recommended_action, "review your case further")

        return (
            f"Dear {customer_name},\n\n"
            f"We're sorry to hear that your order {case.order_id}{amount_str} "
            f"arrived damaged. After reviewing your case and our policies, "
            f"we recommend that we {action_text}.\n\n"
            f"Our team will follow up within 24 hours with next steps.\n\n"
            f"We appreciate your patience.\n"
            f"— Customer Support Team"
        )

    # --- Refund request / escalation / fallback ---
    action_text = {
        "issue_refund": "process your refund",
        "escalate_to_manager": "have a senior manager review your case personally",
        "send_replacement": "arrange a replacement",
    }.get(case.recommended_action, "review your case further")

    priority_note = ""
    if case.priority in ("high", "critical"):
        priority_note = (
            " Your case has been flagged as high priority and will receive "
            "expedited attention."
        )

    return (
        f"Dear {customer_name},\n\n"
        f"Thank you for reaching out regarding order {case.order_id}. "
        f"We take your concern seriously and will {action_text}.{priority_note}\n\n"
        f"A dedicated support representative will be in touch shortly.\n\n"
        f"— Customer Support Team"
    )
