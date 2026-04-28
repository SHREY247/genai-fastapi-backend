"""
Session 21 — Policy Store
==========================
Mock policy retrieval simulating a RAG-backed policy knowledge base.

Key teaching point:
    In production, policies would be retrieved via vector search over
    an internal knowledge base.  Here we use a dict of realistic policy
    text so the workflow remains deterministic and self-contained.

    Policies ground the agent's decisions — the agent should *never*
    invent a refund rule; it should cite the retrieved policy.
"""

from __future__ import annotations

from typing import Optional

from app.agents.session21.models import PolicyContext


# ---------------------------------------------------------------------------
# Policy corpus — short, realistic policy documents
# ---------------------------------------------------------------------------

_POLICIES: dict[str, str] = {
    "delivery_delay": (
        "POLICY: Delivery Delay Resolution\n"
        "1. Apologize for the inconvenience.\n"
        "2. Provide updated tracking information and revised ETA.\n"
        "3. If delay exceeds 7 business days, offer a 10% discount on next order.\n"
        "4. If delay exceeds 14 business days, offer full refund or reshipment.\n"
        "5. Do NOT issue refund automatically — recommend action and await approval."
    ),

    "refund": (
        "POLICY: Refund Processing\n"
        "1. Verify order details and customer identity.\n"
        "2. Refunds under $500 may be auto-approved for Gold/VIP tiers.\n"
        "3. Refunds between $500 and $5,000 require manager review.\n"
        "4. Refunds above $5,000 MUST have human approval before processing.\n"
        "5. All refunds must be logged with reason and supporting evidence.\n"
        "6. Damaged-item refunds require photo evidence for amounts over $2,000."
    ),

    "replacement": (
        "POLICY: Product Replacement\n"
        "1. Confirm the item is eligible for replacement (within 30 days).\n"
        "2. For items under $1,000, ship replacement immediately.\n"
        "3. For items over $1,000, require photo evidence of damage.\n"
        "4. Replacement does not require refund approval unless customer prefers refund.\n"
        "5. Log replacement request with ticket ID."
    ),

    "escalation": (
        "POLICY: Escalation Procedures\n"
        "1. Escalate if customer threatens legal action or public complaint.\n"
        "2. Escalate if customer is VIP tier with unresolved complaint.\n"
        "3. Escalate if issue is unresolved after two prior interactions.\n"
        "4. Assign to senior support agent within 1 hour of escalation.\n"
        "5. Notify customer that a senior agent will follow up personally."
    ),

    "vip_customer": (
        "POLICY: VIP Customer Handling\n"
        "1. VIP customers receive priority queue — respond within 15 minutes.\n"
        "2. Always use customer's preferred name and communication channel.\n"
        "3. VIP refund threshold is elevated: auto-approve up to $1,000.\n"
        "4. Any VIP dissatisfaction must be escalated to retention team.\n"
        "5. Offer goodwill gesture (credit, discount) proactively."
    ),
}


# ---------------------------------------------------------------------------
# Retrieval function
# ---------------------------------------------------------------------------

def retrieve_policy(
    issue_type: str,
    priority: Optional[str] = None,
) -> PolicyContext:
    """
    Retrieve the most relevant policy for a given issue type.

    In a real system, this would:
        1. Embed the issue description
        2. Search a vector store
        3. Return top-k policy chunks

    Here we do a simple key lookup with a fallback to escalation
    policy if the issue type is unknown or priority is critical.

    Args:
        issue_type:  e.g. "delivery_delay", "damaged_item", "refund_request"
        priority:    optional priority level for escalation override

    Returns:
        PolicyContext with the matching policy text.
    """
    # Map issue types to policy keys
    issue_to_policy = {
        "delivery_delay": "delivery_delay",
        "damaged_item": "refund",           # damaged items follow refund policy
        "refund_request": "refund",
        "replacement_request": "replacement",
        "escalation": "escalation",
    }

    policy_key = issue_to_policy.get(issue_type, "escalation")

    # Critical priority always pulls in escalation policy too
    if priority == "critical":
        policy_key = "escalation"

    policy_text = _POLICIES.get(policy_key, _POLICIES["escalation"])

    # For VIP-related issues, append VIP policy
    tier_note = None
    if priority in ("high", "critical"):
        vip_text = _POLICIES["vip_customer"]
        policy_text = policy_text + "\n\n" + vip_text
        tier_note = "vip"

    return PolicyContext(
        policy_name=policy_key,
        policy_text=policy_text,
        applies_to_tier=tier_note,
    )
