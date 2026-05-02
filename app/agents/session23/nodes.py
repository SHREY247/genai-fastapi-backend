"""
Session 23 — Specialist Agent Nodes
=====================================
Each node represents a specialist agent with bounded responsibility.

Key upgrade from Session 22:
    Session 22: Generic workflow nodes (classify, check_policy, assess_risk)
    Session 23: Named specialist agents with structured outputs in worker_outputs

Teaching points:
    1. Agents are still pure functions: state in → partial state update out.
    2. Each agent writes its structured output to worker_outputs[agent_name].
    3. The supervisor decides what work is needed; workers execute.
    4. Split by responsibility, not by personality.
    5. All logic is deterministic — no LLM calls, no external APIs.

Agent roster (all defined here for teaching clarity):
    supervisor_agent      — classify + plan required workers
    retrieval_agent       — fetch relevant context from knowledge base
    policy_agent          — apply business constraints
    risk_evaluator_agent  — assess risk level and routing
    human_review_node     — interrupt for human feedback (high-risk only)
    response_agent        — draft customer response
    finalizer_node        — seal the case
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from langgraph.types import interrupt


# ---------------------------------------------------------------------------
# Keyword sets for classification and risk assessment
# ---------------------------------------------------------------------------

_BILLING_KEYWORDS = {"refund", "charged", "payment", "billing", "invoice", "overcharged"}
_LEGAL_KEYWORDS = {"legal", "complaint", "report", "sue", "lawyer", "attorney"}
_HIGH_RISK_PHRASES = {
    "charged twice", "duplicate charge", "legal complaint",
    "file a complaint", "take legal", "report you",
}


# ---------------------------------------------------------------------------
# Agent: supervisor_agent — coordinator
# ---------------------------------------------------------------------------

def supervisor_agent(state: dict[str, Any]) -> dict[str, Any]:
    """
    Classify the customer message and decide which specialist workers
    are needed. The supervisor does NOT do the work — it plans it.

    Classification priority:
        1. If billing/refund keywords exist → category = billing_refund
           (the business issue takes priority)
        2. If legal keywords exist but no billing → category = legal_escalation
        3. Otherwise → general_support

    Legal/escalation indicators influence risk routing, NOT category
    override. A message like "I was charged twice and will file a
    legal complaint" is a billing issue with legal risk signals.

    Teaching point: Category = what the issue IS.
                    Risk = how dangerous it IS to handle wrong.
    """
    message = state["customer_message"].lower()
    now = datetime.now(timezone.utc).isoformat()

    # Detect signals separately
    has_billing = any(kw in message for kw in _BILLING_KEYWORDS)
    has_legal = any(kw in message for kw in _LEGAL_KEYWORDS)
    has_high_risk_phrases = any(phrase in message for phrase in _HIGH_RISK_PHRASES)

    # Category = the business issue (billing takes priority over legal)
    if has_billing:
        category = "billing_refund"
    elif has_legal:
        category = "legal_escalation"
    else:
        category = "general_support"

    # Risk indicators = legal wording OR high-risk phrases
    has_high_risk_indicators = has_legal or has_high_risk_phrases

    # Determine required workers
    required_workers = [
        "retrieval_agent",
        "policy_agent",
        "risk_evaluator_agent",
        "response_agent",
    ]

    if has_high_risk_indicators:
        required_workers.append("human_review_node")

    decision = (
        f"Category: {category}. "
        f"Billing signals: {has_billing}. "
        f"Legal/escalation signals: {has_legal}. "
        f"High-risk phrases: {has_high_risk_phrases}. "
        f"Workers: {', '.join(required_workers)}."
    )

    # Build worker output
    supervisor_output = {
        "category": category,
        "required_workers": required_workers,
        "has_billing": has_billing,
        "has_legal": has_legal,
        "has_high_risk_indicators": has_high_risk_indicators,
    }

    existing_outputs = dict(state.get("worker_outputs", {}))
    existing_outputs["supervisor_agent"] = supervisor_output

    return {
        "category": category,
        "required_workers": required_workers,
        "supervisor_decision": decision,
        "worker_outputs": existing_outputs,
        "current_step": "supervisor_agent",
        "status": "running",
        "audit_log": [
            f"[{now}] supervisor_agent → category: {category}, "
            f"billing: {has_billing}, legal: {has_legal}, "
            f"high_risk: {has_high_risk_indicators}, "
            f"workers: {len(required_workers)}"
        ],
    }


# ---------------------------------------------------------------------------
# Agent: retrieval_agent — context retrieval specialist
# ---------------------------------------------------------------------------

_KNOWLEDGE_BASE = {
    "billing_refund": (
        "Refund requests require order verification. Check payment records "
        "for duplicate charges. Standard refund processing takes 3-5 business "
        "days. Billing team must review any amount over $100. Duplicate charge "
        "cases require transaction ID verification before processing."
    ),
    "legal_escalation": (
        "Legal or complaint-related cases require careful handling. Do NOT "
        "admit fault or liability. Escalate to supervisor for review. All "
        "responses must be reviewed before sending. Document every interaction. "
        "Offer resolution paths without making binding commitments."
    ),
    "general_support": (
        "General inquiries can be handled directly. Provide helpful and "
        "accurate information. Common topics: account status, feature "
        "questions, service availability. Escalate if the customer mentions "
        "billing disputes or legal concerns."
    ),
}


def retrieval_agent(state: dict[str, Any]) -> dict[str, Any]:
    """
    Retrieve relevant context from the internal knowledge base.

    Teaching point: In production, this would query a vector store or
    RAG pipeline. Here we use a deterministic lookup for reliability.
    The agent's job is bounded: fetch context, nothing more.
    """
    category = state.get("category", "general_support")
    now = datetime.now(timezone.utc).isoformat()

    context = _KNOWLEDGE_BASE.get(category, _KNOWLEDGE_BASE["general_support"])

    retrieval_output = {
        "source": "internal_knowledge_base",
        "category_matched": category,
        "context_length": len(context),
    }

    existing_outputs = dict(state.get("worker_outputs", {}))
    existing_outputs["retrieval_agent"] = retrieval_output

    return {
        "retrieved_context": context,
        "worker_outputs": existing_outputs,
        "current_step": "retrieval_agent",
        "audit_log": [
            f"[{now}] retrieval_agent → retrieved context for {category} "
            f"({len(context)} chars)"
        ],
    }


# ---------------------------------------------------------------------------
# Agent: policy_agent — business constraint specialist
# ---------------------------------------------------------------------------

def policy_agent(state: dict[str, Any]) -> dict[str, Any]:
    """
    Apply business constraints based on category and message content.

    Teaching point: Policy is a constraint layer, not a decision layer.
    It tells the response agent what it CAN and CANNOT say.

    Important: Even when category is billing_refund, if the customer
    message contains legal/escalation wording, the policy agent adds
    "do not admit fault" constraints. Category determines the business
    context; legal wording adds protective constraints on top.
    """
    category = state.get("category", "general_support")
    message = state.get("customer_message", "").lower()
    now = datetime.now(timezone.utc).isoformat()

    # Detect legal wording regardless of category
    has_legal_wording = any(kw in message for kw in _LEGAL_KEYWORDS)
    has_duplicate_charge = any(
        p in message for p in ("charged twice", "duplicate charge")
    )

    # Build policy based on category
    if category == "legal_escalation":
        policy = (
            "CONSTRAINTS: Do NOT admit fault or legal liability. "
            "Do NOT make binding commitments. Response MUST be reviewed "
            "by supervisor before sending. Offer resolution paths only. "
            "Verification of all claims is required before any action."
        )
    elif category == "billing_refund":
        if has_duplicate_charge:
            policy = (
                "CONSTRAINTS: Duplicate charge requires transaction ID "
                "verification. Do NOT confirm refund until billing team "
                "reviews. Do NOT admit system error. Acknowledge concern "
                "and commit to investigation."
            )
        else:
            policy = (
                "CONSTRAINTS: Standard refund status can be provided. "
                "Confirm processing timeline (3-5 business days). "
                "No special restrictions apply."
            )

        # Add legal-protective constraints when legal wording is present
        if has_legal_wording:
            policy += (
                " ADDITIONAL: Customer used legal/complaint language. "
                "Do NOT admit fault or legal liability. Handle with care. "
                "Response should be reviewed before sending."
            )
    else:
        policy = (
            "CONSTRAINTS: Automatic response allowed. Provide helpful, "
            "accurate information. Escalate if customer mentions billing "
            "disputes or legal concerns."
        )

    policy_output = {
        "category": category,
        "has_legal_wording": has_legal_wording,
        "has_duplicate_charge": has_duplicate_charge,
        "policy_applied": policy[:80] + "...",
        "constraints_count": policy.count("Do NOT") + policy.count("MUST"),
    }

    existing_outputs = dict(state.get("worker_outputs", {}))
    existing_outputs["policy_agent"] = policy_output

    return {
        "policy_decision": policy,
        "worker_outputs": existing_outputs,
        "current_step": "policy_agent",
        "audit_log": [
            f"[{now}] policy_agent → policy applied for {category}, "
            f"legal_wording: {has_legal_wording}, "
            f"constraints: {policy_output['constraints_count']}"
        ],
    }


# ---------------------------------------------------------------------------
# Agent: risk_evaluator_agent — risk assessment specialist
# ---------------------------------------------------------------------------

def risk_evaluator_agent(state: dict[str, Any]) -> dict[str, Any]:
    """
    Assess risk level and decide if human review is needed.

    Teaching point: Risk evaluation is a separate responsibility from
    policy. Policy says what constraints apply; risk says whether a
    human must verify before proceeding.
    """
    message = state["customer_message"].lower()
    category = state.get("category", "general_support")
    now = datetime.now(timezone.utc).isoformat()

    is_high_risk = (
        category == "legal_escalation"
        or any(phrase in message for phrase in _HIGH_RISK_PHRASES)
        or any(kw in message for kw in _LEGAL_KEYWORDS)
    )

    risk_level = "high" if is_high_risk else "low"
    requires_human = is_high_risk

    # Set status/interrupted_at so interrupt demo visibly shows state
    if is_high_risk:
        status = "waiting_for_human"
        interrupted_at = "human_review_node"
    else:
        status = "running"
        interrupted_at = None

    risk_output = {
        "risk_level": risk_level,
        "requires_human_review": requires_human,
        "high_risk_triggers": (
            [p for p in _HIGH_RISK_PHRASES if p in message]
            + [kw for kw in _LEGAL_KEYWORDS if kw in message]
            + (["category:legal_escalation"] if category == "legal_escalation" else [])
        ),
    }

    existing_outputs = dict(state.get("worker_outputs", {}))
    existing_outputs["risk_evaluator_agent"] = risk_output

    return {
        "risk_level": risk_level,
        "requires_human_review": requires_human,
        "status": status,
        "interrupted_at": interrupted_at,
        "worker_outputs": existing_outputs,
        "current_step": "risk_evaluator_agent",
        "audit_log": [
            f"[{now}] risk_evaluator_agent → risk: {risk_level}, "
            f"human_review: {requires_human}"
        ],
    }


# ---------------------------------------------------------------------------
# Node: human_review_node — interrupt for human feedback
# ---------------------------------------------------------------------------

def human_review_node(state: dict[str, Any]) -> dict[str, Any]:
    """
    Pause the workflow for human review using LangGraph interrupt().

    Same pattern as Session 22. The interrupt payload includes context
    from all prior specialist agents so the reviewer has full picture.

    Teaching point: Human review is a runtime pause, not a chatbot
    asking a question. Execution state is fully preserved.
    """
    now = datetime.now(timezone.utc).isoformat()

    # Pause — interrupt payload gives reviewer full context
    feedback = interrupt(
        {
            "message": "Human review required for high-risk case",
            "case_id": state.get("case_id"),
            "category": state.get("category"),
            "risk_level": state.get("risk_level"),
            "policy_decision": state.get("policy_decision"),
            "retrieved_context": state.get("retrieved_context"),
            "customer_message": state.get("customer_message"),
            "supervisor_decision": state.get("supervisor_decision"),
            "instruction": (
                "Review the case context above. Provide feedback/direction "
                "for the response agent. The workflow will resume with "
                "your input."
            ),
        }
    )

    # Execution resumes here after Command(resume=feedback)
    existing_outputs = dict(state.get("worker_outputs", {}))
    existing_outputs["human_review_node"] = {
        "feedback_received": True,
        "feedback_length": len(str(feedback)),
    }

    return {
        "human_feedback": feedback,
        "interrupted_at": None,  # Clear — we've resumed
        "status": "running",
        "worker_outputs": existing_outputs,
        "current_step": "human_review_node",
        "audit_log": [
            f"[{now}] human_review_node → received feedback: {feedback}"
        ],
    }


# ---------------------------------------------------------------------------
# Agent: response_agent — response drafting specialist
# ---------------------------------------------------------------------------

def response_agent(state: dict[str, Any]) -> dict[str, Any]:
    """
    Draft customer response using all accumulated context.

    Teaching point: The response agent does NOT decide policy or risk.
    It follows the constraints and feedback already established by
    earlier specialists. This is bounded responsibility.
    """
    category = state.get("category", "general_support")
    policy = state.get("policy_decision", "")
    risk_level = state.get("risk_level", "low")
    human_feedback = state.get("human_feedback")
    context = state.get("retrieved_context", "")
    now = datetime.now(timezone.utc).isoformat()

    if risk_level == "high" and human_feedback:
        # Human-guided response for high-risk cases
        draft = (
            "Dear Customer,\n\n"
            "Thank you for reaching out regarding your concern. "
            "We take matters like this very seriously.\n\n"
            f"Based on our review: {human_feedback}\n\n"
            "We are committed to resolving this promptly. A dedicated "
            "team member will follow up with you within 24 hours.\n\n"
            "Sincerely,\nCustomer Support Team"
        )
    elif risk_level == "high":
        # High-risk but no feedback (defensive)
        draft = (
            "Dear Customer,\n\n"
            "Thank you for contacting us. Your case has been flagged "
            "for priority review. A supervisor will review your concern "
            "and respond within 24 hours.\n\n"
            "Sincerely,\nCustomer Support Team"
        )
    elif category == "billing_refund":
        draft = (
            "Dear Customer,\n\n"
            "Thank you for reaching out about your billing concern. "
            "We've reviewed your account and can confirm your request "
            "is being processed.\n\n"
            "You should see the resolution reflected in your account "
            "within 3-5 business days.\n\n"
            "Best regards,\nCustomer Support Team"
        )
    else:
        draft = (
            "Dear Customer,\n\n"
            "Thank you for contacting us. We're happy to help!\n\n"
            "We've looked into your inquiry and can assist you "
            "directly. Please let us know if you have any further "
            "questions.\n\n"
            "Best regards,\nCustomer Support Team"
        )

    response_output = {
        "risk_level": risk_level,
        "has_human_feedback": human_feedback is not None,
        "category": category,
        "draft_length": len(draft),
    }

    existing_outputs = dict(state.get("worker_outputs", {}))
    existing_outputs["response_agent"] = response_output

    return {
        "draft_response": draft,
        "worker_outputs": existing_outputs,
        "current_step": "response_agent",
        "audit_log": [
            f"[{now}] response_agent → response drafted "
            f"(risk={risk_level}, feedback={'yes' if human_feedback else 'no'})"
        ],
    }


# ---------------------------------------------------------------------------
# Node: finalizer_node — case closure
# ---------------------------------------------------------------------------

def finalizer_node(state: dict[str, Any]) -> dict[str, Any]:
    """
    Seal the case: copy draft to final, mark status as completed.

    Teaching point: Finalizer is the terminal node. After this,
    the graph reaches END. Audit trail shows complete lifecycle.
    """
    now = datetime.now(timezone.utc).isoformat()

    return {
        "final_response": state.get("draft_response", ""),
        "status": "completed",
        "current_step": "finalizer_node",
        "audit_log": [
            f"[{now}] finalizer_node → case completed, final response sealed"
        ],
    }
