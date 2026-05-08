"""
agents/session25/decision_rules.py
-----------------------------------
Session 25: Deterministic Architecture Decision Rules

One function per architecture layer. Each function:
    - Accepts a UseCase
    - Returns tuple[bool, str]
        bool  = whether this layer is recommended
        str   = human-readable reason (educational, not just True/False)

Teaching note:
    These rules are deliberately simple and transparent.
    Students should be able to read each rule and understand
    exactly WHY a layer is or is not recommended.

    The negative reasons are just as important as the positive ones —
    they teach students when NOT to use a technology.
"""

from __future__ import annotations

from app.agents.session25.models import UseCase


# ---------------------------------------------------------------------------
# RAG — knowledge layer
# ---------------------------------------------------------------------------

def should_use_rag(use_case: UseCase) -> tuple[bool, str]:
    """RAG is needed when the system depends on private, latest, or source-grounded knowledge."""

    if use_case.needs_private_knowledge or use_case.needs_latest_knowledge or use_case.needs_citations:
        reasons = []
        if use_case.needs_private_knowledge:
            reasons.append("private knowledge access")
        if use_case.needs_latest_knowledge:
            reasons.append("up-to-date information retrieval")
        if use_case.needs_citations:
            reasons.append("source-grounded citations")
        return True, f"RAG is recommended because the use case requires: {', '.join(reasons)}."

    return False, (
        "RAG is not primary because the use case does not require "
        "private knowledge, latest information, or source citations."
    )


# ---------------------------------------------------------------------------
# Fine-tuning — behavior layer
# ---------------------------------------------------------------------------

def should_use_fine_tuning(use_case: UseCase) -> tuple[bool, str]:
    """Fine-tuning may help when the system needs consistent behavior, style, or output structure."""

    if use_case.needs_consistent_style or use_case.needs_consistent_format or use_case.needs_behavior_adaptation:
        reasons = []
        if use_case.needs_consistent_style:
            reasons.append("consistent style/tone")
        if use_case.needs_consistent_format:
            reasons.append("consistent output format")
        if use_case.needs_behavior_adaptation:
            reasons.append("behavior adaptation to domain")
        return True, f"Fine-tuning may help because the use case requires: {', '.join(reasons)}."

    return False, (
        "Fine-tuning is not primary because the use case does not require "
        "consistent style, format, or behavior adaptation."
    )


# ---------------------------------------------------------------------------
# Tools — action layer
# ---------------------------------------------------------------------------

def should_use_tools(use_case: UseCase) -> tuple[bool, str]:
    """Tools are needed when the system must take action through APIs or external systems."""

    if use_case.needs_external_action:
        return True, (
            "Tools are recommended because the use case requires "
            "external actions (API calls, database writes, or system interactions)."
        )

    return False, (
        "Tools are not primary because the use case does not require "
        "external actions or side effects."
    )


# ---------------------------------------------------------------------------
# Agents — coordination layer
# ---------------------------------------------------------------------------

def should_use_agents(use_case: UseCase) -> tuple[bool, str]:
    """Agents are useful when the system needs multi-step coordination, routing, or recovery."""

    if use_case.needs_multi_step_workflow or use_case.needs_routing:
        reasons = []
        if use_case.needs_multi_step_workflow:
            reasons.append("multi-step workflow coordination")
        if use_case.needs_routing:
            reasons.append("request routing across subsystems")
        return True, f"Agents are recommended because the use case requires: {', '.join(reasons)}."

    return False, (
        "Agents are not primary because the use case does not require "
        "multi-step workflows or routing. A simpler pipeline may suffice."
    )


# ---------------------------------------------------------------------------
# Memory — continuity layer
# ---------------------------------------------------------------------------

def should_use_memory(use_case: UseCase) -> tuple[bool, str]:
    """Memory is needed when the system must preserve user or workflow continuity."""

    if use_case.needs_memory:
        return True, (
            "Memory is recommended because the use case requires "
            "preserving user context, preferences, or conversation history."
        )

    return False, (
        "Memory is not primary because the use case does not require "
        "cross-session or cross-turn continuity."
    )


# ---------------------------------------------------------------------------
# Deterministic Code — business rules layer
# ---------------------------------------------------------------------------

def should_use_deterministic_code(use_case: UseCase) -> tuple[bool, str]:
    """Deterministic code is needed because strict business rules should not be left to model judgment."""

    if use_case.has_strict_business_rules:
        return True, (
            "Deterministic code is required because the use case has strict business rules "
            "that must produce exact, repeatable results. Do not delegate these to a model."
        )

    return False, (
        "Deterministic code is not the primary layer because the use case "
        "does not have strict business rules requiring exact computation."
    )


# ---------------------------------------------------------------------------
# HITL — safety layer
# ---------------------------------------------------------------------------

def should_use_hitl(use_case: UseCase) -> tuple[bool, str]:
    """HITL is needed because the use case has high risk or high business criticality."""

    if use_case.risk_level == "high" or use_case.business_criticality == "high":
        reasons = []
        if use_case.risk_level == "high":
            reasons.append("high risk level")
        if use_case.business_criticality == "high":
            reasons.append("high business criticality")
        return True, f"HITL is recommended because the use case has: {', '.join(reasons)}."

    return False, (
        "HITL is not primary because the use case has low/medium risk "
        "and low/medium business criticality."
    )


# ---------------------------------------------------------------------------
# Evaluation — proof layer
# ---------------------------------------------------------------------------

def should_use_evaluation(use_case: UseCase) -> tuple[bool, str]:
    """Evaluation is needed to prove correctness, reliability, safety, or output consistency."""

    triggers = []
    if use_case.needs_citations:
        triggers.append("citation accuracy must be verified")
    if use_case.needs_consistent_format:
        triggers.append("output format consistency must be measured")
    if use_case.needs_external_action:
        triggers.append("external actions require correctness validation")
    if use_case.needs_multi_step_workflow:
        triggers.append("multi-step workflows need trajectory evaluation")
    if use_case.risk_level in ("medium", "high"):
        triggers.append(f"risk level is {use_case.risk_level}")

    if triggers:
        return True, f"Evaluation is recommended because: {'; '.join(triggers)}."

    return False, (
        "Evaluation is not the primary concern because the use case is low-risk "
        "with no citation, format, action, or workflow requirements that need proving."
    )
