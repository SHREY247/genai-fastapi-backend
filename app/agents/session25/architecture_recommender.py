"""
agents/session25/architecture_recommender.py
---------------------------------------------
Session 25: Architecture Recommender Engine

This module ties decision rules to a single recommend_architecture() function.

How it works:
    1. Run every architecture rule against the use case.
    2. Collect recommended and not-recommended layers.
    3. Store reasoning for every layer.
    4. Add architectural warnings for common mistakes.

Teaching note:
    The recommender is purely deterministic. Given the same UseCase,
    it will always produce the same ArchitectureRecommendation.
    This is the point — architecture decisions should be systematic,
    not gut-feel.
"""

from __future__ import annotations

from collections.abc import Callable

from app.agents.session25.models import UseCase, ArchitectureRecommendation
from app.agents.session25.decision_rules import (
    should_use_rag,
    should_use_fine_tuning,
    should_use_tools,
    should_use_agents,
    should_use_memory,
    should_use_deterministic_code,
    should_use_hitl,
    should_use_evaluation,
)


# ---------------------------------------------------------------------------
# Rule registry — maps layer name to its decision function
# ---------------------------------------------------------------------------

ARCHITECTURE_RULES: dict[str, Callable[[UseCase], tuple[bool, str]]] = {
    "RAG": should_use_rag,
    "Fine-tuning": should_use_fine_tuning,
    "Tools": should_use_tools,
    "Agents": should_use_agents,
    "Memory": should_use_memory,
    "Deterministic Code": should_use_deterministic_code,
    "HITL": should_use_hitl,
    "Evaluation": should_use_evaluation,
}


# ---------------------------------------------------------------------------
# Warning generator
# ---------------------------------------------------------------------------

def _add_architecture_warnings(
    use_case: UseCase,
    recommended: list[str],
    not_recommended: list[str],
) -> list[str]:
    """
    Generate architectural warnings based on the recommendation.

    These warn about common mistakes students and practitioners make
    when choosing AI architectures.
    """
    warnings: list[str] = []

    # 1. Don't fine-tune for changing knowledge
    if use_case.needs_latest_knowledge and "Fine-tuning" in recommended:
        warnings.append(
            "Do not fine-tune the model to memorize fast-changing information. "
            "Use RAG for changing knowledge."
        )

    # 2. External actions need safety rails even without HITL
    if use_case.needs_external_action and "HITL" not in recommended:
        warnings.append(
            "External actions should still have validation, logging, "
            "and rollback paths."
        )

    # 3. Business rules belong in code, not models
    if use_case.has_strict_business_rules:
        warnings.append(
            "Strict business rules should be enforced with deterministic code, "
            "not model judgment."
        )

    # 4. Citations usually imply RAG
    if use_case.needs_citations and "RAG" not in recommended:
        warnings.append(
            "Citation requirements usually imply retrieval/source-grounding "
            "architecture."
        )

    # 5. Agents without tools may be unnecessary
    if "Agents" in recommended and "Tools" not in recommended:
        warnings.append(
            "An agent without tools may only coordinate text generation. "
            "Confirm whether real external actions are needed."
        )

    return warnings


# ---------------------------------------------------------------------------
# Main recommender
# ---------------------------------------------------------------------------

def recommend_architecture(use_case: UseCase) -> ArchitectureRecommendation:
    """
    Run all architecture decision rules against a use case.

    Returns an ArchitectureRecommendation with:
        - recommended:      layers that match the use case needs
        - not_recommended:  layers that are not primary for this use case
        - reasoning:        explanation for every layer decision
        - warnings:         common architectural mistakes to avoid
    """

    recommended: list[str] = []
    not_recommended: list[str] = []
    reasoning: dict[str, str] = {}

    # --- Run every rule ---
    for layer_name, rule_fn in ARCHITECTURE_RULES.items():
        is_recommended, reason = rule_fn(use_case)

        if is_recommended:
            recommended.append(layer_name)
        else:
            not_recommended.append(layer_name)

        reasoning[layer_name] = reason

    # --- Add warnings ---
    warnings = _add_architecture_warnings(use_case, recommended, not_recommended)

    return ArchitectureRecommendation(
        use_case_name=use_case.name,
        recommended=recommended,
        not_recommended=not_recommended,
        reasoning=reasoning,
        warnings=warnings,
    )
