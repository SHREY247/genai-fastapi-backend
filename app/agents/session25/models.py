"""
agents/session25/models.py
--------------------------
Session 25: Typed Models for Architecture Decision Logic

Two core models:

    UseCase — describes what a system needs (knowledge, actions, rules, etc.)
    ArchitectureRecommendation — the deterministic output of the recommender

Teaching note:
    Every boolean flag in UseCase maps to one architecture layer.
    This is intentional — students should see that architecture decisions
    start from REQUIREMENTS, not from technology preferences.

    needs_private_knowledge   → RAG
    needs_latest_knowledge    → RAG
    needs_citations           → RAG + Evaluation
    needs_consistent_style    → Fine-tuning
    needs_consistent_format   → Fine-tuning + Evaluation
    needs_behavior_adaptation → Fine-tuning
    needs_external_action     → Tools + Evaluation
    needs_multi_step_workflow → Agents + Evaluation
    needs_routing             → Agents
    needs_memory              → Memory
    has_strict_business_rules → Deterministic Code
    risk_level "high"         → HITL + Evaluation
    business_criticality "high" → HITL
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


# ---------------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------------

RiskLevel = Literal["low", "medium", "high"]
BusinessCriticality = Literal["low", "medium", "high"]


# ---------------------------------------------------------------------------
# UseCase — the input to the architecture recommender
# ---------------------------------------------------------------------------

@dataclass
class UseCase:
    """
    Describes an AI use case through feature flags.

    Each flag answers a specific architecture question:
    - Does the system need private or fast-changing knowledge?
    - Does the system need to take external actions?
    - Does the system need consistent style or format?
    - Does the system need multi-step coordination?
    - Are there strict business rules that must be deterministic?
    - What is the risk level and business criticality?
    """

    name: str
    description: str

    # --- Knowledge needs (→ RAG) ---
    needs_private_knowledge: bool = False
    needs_latest_knowledge: bool = False
    needs_citations: bool = False

    # --- Behavior needs (→ Fine-tuning) ---
    needs_consistent_style: bool = False
    needs_consistent_format: bool = False
    needs_behavior_adaptation: bool = False

    # --- Action & coordination needs (→ Tools / Agents) ---
    needs_external_action: bool = False
    needs_multi_step_workflow: bool = False
    needs_routing: bool = False
    needs_memory: bool = False

    # --- Control & safety needs (→ Code / HITL) ---
    has_strict_business_rules: bool = False
    risk_level: RiskLevel = "low"
    business_criticality: BusinessCriticality = "low"


# ---------------------------------------------------------------------------
# ArchitectureRecommendation — the output of the recommender
# ---------------------------------------------------------------------------

@dataclass
class ArchitectureRecommendation:
    """
    The deterministic output of the architecture recommender.

    Attributes:
        use_case_name:    Name of the evaluated use case.
        recommended:      Architecture layers that ARE recommended.
        not_recommended:  Architecture layers that are NOT primary.
        reasoning:        Why each layer was or was not recommended.
        warnings:         Architectural warnings and common mistakes.
    """

    use_case_name: str
    recommended: list[str] = field(default_factory=list)
    not_recommended: list[str] = field(default_factory=list)
    reasoning: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
