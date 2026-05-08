"""
agents/session25/use_cases.py
------------------------------
Session 25: Pre-Built Use Cases for Architecture Decision Demos

Each use case is designed to teach a specific architecture pattern:

    1. HR Policy Assistant         → RAG + Evaluation
    2. Brand Tone Email Generator  → Fine-tuning (RAG/tools/agents not primary)
    3. Refund Automation Agent     → Hybrid: RAG + Tools + Agents + Code + HITL + Eval
    4. Structured Support Triage   → Fine-tuning + Deterministic Code + Evaluation
    5. Fashion Shopping Assistant  → Hybrid: nearly everything needed
    6. Invoice Total Calculator    → Deterministic code first, LLM not needed
    7. Simple FAQ Bot              → Minimal architecture, may need nothing fancy

Teaching note:
    Walk students through use cases 1–3 first to show the range.
    Then let them predict the architecture for 4–7 before running the demo.
"""

from __future__ import annotations

from app.agents.session25.models import UseCase


# ---------------------------------------------------------------------------
# Use Case Definitions
# ---------------------------------------------------------------------------

USE_CASES: list[UseCase] = [

    # 1. HR Policy Assistant
    UseCase(
        name="HR Policy Assistant",
        description=(
            "Answers employee questions from internal HR policy documents. "
            "Must cite specific policy sections."
        ),
        needs_private_knowledge=True,
        needs_citations=True,
        risk_level="medium",
        business_criticality="medium",
    ),

    # 2. Brand Tone Email Generator
    UseCase(
        name="Brand Tone Email Generator",
        description=(
            "Generates marketing emails in a consistent brand voice. "
            "Output must match established brand tone and style guidelines."
        ),
        needs_consistent_style=True,
        needs_behavior_adaptation=True,
        risk_level="low",
        business_criticality="medium",
    ),

    # 3. Refund Automation Agent
    UseCase(
        name="Refund Automation Agent",
        description=(
            "Checks order status, payment status, refund policy, and processes "
            "refund requests. Involves real money and customer trust."
        ),
        needs_private_knowledge=True,
        needs_external_action=True,
        needs_multi_step_workflow=True,
        needs_routing=True,
        has_strict_business_rules=True,
        risk_level="high",
        business_criticality="high",
    ),

    # 4. Structured Support Triage
    UseCase(
        name="Structured Support Triage",
        description=(
            "Classifies support tickets into category, risk level, and "
            "human review requirement. Output must be structured and consistent."
        ),
        needs_consistent_format=True,
        needs_behavior_adaptation=True,
        has_strict_business_rules=True,
        risk_level="medium",
        business_criticality="medium",
    ),

    # 5. AnyCompany Fashion Shopping Assistant
    UseCase(
        name="AnyCompany Fashion Shopping Assistant",
        description=(
            "Personalizes the fashion shopping experience with catalog browsing, "
            "style advice, recommendations, and cart actions. "
            "Remembers user preferences across sessions."
        ),
        needs_private_knowledge=True,
        needs_latest_knowledge=True,
        needs_consistent_style=True,
        needs_behavior_adaptation=True,
        needs_external_action=True,
        needs_multi_step_workflow=True,
        needs_memory=True,
        risk_level="medium",
        business_criticality="high",
    ),

    # 6. Invoice Total Calculator
    UseCase(
        name="Invoice Total Calculator",
        description=(
            "Calculates invoice totals using line items, tax rates, discounts, "
            "and business rules. Must produce exact numbers every time."
        ),
        has_strict_business_rules=True,
        risk_level="medium",
        business_criticality="high",
    ),

    # 7. Simple FAQ Bot
    UseCase(
        name="Simple FAQ Bot",
        description=(
            "Answers a fixed set of public, low-risk frequently asked questions. "
            "No private data, no actions, no complex workflows."
        ),
        risk_level="low",
        business_criticality="low",
    ),
]
