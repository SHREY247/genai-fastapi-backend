"""
agents/session25/demo_architecture_decisions.py
-------------------------------------------------
Session 25: Architecture Recommender Demo

Run from repo root:
    python -m app.agents.session25.demo_architecture_decisions

No API keys. No network calls. Pure deterministic logic.
"""

from __future__ import annotations

import json
from dataclasses import asdict

from app.agents.session25.models import UseCase
from app.agents.session25.use_cases import USE_CASES
from app.agents.session25.architecture_recommender import recommend_architecture


SEPARATOR = "=" * 72


def print_recommendation(use_case: UseCase) -> None:
    """Print a formatted architecture recommendation for a single use case."""

    rec = recommend_architecture(use_case)

    print(f"\n{SEPARATOR}")
    print(f"  📋  {use_case.name}")
    print(SEPARATOR)
    print(f"\n  Description: {use_case.description}\n")

    # Recommended
    print("  ✅ Recommended Architecture Layers:")
    if rec.recommended:
        for layer in rec.recommended:
            print(f"      • {layer}")
    else:
        print("      (none — consider whether an LLM is even needed)")

    # Not recommended
    print("\n  ❌ Not Primary / Not Recommended:")
    if rec.not_recommended:
        for layer in rec.not_recommended:
            print(f"      • {layer}")
    else:
        print("      (none)")

    # Reasoning
    print("\n  📖 Reasoning:")
    for layer, reason in rec.reasoning.items():
        sym = "✅" if layer in rec.recommended else "❌"
        print(f"      {sym} {layer}: {reason}")

    # Warnings
    if rec.warnings:
        print("\n  ⚠️  Warnings:")
        for w in rec.warnings:
            print(f"      ⚠️  {w}")

    # JSON
    print("\n  📦 JSON Output:")
    out = json.dumps(asdict(rec), indent=2)
    for line in out.split("\n"):
        print(f"      {line}")

    print()


def main() -> None:
    """Run the architecture recommender demo for all use cases."""

    print(f"\n{SEPARATOR}")
    print("  Session 25 — Architecture Recommender Demo")
    print("  RAG vs Fine-Tuning vs Tools vs Agents")
    print("  Choosing the Right AI Architecture Before Building")
    print(SEPARATOR)
    print("\n  Core Framework:")
    print("      RAG            = knowledge")
    print("      Fine-tuning    = behavior")
    print("      Tools          = action")
    print("      Agents         = coordination")
    print("      Memory         = continuity")
    print("      Evaluation     = proof")
    print("      HITL           = safety")
    print("      Code           = deterministic business rules")
    print(f"\n  Evaluating {len(USE_CASES)} use cases...\n")

    for uc in USE_CASES:
        print_recommendation(uc)

    # Summary table
    print(f"\n{SEPARATOR}")
    print("  📊  Summary")
    print(SEPARATOR)
    print(f"\n  {'Use Case':<40} {'Recommended Layers'}")
    print(f"  {'-' * 40} {'-' * 30}")

    for uc in USE_CASES:
        r = recommend_architecture(uc)
        layers = ", ".join(r.recommended) if r.recommended else "(minimal)"
        print(f"  {uc.name:<40} {layers}")

    print(f"\n{SEPARATOR}")
    print("  ✅ Demo complete. All decisions are deterministic.")
    print(SEPARATOR + "\n")


if __name__ == "__main__":
    main()
