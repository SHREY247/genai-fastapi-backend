"""
agents/session19/decision_engine.py
-------------------------------------
Session 19: Decision Engine (with Constraint Filtering)

The Decision Engine is the coordinator of the Decision Layer.
It wires together:
  1. StrategyGenerator  → produce candidates
  2. filter_strategies  → remove strategies that violate constraints
  3. StrategyEvaluator  → score surviving candidates
  4. StrategySelector   → pick the best one
  5. DecisionTrace      → record everything for observability

Teaching note:
  This mirrors how the Orchestrator coordinates the execution pipeline.
  The Decision Engine coordinates the DECISION pipeline.

  Before constraints:
    Query → [Generate → Evaluate → Select] → Plan → Execute

  After constraints:
    Query → [Generate → FILTER → Evaluate → Select] → Plan → Execute
                        ^^^^^^
                        NEW: reject strategies that exceed cost/latency
                        limits or have unacceptable risk levels BEFORE
                        wasting compute on scoring them.

  Why filter BEFORE evaluation?
    1. Efficiency    — don't score strategies you'll never use
    2. Correctness   — prevents a cheap-but-forbidden strategy from winning
    3. Transparency  — the DecisionTrace shows exactly what was rejected and why
"""

from __future__ import annotations
from typing import Tuple

from app.agents.session19.models import Strategy, DecisionTrace
from app.agents.session19.strategy_generator import StrategyGenerator
from app.agents.session19.strategy_evaluator import StrategyEvaluator
from app.agents.session19.strategy_selector import StrategySelector


# ---------------------------------------------------------------------------
# Default constraints — hardcoded for teaching clarity
# ---------------------------------------------------------------------------
# In production, these would come from a config file, database,
# or per-request parameters.  Hardcoding keeps the demo deterministic
# and lets students modify values to see the effect immediately.

DEFAULT_CONSTRAINTS = {
    "max_cost":            5.0,
    "max_latency":         6.0,
    "allowed_risk_levels": ["low", "medium"],
}


class DecisionEngine:
    """
    Orchestrates the full strategy decision pipeline.

    Pipeline:
      generate → filter (constraints) → evaluate → select → trace

    Takes a user query and returns a DecisionTrace containing:
      - All candidate strategies (including rejected ones)
      - Which strategies were rejected and why
      - Scores for surviving strategies
      - Which one was selected and why
    """

    def __init__(self, constraints: dict | None = None) -> None:
        self.generator   = StrategyGenerator()
        self.evaluator   = StrategyEvaluator()
        self.selector    = StrategySelector()
        # Allow constraints to be injected (useful for testing),
        # but default to the hardcoded teaching values
        self.constraints = constraints or DEFAULT_CONSTRAINTS

    def decide(self, query: str) -> DecisionTrace:
        """
        Run the full decision pipeline for the given query.

        Steps:
          1. Generate candidate strategies
          2. Filter out strategies that violate constraints
          3. Score each SURVIVING strategy
          4. Select the best one
          5. Build an explainable DecisionTrace

        Args:
            query: The user's goal in natural language.

        Returns:
            DecisionTrace with the full audit trail.

        Raises:
            RuntimeError: If all strategies are rejected by constraints.
        """
        # Step 1: Generate candidate strategies
        all_strategies = self.generator.generate(query)

        # Step 2: Filter strategies against constraints
        valid_strategies, rejected_names, rejection_reasons = (
            self.filter_strategies(all_strategies, self.constraints)
        )

        # Step 3: Guard — refuse to continue with zero valid strategies
        if not valid_strategies:
            raise RuntimeError(
                f"No valid strategy after applying constraints.\n"
                f"  Constraints: {self.constraints}\n"
                f"  Rejected: {rejection_reasons}"
            )

        # Step 4: Score only the surviving strategies
        scores = self.evaluator.evaluate(valid_strategies)

        # Step 5: Select the best strategy
        selected_name = self.selector.select(scores)

        # Step 6: Build the reasoning string for explainability
        sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        ranking_lines = [
            f"  {i}. {name} (score: {score:.3f})"
            for i, (name, score) in enumerate(sorted_scores, 1)
        ]

        # Include constraint info in the reasoning for classroom clarity
        filter_note = ""
        if rejected_names:
            filter_note = (
                f"Constraint filtering removed {len(rejected_names)} "
                f"strateg{'y' if len(rejected_names) == 1 else 'ies'}: "
                f"{', '.join(rejected_names)}.\n"
            )

        reasoning = (
            f"{filter_note}"
            f"Selected '{selected_name}' because it had the highest score "
            f"among {len(valid_strategies)} valid strategies.\n"
            f"Full ranking:\n" + "\n".join(ranking_lines)
        )

        return DecisionTrace(
            strategies=all_strategies,          # ALL generated (for audit)
            scores=scores,                      # only valid strategies scored
            selected_strategy=selected_name,
            reasoning=reasoning,
            rejected_strategies=rejected_names,
            rejection_reasons=rejection_reasons,
            constraints_applied=self.constraints,
        )

    # -------------------------------------------------------------------
    # Constraint Filtering
    # -------------------------------------------------------------------

    @staticmethod
    def filter_strategies(
        strategies: list[Strategy],
        constraints: dict,
    ) -> Tuple[list[Strategy], list[str], dict[str, str]]:
        """
        Filter strategies against hard constraints.

        For each strategy, check:
          • estimated_cost    ≤ max_cost
          • estimated_latency ≤ max_latency
          • risk_level        ∈ allowed_risk_levels

        Args:
            strategies:  All candidate strategies.
            constraints: Dict with max_cost, max_latency, allowed_risk_levels.

        Returns:
            Tuple of:
              - valid_strategies:   strategies that passed all constraints
              - rejected_names:     names of strategies that were rejected
              - rejection_reasons:  dict mapping rejected name → reason string

        Teaching note:
          We collect ALL reasons a strategy is rejected, not just the first.
          This makes the classroom output more informative — students can
          see "this strategy failed on 2 of 3 checks, not just 1."
        """
        max_cost            = constraints.get("max_cost", float("inf"))
        max_latency         = constraints.get("max_latency", float("inf"))
        allowed_risk_levels = constraints.get("allowed_risk_levels", ["low", "medium", "high"])

        valid:    list[Strategy]  = []
        rejected: list[str]      = []
        reasons:  dict[str, str] = {}

        for strategy in strategies:
            violations: list[str] = []

            if strategy.estimated_cost > max_cost:
                violations.append(
                    f"cost {strategy.estimated_cost:.1f} > max {max_cost:.1f}"
                )

            if strategy.estimated_latency > max_latency:
                violations.append(
                    f"latency {strategy.estimated_latency:.1f} > max {max_latency:.1f}"
                )

            if strategy.risk_level not in allowed_risk_levels:
                violations.append(
                    f"risk '{strategy.risk_level}' not in {allowed_risk_levels}"
                )

            if violations:
                rejected.append(strategy.name)
                reasons[strategy.name] = "; ".join(violations)
            else:
                valid.append(strategy)

        return valid, rejected, reasons
