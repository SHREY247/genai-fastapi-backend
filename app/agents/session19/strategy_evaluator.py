"""
agents/session19/strategy_evaluator.py
----------------------------------------
Session 19: Strategy Evaluator

Scores each candidate strategy on three dimensions:
  1. Cost        — lower cost is better
  2. Latency     — lower latency is better
  3. Risk        — lower risk is better

Teaching note:
  The scoring formula is intentionally simple so students can trace
  the math by hand.  In production, weights would be configurable
  per use-case, and the inputs would come from real telemetry.

  Formula per strategy:
    score = (1 / cost) + (1 / latency) + risk_bonus

  Risk bonus mapping:
    "low"    → +2.0   (safest option gets biggest bonus)
    "medium" → +1.0
    "high"   → +0.0   (risky strategies get no bonus)

  Higher total score = better strategy.
"""

from __future__ import annotations
from app.agents.session19.models import Strategy


# Risk level → numeric bonus (higher = better)
_RISK_BONUS: dict[str, float] = {
    "low":    2.0,
    "medium": 1.0,
    "high":   0.0,
}


class StrategyEvaluator:
    """
    Scores a list of strategies using a transparent, deterministic formula.

    The scoring considers cost-efficiency, speed, and safety.
    Each dimension contributes independently so students can see
    which factor dominated the final ranking.
    """

    def evaluate(self, strategies: list[Strategy]) -> dict[str, float]:
        """
        Score each strategy and return a name → score mapping.

        Args:
            strategies: The candidate strategies to evaluate.

        Returns:
            Dict mapping strategy name to its numeric score.
            Higher score = better strategy.

        Teaching note:
          We round to 3 decimal places for clean classroom display.
          The formula is additive (not multiplicative) so one extreme
          value doesn't dominate — students can reason about each term.
        """
        scores: dict[str, float] = {}

        for strategy in strategies:
            # Each term rewards LOWER values (via inverse)
            cost_score    = 1.0 / max(strategy.estimated_cost, 0.1)
            latency_score = 1.0 / max(strategy.estimated_latency, 0.1)

            # Risk bonus: safer strategies get a higher bonus
            risk_bonus = _RISK_BONUS.get(strategy.risk_level, 0.0)

            total = cost_score + latency_score + risk_bonus
            scores[strategy.name] = round(total, 3)

        return scores
