"""
agents/session19/strategy_selector.py
---------------------------------------
Session 19: Strategy Selector

Picks the best strategy from the scored candidates.

Teaching note:
  This is intentionally the simplest component in the Decision Layer.
  It does ONE thing: find the strategy with the highest score.

  In production, you might add:
    - Tie-breaking rules (prefer lower risk when scores are equal)
    - User preference overrides
    - A/B testing (randomly select between close scores)

  But for teaching, max(scores) is the right level of complexity.
  It makes the pipeline easy to trace end-to-end.
"""

from __future__ import annotations


class StrategySelector:
    """
    Selects the best strategy by finding the one with the highest score.
    """

    def select(self, scores: dict[str, float]) -> str:
        """
        Return the name of the strategy with the highest score.

        Args:
            scores: Dict mapping strategy name → numeric score.

        Returns:
            Name of the winning strategy.

        Raises:
            ValueError: If scores dict is empty.
        """
        if not scores:
            raise ValueError("Cannot select from an empty scores dict.")

        # max() on dict items by value — clean and readable
        best_name = max(scores, key=scores.get)
        return best_name
