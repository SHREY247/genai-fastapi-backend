"""
agents/session19/decision_engine.py
-------------------------------------
Session 19: Decision Engine

The Decision Engine is the coordinator of the Decision Layer.
It wires together:
  1. StrategyGenerator  → produce candidates
  2. StrategyEvaluator  → score them
  3. StrategySelector   → pick the best one
  4. DecisionTrace      → record everything for observability

Teaching note:
  This mirrors how the Orchestrator coordinates the execution pipeline.
  The Decision Engine coordinates the DECISION pipeline.

  Before Session 19:
    Query → Plan → Execute

  After Session 19:
    Query → [Generate → Evaluate → Select] → Plan → Execute
             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
             This is the Decision Engine's job.

  The DecisionTrace it produces is the "explainability receipt" —
  anyone can later ask "why this strategy?" and get a clear answer.
"""

from __future__ import annotations

from app.agents.session19.models import Strategy, DecisionTrace
from app.agents.session19.strategy_generator import StrategyGenerator
from app.agents.session19.strategy_evaluator import StrategyEvaluator
from app.agents.session19.strategy_selector import StrategySelector


class DecisionEngine:
    """
    Orchestrates the full strategy decision pipeline.

    Takes a user query and returns a DecisionTrace containing:
      - All candidate strategies
      - Their scores
      - Which one was selected and why
    """

    def __init__(self) -> None:
        self.generator = StrategyGenerator()
        self.evaluator = StrategyEvaluator()
        self.selector  = StrategySelector()

    def decide(self, query: str) -> DecisionTrace:
        """
        Run the full decision pipeline for the given query.

        Steps:
          1. Generate candidate strategies
          2. Score each strategy
          3. Select the best one
          4. Build an explainable DecisionTrace

        Args:
            query: The user's goal in natural language.

        Returns:
            DecisionTrace with the full audit trail.
        """
        # Step 1: Generate candidate strategies
        strategies = self.generator.generate(query)

        # Step 2: Score each strategy
        scores = self.evaluator.evaluate(strategies)

        # Step 3: Select the best strategy
        selected_name = self.selector.select(scores)

        # Step 4: Build the reasoning string for explainability
        # Show the ranking so students can see WHY this one won
        sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        ranking_lines = [
            f"  {i}. {name} (score: {score:.3f})"
            for i, (name, score) in enumerate(sorted_scores, 1)
        ]
        reasoning = (
            f"Selected '{selected_name}' because it had the highest score.\n"
            f"Full ranking:\n" + "\n".join(ranking_lines)
        )

        return DecisionTrace(
            strategies=strategies,
            scores=scores,
            selected_strategy=selected_name,
            reasoning=reasoning,
        )
