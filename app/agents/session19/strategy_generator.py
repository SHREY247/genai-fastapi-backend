"""
agents/session19/strategy_generator.py
----------------------------------------
Session 19: Strategy Generator

Produces 2–3 candidate strategies for a given user goal.

Teaching note:
  In production, this would call an LLM to brainstorm approaches.
  Here we simulate it deterministically so the classroom demo is
  reproducible — same query always produces the same strategies.

  The key insight is: before committing to a plan, the system
  EXPLORES multiple approaches and lets the evaluator pick the best one.
  This is the first step of the Decision Layer.
"""

from __future__ import annotations
from app.agents.session19.models import Strategy


class StrategyGenerator:
    """
    Generates candidate strategies for a given query.

    Each strategy is a realistic approach with different trade-offs
    in cost, latency, and risk.  The evaluator will score them later.
    """

    def generate(self, query: str) -> list[Strategy]:
        """
        Produce 2–3 candidate strategies for the given query.

        Args:
            query: The user's goal in natural language.

        Returns:
            A list of Strategy objects with populated cost/latency/risk.

        Teaching note:
          We use keyword matching to select domain-specific strategies.
          If no keyword matches, we return generic strategies.
          This mirrors how an LLM would adapt its suggestions to the domain.
        """
        q = query.lower()

        # ── Domain: LLM evaluation ────────────────────────────────────
        if "llm" in q and ("evaluat" in q or "perform" in q):
            return self._llm_evaluation_strategies()

        # ── Domain: customer / retention ──────────────────────────────
        if "customer" in q or "retention" in q:
            return self._customer_retention_strategies()

        # ── Domain: document / summariz ───────────────────────────────
        if "document" in q or "summariz" in q:
            return self._document_summary_strategies()

        # ── Fallback: generic strategies ──────────────────────────────
        return self._generic_strategies(query)

    # -------------------------------------------------------------------
    # Domain-specific strategy sets
    # -------------------------------------------------------------------

    def _llm_evaluation_strategies(self) -> list[Strategy]:
        """Strategies for evaluating LLM performance."""
        return [
            Strategy(
                name="Benchmark Suite",
                steps=[
                    "Select standard benchmarks (MMLU, HumanEval, TruthfulQA)",
                    "Run model inference on each benchmark",
                    "Calculate accuracy, F1, and pass@k metrics",
                    "Generate comparative report",
                ],
                estimated_cost=4.0,
                estimated_latency=6.0,
                risk_level="low",
            ),
            Strategy(
                name="Human Evaluation Panel",
                steps=[
                    "Design evaluation rubric with domain experts",
                    "Sample 100 representative prompts",
                    "Collect human ratings on fluency, accuracy, helpfulness",
                    "Compute inter-annotator agreement and final scores",
                ],
                estimated_cost=8.0,
                estimated_latency=9.0,
                risk_level="medium",
            ),
            Strategy(
                name="LLM-as-Judge",
                steps=[
                    "Configure a stronger LLM as the evaluator",
                    "Run pairwise comparisons on test prompts",
                    "Aggregate win rates across categories",
                    "Cross-validate with a small human sample",
                ],
                estimated_cost=3.0,
                estimated_latency=4.0,
                risk_level="medium",
            ),
        ]

    def _customer_retention_strategies(self) -> list[Strategy]:
        """Strategies for customer retention workflows."""
        return [
            Strategy(
                name="Data-Driven Retention",
                steps=[
                    "Pull customer transaction history from CRM",
                    "Run churn prediction model",
                    "Generate personalised retention offer",
                    "Send automated email with offer",
                ],
                estimated_cost=3.0,
                estimated_latency=4.0,
                risk_level="low",
            ),
            Strategy(
                name="Manual Outreach",
                steps=[
                    "Flag at-risk customers in dashboard",
                    "Assign account manager for personal call",
                    "Follow up with custom retention package",
                ],
                estimated_cost=7.0,
                estimated_latency=8.0,
                risk_level="low",
            ),
            Strategy(
                name="Aggressive Discount",
                steps=[
                    "Identify customers with declining engagement",
                    "Apply blanket 30% discount to next purchase",
                    "Track redemption rates",
                ],
                estimated_cost=6.0,
                estimated_latency=2.0,
                risk_level="high",
            ),
        ]

    def _document_summary_strategies(self) -> list[Strategy]:
        """Strategies for document summarisation workflows."""
        return [
            Strategy(
                name="Extractive Summary",
                steps=[
                    "Load and parse the document",
                    "Score sentences by TF-IDF relevance",
                    "Select top-k sentences as summary",
                ],
                estimated_cost=2.0,
                estimated_latency=3.0,
                risk_level="low",
            ),
            Strategy(
                name="Abstractive LLM Summary",
                steps=[
                    "Load and chunk the document",
                    "Send each chunk to LLM for summarisation",
                    "Merge chunk summaries into final summary",
                ],
                estimated_cost=5.0,
                estimated_latency=5.0,
                risk_level="medium",
            ),
        ]

    def _generic_strategies(self, query: str) -> list[Strategy]:
        """Fallback strategies when no domain keyword matches."""
        return [
            Strategy(
                name="Direct Approach",
                steps=[
                    f"Analyse the request: '{query}'",
                    "Execute the most straightforward solution",
                    "Validate the output",
                ],
                estimated_cost=3.0,
                estimated_latency=3.0,
                risk_level="low",
            ),
            Strategy(
                name="Research-First Approach",
                steps=[
                    f"Research context for: '{query}'",
                    "Synthesise findings into an action plan",
                    "Execute the refined plan",
                    "Review and iterate if needed",
                ],
                estimated_cost=5.0,
                estimated_latency=6.0,
                risk_level="medium",
            ),
        ]
