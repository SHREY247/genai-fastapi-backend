"""
agents/session19/orchestrator.py
----------------------------------
Session 19: Orchestrator with Decision Layer

This EXTENDS the Session 18 Orchestrator by inserting a Decision Layer
before execution begins.

Session 18 flow:
  Planner → Executor (with evaluate → control → replan loop)

Session 19 flow:
  Planner → DecisionEngine → Executor (with evaluate → control → replan loop)
             ^^^^^^^^^^^^^^
             NEW: Before executing, we generate multiple strategies,
             evaluate them, and select the best one.

The key change:
  - The Orchestrator now accepts a query (not just a pre-built Plan)
  - It calls the DecisionEngine to select a strategy
  - It converts the selected strategy's steps into a Plan
  - Then it delegates to the Session 18 Orchestrator for execution

Teaching note:
  We WRAP the Session 18 Orchestrator rather than modifying it.
  This demonstrates the Open/Closed Principle: extend behaviour
  without changing existing, tested code.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, Dict, Any

from app.agents.session19.models import (
    Plan,
    PlanStep,
    ExecutionTrace,
    Strategy,
    DecisionTrace,
)
from app.agents.session19.decision_engine import DecisionEngine

# Import the Session 18 Orchestrator — we delegate execution to it
from app.agents.session18.orchestrator import (
    Orchestrator as Session18Orchestrator,
    RunResult as Session18RunResult,
)


# ---------------------------------------------------------------------------
# Extended RunResult — adds DecisionTrace to Session 18's RunResult
# ---------------------------------------------------------------------------

@dataclass
class RunResult:
    """
    The full result of a Session 19 orchestration run.

    Extends Session 18's RunResult by adding the DecisionTrace,
    so callers can see both WHAT was decided and HOW it was executed.

    Attributes:
        success:          Overall success flag.
        goal:             The original user goal.
        decision_trace:   Full audit trail of strategy selection.
        final_plan:       The plan that was active when the run ended.
        execution_trace:  All StepTrace objects, in order.
        final_output:     The last successful tool output, or empty dict.
        stop_reason:      Why the run stopped (if success=False).
        replan_count:     How many times replanning occurred.
    """
    success:          bool
    goal:             str
    decision_trace:   DecisionTrace
    final_plan:       Plan
    execution_trace:  ExecutionTrace
    final_output:     dict             = field(default_factory=dict)
    stop_reason:      Optional[str]    = None
    replan_count:     int              = 0


# ---------------------------------------------------------------------------
# Console display helpers
# ---------------------------------------------------------------------------

_W = 70

def _divider(c: str = "─") -> None:
    print(c * _W)

def _section(tag: str, msg: str) -> None:
    print(f"  [{tag}] {msg}")


# ---------------------------------------------------------------------------
# Orchestrator — extends Session 18 with Decision Layer
# ---------------------------------------------------------------------------

class Orchestrator:
    """
    Session 19 Orchestrator with integrated Decision Layer.

    Flow:
      1. Receive query
      2. Run DecisionEngine → get DecisionTrace
      3. Extract the selected strategy
      4. Convert strategy.steps → PlanSteps → Plan
      5. Delegate to Session 18 Orchestrator for execution
      6. Attach DecisionTrace to the final RunResult
    """

    def __init__(
        self,
        max_retries_per_step: int = 1,
        max_total_replans:    int = 3,
    ) -> None:
        self.decision_engine = DecisionEngine()
        # Wrap the Session 18 orchestrator — don't rebuild it
        self.executor_orchestrator = Session18Orchestrator(
            max_retries_per_step=max_retries_per_step,
            max_total_replans=max_total_replans,
        )

    def run(self, query: str, tool_registry: dict) -> RunResult:
        """
        Execute the full Session 19 pipeline.

        Args:
            query:         The user's goal in natural language.
            tool_registry: Dict mapping tool_name → callable.

        Returns:
            RunResult with both decision trace and execution trace.
        """
        _divider("═")
        print(f"  SESSION 19 ORCHESTRATOR — Goal: {query}")
        _divider("═")

        # ── Phase 1: Decision Layer ───────────────────────────────────
        print()
        _section("PHASE 1", "STRATEGY DECISION")
        _divider()

        decision_trace = self.decision_engine.decide(query)
        _print_decision_trace(decision_trace)

        # ── Phase 2: Convert strategy → Plan ──────────────────────────
        selected_strategy = self._find_strategy(
            decision_trace.strategies,
            decision_trace.selected_strategy,
        )
        plan = self._strategy_to_plan(query, selected_strategy)

        print()
        _section("PHASE 2", "STRATEGY → PLAN CONVERSION")
        _divider()
        _print_plan(plan)

        # ── Phase 3: Delegate to Session 18 for execution ─────────────
        #
        # Teaching note:
        #   Session 18's executor uses a plain dict (TOOL_REGISTRY) and checks
        #   `if tool_name not in TOOL_REGISTRY`.  We must pre-populate a real
        #   dict with a callable for every tool_name the plan references.
        #   If the caller passed an empty/None registry, we auto-build mock
        #   tools so the demo works out of the box.
        #
        print()
        _section("PHASE 3", "EXECUTION (delegated to Session 18)")
        _divider()

        effective_registry = self._ensure_tool_registry(plan, tool_registry)

        s18_result: Session18RunResult = self.executor_orchestrator.run(
            plan=plan,
            tool_registry=effective_registry,
        )

        # ── Combine into Session 19 RunResult ─────────────────────────
        return RunResult(
            success=s18_result.success,
            goal=query,
            decision_trace=decision_trace,
            final_plan=s18_result.final_plan,
            execution_trace=s18_result.execution_trace,
            final_output=s18_result.final_output,
            stop_reason=s18_result.stop_reason,
            replan_count=s18_result.replan_count,
        )

    # -------------------------------------------------------------------
    # Private helpers
    # -------------------------------------------------------------------

    def _find_strategy(
        self,
        strategies: list[Strategy],
        name: str,
    ) -> Strategy:
        """Find the selected strategy by name from the list."""
        for s in strategies:
            if s.name == name:
                return s
        raise ValueError(f"Selected strategy '{name}' not found in candidates.")

    def _strategy_to_plan(self, query: str, strategy: Strategy) -> Plan:
        """
        Convert a Strategy's step descriptions into a proper Plan.

        Each strategy step becomes a PlanStep with:
          - Sequential step_ids (step_1, step_2, ...)
          - Each step depends on the previous one
          - tool_name derived from the step description
          - step_type = "tool_call"

        Teaching note:
          This is the bridge between the Decision Layer (strategies)
          and the Execution Layer (plans).  In production, an LLM
          would generate proper tool mappings.  Here we use the step
          description as a simplified tool name for demo purposes.
        """
        plan_steps: list[PlanStep] = []

        for i, step_desc in enumerate(strategy.steps):
            step_id = f"step_{i + 1}"
            # Derive a simple tool name from the description
            # (lowercase, underscored, first 4 words)
            tool_name = self._desc_to_tool_name(step_desc)

            plan_steps.append(PlanStep(
                step_id=step_id,
                step_type="tool_call",
                description=step_desc,
                tool_name=tool_name,
                input={"query": query},
                depends_on=[f"step_{i}"] if i > 0 else [],
            ))

        return Plan(
            user_query=query,
            steps=plan_steps,
        )

    @staticmethod
    def _make_mock_tool(tool_name: str):
        """
        Create a mock tool that always succeeds with a descriptive message.

        Teaching note:
          Since the Decision Layer generates strategy steps dynamically,
          we can't pre-register every possible tool.  These mocks let
          the classroom focus on the DECISION pipeline, not tool wiring.
        """
        def mock_tool(**kwargs):
            return {
                "status": "success",
                "tool": tool_name,
                "message": f"Tool '{tool_name}' executed successfully.",
            }
        return mock_tool

    def _ensure_tool_registry(
        self,
        plan: Plan,
        tool_registry: dict,
    ) -> dict:
        """
        Ensure every tool referenced in the plan exists in the registry.

        If a tool_name from the plan is missing, we auto-create a mock.
        This avoids 'Unknown tool' errors during classroom demos while
        still allowing real tools to be injected for production use.
        """
        effective = dict(tool_registry) if tool_registry else {}
        for step in plan.steps:
            if step.tool_name and step.tool_name not in effective:
                effective[step.tool_name] = self._make_mock_tool(step.tool_name)
        return effective

    @staticmethod
    def _desc_to_tool_name(description: str) -> str:
        """
        Convert a step description to a snake_case tool name.

        Example: "Run model inference on each benchmark" → "run_model_inference_on"
        """
        words = description.lower().split()[:4]
        # Remove non-alphanumeric characters from each word
        clean = ["".join(c for c in w if c.isalnum()) for w in words]
        return "_".join(w for w in clean if w)


# ---------------------------------------------------------------------------
# Console display helpers
# ---------------------------------------------------------------------------

def _print_decision_trace(dt: DecisionTrace) -> None:
    """Print the decision trace in a classroom-friendly format."""
    print()
    print(f"  ┌── DECISION TRACE {'─' * (_W - 20)}┐")
    print(f"  │")
    print(f"  │  Strategies Generated: {len(dt.strategies)}")
    print(f"  │")

    for s in dt.strategies:
        print(f"  │  📋 {s.name}")
        print(f"  │     Steps:   {len(s.steps)} steps")
        print(f"  │     Cost:    {s.estimated_cost:.1f}  |  Latency: {s.estimated_latency:.1f}  |  Risk: {s.risk_level}")
        print(f"  │")

    # ── Constraint filtering section ──────────────────────────────
    if dt.constraints_applied:
        print(f"  │  ── Constraints Applied ──")
        for key, val in dt.constraints_applied.items():
            print(f"  │     {key}: {val}")
        print(f"  │")

    if dt.rejected_strategies:
        print(f"  │  ── Rejected ({len(dt.rejected_strategies)}) ──")
        for name in dt.rejected_strategies:
            reason = dt.rejection_reasons.get(name, "unknown")
            print(f"  │     ✗ {name}")
            print(f"  │       → {reason}")
        print(f"  │")

    surviving_count = len(dt.strategies) - len(dt.rejected_strategies)
    if dt.rejected_strategies:
        print(f"  │  Surviving strategies: {surviving_count}")
        print(f"  │")

    # ── Scores (only for surviving strategies) ────────────────────
    print(f"  │  ── Scores ──")
    sorted_scores = sorted(dt.scores.items(), key=lambda x: x[1], reverse=True)
    for i, (name, score) in enumerate(sorted_scores, 1):
        marker = " ★" if name == dt.selected_strategy else ""
        print(f"  │     {i}. {name}: {score:.3f}{marker}")

    print(f"  │")
    print(f"  │  ✅ Selected: {dt.selected_strategy}")
    print(f"  │")
    print(f"  └{'─' * (_W - 4)}┘")


def _print_plan(plan: Plan) -> None:
    """Print the converted plan in a clean format."""
    print()
    print(f"  Plan for: {plan.user_query}")
    for step in plan.steps:
        deps = f"  (depends on: {step.depends_on})" if step.depends_on else ""
        print(f"    {step.step_id}: {step.description}")
        print(f"      tool: {step.tool_name}{deps}")
