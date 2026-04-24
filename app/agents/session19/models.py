"""
agents/session19/models.py
---------------------------
Session 19: Decision Layer Models

This file defines the NEW model types introduced in Session 19.

Teaching note:
  Session 18 gave us plan-level intelligence (evaluate → replan).
  Session 19 adds a DECISION step before execution begins:
    "Given a goal, which STRATEGY should we use?"

  Two new types:
    • Strategy       — a named approach with estimated cost, latency, risk
    • DecisionTrace  — the full audit trail of strategy evaluation

  These sit BEFORE the Plan/Execute cycle.  The selected Strategy's
  steps are converted into PlanSteps for the existing executor.

We re-export all Session 18 types so session19 code stays self-contained.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Dict, Optional


# ---------------------------------------------------------------------------
# Re-export upstream types so session19 code stays self-contained
# ---------------------------------------------------------------------------

from app.agents.session18.models import (          # noqa: F401
    Plan,
    PlanStep,
    ExecutionResult,
    FinalResponse,
    StepTrace,
    ExecutionTrace,
    PlanEvaluation,
    PlanState,
    PlanRevision,
    ReplanDecision,
)
from app.agents.session18.evaluator import StepEvaluation   # noqa: F401
from app.agents.session17.control import ControlDecision    # noqa: F401


# ---------------------------------------------------------------------------
# Strategy — one candidate approach to achieving the user's goal
# ---------------------------------------------------------------------------

@dataclass
class Strategy:
    """
    A named strategy (approach) for solving the user's goal.

    The StrategyGenerator produces 2–3 of these, each representing
    a different way to accomplish the same objective.

    Attributes:
        name:              Human-readable name (e.g. "API-first approach").
        steps:             Ordered list of step descriptions (plain strings).
                           These get converted to PlanSteps after selection.
        estimated_cost:    Relative cost on 0–10 scale (lower = cheaper).
        estimated_latency: Relative latency on 0–10 scale (lower = faster).
        risk_level:        Qualitative risk: "low", "medium", or "high".

    Teaching note:
      In a production system, cost/latency/risk would come from historical
      telemetry or LLM estimation.  Here we use hand-picked values so the
      scoring logic is transparent in the classroom.
    """
    name:              str
    steps:             List[str]
    estimated_cost:    float
    estimated_latency: float
    risk_level:        str          # "low" | "medium" | "high"


# ---------------------------------------------------------------------------
# DecisionTrace — audit trail of the strategy selection process
# ---------------------------------------------------------------------------

@dataclass
class DecisionTrace:
    """
    Records the full strategy evaluation and selection process.

    Attached to the RunResult so the classroom (and future observability
    dashboards) can see WHY a particular strategy was chosen.

    Attributes:
        strategies:           All candidate strategies that were generated.
        scores:               Numeric score for each strategy, keyed by name.
        selected_strategy:    Name of the strategy that was selected.
        reasoning:            Human-readable explanation of the selection.
        rejected_strategies:  Names of strategies removed by constraint filtering.
        rejection_reasons:    Why each rejected strategy was filtered out.
        constraints_applied:  The constraint dict that was used for filtering.

    Teaching note:
      This is the "explainability" layer for the Decision Engine.
      Asking "why did the system choose Strategy B?" is answered entirely
      by inspecting this trace — no need to re-run anything.

      The rejected_strategies / rejection_reasons fields were added to
      support constraint filtering.  They show not just what was CHOSEN,
      but also what was EXCLUDED and why — critical for auditing.
    """
    strategies:           List[Strategy]
    scores:               Dict[str, float]
    selected_strategy:    str
    reasoning:            str
    # Constraint filtering fields (defaults keep backward compatibility)
    rejected_strategies:  List[str]          = field(default_factory=list)
    rejection_reasons:    Dict[str, str]     = field(default_factory=dict)
    constraints_applied:  Dict[str, object]  = field(default_factory=dict)
