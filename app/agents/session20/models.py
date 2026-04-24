"""
agents/session20/models.py
---------------------------
Session 20: Evaluation & Trace Debugging Models

This file defines the NEW model types introduced in Session 20.

Teaching note:
  Session 19 taught: "How does the system decide?"
  Session 20 teaches: "Was that decision correct? Where did it fail?"

  Two new types:
    • EvaluationResult  — a scored verdict on decision + execution quality
    • TraceDebugReport  — root-cause analysis derived from trace data

  These sit AFTER the Decide/Execute cycle.  They consume the
  DecisionTrace and ExecutionTrace to produce actionable analysis.

  Key insight for students:
    Traces are not just logs.  Traces are DEBUGGING EVIDENCE.
    The EvaluationEngine reads them like a doctor reads lab results.
    The TraceDebugger reads them like a detective reads evidence.

We re-export Session 19 types so session20 code stays self-contained.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Dict, Optional


# ---------------------------------------------------------------------------
# Re-export upstream types so session20 code stays self-contained
# ---------------------------------------------------------------------------

from app.agents.session19.models import (         # noqa: F401
    Plan,
    PlanStep,
    ExecutionResult,
    FinalResponse,
    StepTrace,
    ExecutionTrace,
    Strategy,
    DecisionTrace,
)


# ---------------------------------------------------------------------------
# EvaluationResult — scored verdict on decision + execution quality
# ---------------------------------------------------------------------------

@dataclass
class EvaluationResult:
    """
    Quantitative evaluation of the decision and execution.

    Produced by the EvaluationEngine after a full run completes.
    Three independent scores plus a weighted overall score.

    Attributes:
        decision_quality_score:     How good was the strategy selection?
                                    1.0 = optimal choice, 0.0 = worst possible.
        constraint_adherence_score: Did the selected strategy respect all
                                    constraints? 1.0 = fully compliant, 0.0 = violated.
        execution_success_score:    Did execution complete without critical failure?
                                    1.0 = all steps succeeded, 0.0 = total failure.
        overall_score:              Weighted combination of the three scores.
                                    Weights: decision=40%, constraint=30%, execution=30%.
        failure_points:             List of specific problems detected.
        recommendations:            List of actionable suggestions to improve.

    Teaching note:
      The three-score breakdown forces students to reason about WHERE
      things went wrong.  "Overall score is 0.4" is useless.
      "Decision was fine (0.9) but execution collapsed (0.0)" — now
      you know the problem is in the executor, not the decision layer.
    """
    decision_quality_score:     float
    constraint_adherence_score: float
    execution_success_score:    float
    overall_score:              float
    failure_points:             List[str]    = field(default_factory=list)
    recommendations:            List[str]    = field(default_factory=list)


# ---------------------------------------------------------------------------
# TraceDebugReport — root-cause analysis from trace data
# ---------------------------------------------------------------------------

@dataclass
class TraceDebugReport:
    """
    A structured debugging report derived from trace inspection.

    Produced by the TraceDebugger after analyzing the DecisionTrace
    and EvaluationResult together.

    Attributes:
        selected_strategy:     Which strategy was chosen (for context).
        rejected_strategies:   Which strategies were filtered out.
        detected_issues:       List of problems found during analysis.
        root_cause:            Single most likely root cause of failure.
        recommended_fix:       Actionable fix for the root cause.

    Teaching note:
      This report answers three questions students should always ask:
        1. "What went wrong?"        → detected_issues
        2. "Why did it go wrong?"    → root_cause
        3. "How do we fix it?"       → recommended_fix

      In production, this would feed into auto-remediation systems.
      For teaching, it makes invisible failures visible.
    """
    selected_strategy:    str
    rejected_strategies:  List[str]
    detected_issues:      List[str]
    root_cause:           str
    recommended_fix:      str
