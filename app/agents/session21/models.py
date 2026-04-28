"""
Session 21 — Models
===================
All data models for the stateful customer support workflow.

Key teaching point:
    State ≠ Trace ≠ Memory
    - State: the *current* snapshot of a case (SupportCase)
    - Trace: the *ordered log* of every step/event (list[TraceEvent])
    - Memory: *persisted knowledge* that outlives a single workflow run
      (short-term = session cache, long-term = customer history)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional


# ---------------------------------------------------------------------------
# Trace — an append-only log of what happened at each workflow step
# ---------------------------------------------------------------------------

@dataclass
class TraceEvent:
    """One entry in the workflow trace."""
    step: str                          # e.g. "classify_issue", "apply_risk_guard"
    timestamp: str                     # ISO-format string
    message: str                       # human-readable description
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Business data models (returned by tools)
# ---------------------------------------------------------------------------

@dataclass
class OrderDetails:
    """Details about a customer order — returned by lookup_order()."""
    order_id: str
    item_name: str
    amount: float                      # dollar value
    status: str                        # "delivered", "in_transit", "processing"
    expected_delivery: Optional[str] = None   # ISO date
    delivered_date: Optional[str] = None      # ISO date


@dataclass
class CustomerProfile:
    """Customer record — returned by lookup_customer()."""
    customer_id: str
    name: str
    tier: str                          # "standard", "gold", "vip"
    preferred_language: str            # "en", "es", etc.
    past_complaints: int               # count of prior complaints


@dataclass
class PolicyContext:
    """Retrieved policy text that guides the resolution decision."""
    policy_name: str                   # e.g. "refund", "delivery_delay"
    policy_text: str                   # the actual policy guidance
    applies_to_tier: Optional[str] = None


# ---------------------------------------------------------------------------
# Workflow metrics — computed after the workflow completes
# ---------------------------------------------------------------------------

@dataclass
class WorkflowMetrics:
    """Quantitative metrics for a single workflow run."""
    tool_selection_accuracy: float     # 0.0 – 1.0
    task_completion_rate: float        # 0.0 or 1.0
    human_intervention_rate: float     # 0.0 or 1.0
    step_efficiency: float             # 0.0 – 1.0


# ---------------------------------------------------------------------------
# SupportCase — the single, evolving state object for a workflow run
# ---------------------------------------------------------------------------

@dataclass
class SupportCase:
    """
    The central state object.  Every workflow step reads and writes to this.

    Teaching note:
        This is *state*, not a trace.  The trace is a *subset* of the state
        (case.trace).  State is mutable and represents "where we are right
        now".  Trace is append-only and represents "how we got here".
    """
    # --- identifiers ---
    case_id: str
    customer_id: str
    order_id: str

    # --- input ---
    customer_message: str

    # --- classification ---
    issue_type: str = ""               # "delivery_delay", "damaged_item", "refund_request", etc.
    priority: str = "medium"           # "low", "medium", "high", "critical"

    # --- workflow progress ---
    current_step: str = "created"      # tracks which step we're on
    status: str = "open"               # "open", "in_progress", "waiting_for_human",
                                       # "completed", "rejected"

    # --- enrichment (filled by tools / policy) ---
    policy_context: Optional[PolicyContext] = None
    order_details: Optional[OrderDetails] = None
    customer_details: Optional[CustomerProfile] = None

    # --- resolution ---
    recommended_action: str = ""       # e.g. "issue_refund", "send_replacement", "escalate"
    risk_level: str = "low"            # "low", "medium", "high"
    requires_human_approval: bool = False
    approval_status: str = "not_required"  # "not_required", "pending", "approved", "rejected"
    final_response: str = ""           # drafted customer-facing message

    # --- observability ---
    trace: list[TraceEvent] = field(default_factory=list)
    tools_used: list[str] = field(default_factory=list)
    expected_tools: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# WorkflowResult — the final output returned by run_support_workflow()
# ---------------------------------------------------------------------------

@dataclass
class WorkflowResult:
    """Wraps the completed case + its computed metrics."""
    case: SupportCase
    metrics: WorkflowMetrics
