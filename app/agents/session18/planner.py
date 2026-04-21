"""
agents/session18/planner.py
----------------------------
Session 18: Standalone Planner for Teaching Scenarios

This planner is SEPARATE from Session 15's PlannerAgent.
It creates plans for the four Session 18 teaching scenarios
without depending on the leave-management domain from Session 15.

Teaching note:
  In Session 15, the planner matched against leave-management queries.
  In Session 18, we want generic, goal-oriented plans so we can demonstrate
  plan validity and replanning clearly.

  The planner is still deterministic — no LLM calls.
  It uses a simple goal-keyword lookup to select the right plan template.

Supported goals:
  "customer_missing"  → retention email when customer data is unavailable
  "transient_timeout" → document summarisation with flaky loader
  "strategy_failure"  → competitor pricing report via scraping
  "replan_loop"       → appointment booking with broken calendar
"""

from __future__ import annotations
import uuid
from app.agents.session18.models import Plan, PlanStep


# ---------------------------------------------------------------------------
# Plan templates — one per teaching scenario
# ---------------------------------------------------------------------------

def make_customer_retention_plan() -> Plan:
    """
    Scenario 1 — Missing prerequisite.

    Goal: Generate customer retention email.
    Plan: fetch_customer_history → detect_churn → draft_email

    Teaching point:
      If fetch_customer_history fails (customer not found), both
      detect_churn and draft_email become unreachable — hard stop or replan.
    """
    return Plan(
        user_query="Generate customer retention email",
        steps=[
            PlanStep(
                step_id="step_1",
                step_type="tool_call",
                description="Fetch the customer's purchase and interaction history.",
                tool_name="fetch_customer_history",
                input={"customer_id": "CUST-404"},
                depends_on=[],
            ),
            PlanStep(
                step_id="step_2",
                step_type="tool_call",
                description="Run churn detection model on the customer history.",
                tool_name="detect_churn",
                input={},
                depends_on=["step_1"],   # ← depends on step_1's output
            ),
            PlanStep(
                step_id="step_3",
                step_type="tool_call",
                description="Draft a personalised retention email using churn analysis.",
                tool_name="draft_email",
                input={},
                depends_on=["step_2"],   # ← depends on step_2's output
            ),
        ],
    )


def make_document_summary_plan() -> Plan:
    """
    Scenario 2 — Transient failure only.

    Goal: Summarise policy document.
    Plan: load_pdf → extract_text → summarize

    Teaching point:
      load_pdf fails with a timeout on first attempt, but it's transient —
      retry it, don't replan the whole strategy.
    """
    return Plan(
        user_query="Summarize policy document",
        steps=[
            PlanStep(
                step_id="step_1",
                step_type="tool_call",
                description="Load the PDF file from the document store.",
                tool_name="load_pdf",
                input={"document_id": "policy_2024.pdf"},
                depends_on=[],
            ),
            PlanStep(
                step_id="step_2",
                step_type="tool_call",
                description="Extract raw text content from the loaded PDF.",
                tool_name="extract_text",
                input={},
                depends_on=["step_1"],
            ),
            PlanStep(
                step_id="step_3",
                step_type="tool_call",
                description="Summarise the extracted text into key points.",
                tool_name="summarize",
                input={},
                depends_on=["step_2"],
            ),
        ],
    )


def make_competitor_pricing_plan() -> Plan:
    """
    Scenario 3 — Strategy failure.

    Goal: Build competitor pricing report.
    Plan: search_websites → scrape_prices → summarize_report

    Teaching point:
      scrape_prices returns inconsistent / incomplete data repeatedly —
      the strategy of scraping is broken, require branch or full replan.
    """
    return Plan(
        user_query="Build competitor pricing report",
        steps=[
            PlanStep(
                step_id="step_1",
                step_type="tool_call",
                description="Search for competitor websites that list product prices.",
                tool_name="search_websites",
                input={"query": "competitor laptop pricing 2024"},
                depends_on=[],
            ),
            PlanStep(
                step_id="step_2",
                step_type="tool_call",
                description="Scrape price data from the discovered competitor pages.",
                tool_name="scrape_prices",
                input={},
                depends_on=["step_1"],
            ),
            PlanStep(
                step_id="step_3",
                step_type="tool_call",
                description="Summarise scraped prices into a structured pricing report.",
                tool_name="summarize_report",
                input={},
                depends_on=["step_2"],
            ),
        ],
    )


def make_appointment_booking_plan() -> Plan:
    """
    Scenario 4 — Infinite replan trap.

    Goal: Book appointment.
    Plan: check_calendar → choose_slot → confirm_booking

    Teaching point:
      check_calendar is unavailable repeatedly.  The replan engine keeps
      trying variations but they all fail the same way.  The loop guard
      detects that the plan hash hasn't changed and forces a stop.
    """
    return Plan(
        user_query="Book appointment",
        steps=[
            PlanStep(
                step_id="step_1",
                step_type="tool_call",
                description="Check the calendar service for available appointment slots.",
                tool_name="check_calendar",
                input={"user_id": "user_007"},
                depends_on=[],
            ),
            PlanStep(
                step_id="step_2",
                step_type="tool_call",
                description="Choose the best available slot from the calendar results.",
                tool_name="choose_slot",
                input={},
                depends_on=["step_1"],
            ),
            PlanStep(
                step_id="step_3",
                step_type="tool_call",
                description="Confirm the chosen slot and create the booking.",
                tool_name="confirm_booking",
                input={},
                depends_on=["step_2"],
            ),
        ],
    )


# ---------------------------------------------------------------------------
# Public factory — picks the right plan given a scenario key
# ---------------------------------------------------------------------------

PLAN_FACTORIES = {
    "customer_missing":  make_customer_retention_plan,
    "transient_timeout": make_document_summary_plan,
    "strategy_failure":  make_competitor_pricing_plan,
    "replan_loop":       make_appointment_booking_plan,
}


def build_plan(scenario_key: str) -> Plan:
    """
    Build and return a Plan for the given scenario key.

    Args:
        scenario_key: One of the keys in PLAN_FACTORIES.

    Returns:
        A fresh Plan instance with the appropriate steps.

    Raises:
        ValueError if the key is not recognised.
    """
    if scenario_key not in PLAN_FACTORIES:
        valid = ", ".join(PLAN_FACTORIES.keys())
        raise ValueError(
            f"Unknown scenario '{scenario_key}'. Valid options: {valid}"
        )
    return PLAN_FACTORIES[scenario_key]()


# ---------------------------------------------------------------------------
# Print helper — classroom-friendly plan display
# ---------------------------------------------------------------------------

def print_plan(plan: Plan, label: str = "PLAN") -> None:
    """Print a Plan in a clear, instructor-friendly format."""
    width = 70
    print("\n" + "=" * width)
    print(f"  [{label}] {plan.user_query}")
    print("=" * width)
    for i, step in enumerate(plan.steps, 1):
        deps = f"  (depends on: {step.depends_on})" if step.depends_on else ""
        print(f"  {step.step_id}: {step.description}")
        print(f"    tool: {step.tool_name}{deps}")
    print("=" * width)
