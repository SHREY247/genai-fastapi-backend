"""
agents/session18/scenarios.py
------------------------------
Session 18: Deterministic Teaching Scenarios

This file defines the mock tool behaviours for each teaching scenario.
The executor calls tools through a registry — we simply swap or patch
entries in that registry per scenario.

Teaching note:
  Real tools in production would call APIs, databases, or ML models.
  Here, every "tool" is a tiny Python function that returns a predictable
  result based on how many times it has been called.

  This makes the demo:
    - Fully deterministic   (same run, same output every time)
    - Completely inspectable (students can read the function body)
    - No network dependencies

Scenario overview:
  1. customer_missing  — fetch_customer_history fails immediately (not found)
  2. transient_timeout — load_pdf fails once then succeeds (flaky)
  3. strategy_failure  — scrape_prices returns bad data every time
  4. replan_loop       — check_calendar always fails, loop guard triggers stop

Each scenario exports:
  - TOOL_REGISTRY         : dict[tool_name → callable]
  - SCENARIO_DESCRIPTION  : str for display
  - EXPECTED_OUTCOME      : str for the classroom
"""

from __future__ import annotations
from typing import Any


# ===========================================================================
# Scenario 1 — Missing prerequisite (customer not found)
# ===========================================================================

def _fetch_customer_history_missing(**kwargs) -> dict:
    """
    Simulates a CRM lookup where the customer does not exist.
    Returns an error immediately — no retry will fix this.
    """
    customer_id = kwargs.get("customer_id", "UNKNOWN")
    # Returning an 'error' key causes the executor to mark success=False.
    return {"error": f"Customer '{customer_id}' not found in CRM database."}


def _detect_churn_blocked(**kwargs) -> dict:
    """
    Churn detection that requires customer history data.
    Since step_1 (fetch_customer_history) failed, step_2 will be blocked
    by dependency checks in the orchestrator and never actually called.
    """
    return {"churn_risk": "high", "score": 0.87}


def _draft_email_generic(**kwargs) -> dict:
    """Generic email drafter — also blocked by upstream failure."""
    return {"email": "Dear Customer, we miss you..."}


SCENARIO_1_TOOLS = {
    "fetch_customer_history": _fetch_customer_history_missing,
    "detect_churn":           _detect_churn_blocked,
    "draft_email":            _draft_email_generic,
}

SCENARIO_1_DESCRIPTION = (
    "Customer ID CUST-404 does not exist in the CRM. "
    "fetch_customer_history returns an error immediately."
)

SCENARIO_1_EXPECTED = (
    "Plan invalidates after step_1 (critical failure, downstream depends on it). "
    "System stops — goal is unreachable without customer data."
)


# ===========================================================================
# Scenario 2 — Transient timeout (retry, not replan)
# ===========================================================================

_load_pdf_call_count = 0   # Module-level counter; reset before each run


def _load_pdf_flaky(**kwargs) -> dict:
    """
    Simulates a PDF loader that times out exactly once.
    First call → {} (soft failure, triggers retry)
    Second call → valid output (success)

    Teaching point: a transient failure should trigger RETRY, not REPLAN.
    """
    global _load_pdf_call_count
    _load_pdf_call_count += 1
    if _load_pdf_call_count == 1:
        # Timeout — return empty dict (soft failure in the evaluator)
        return {}
    # Success on the second attempt
    return {"pages": 42, "raw_text_preview": "Section 1: Introduction to policy..."}


def _extract_text_ok(**kwargs) -> dict:
    return {"text": "Full policy text extracted. 8,400 words total."}


def _summarize_ok(**kwargs) -> dict:
    return {
        "summary": (
            "Policy covers annual leave (20 days), sick leave (10 days), "
            "and parental leave (26 weeks)."
        )
    }


SCENARIO_2_TOOLS = {
    "load_pdf":     _load_pdf_flaky,
    "extract_text": _extract_text_ok,
    "summarize":    _summarize_ok,
}

SCENARIO_2_DESCRIPTION = (
    "load_pdf times out on first call (returns {}). "
    "On retry it succeeds. Remaining steps complete normally."
)

SCENARIO_2_EXPECTED = (
    "step_1 fails, triggers retry, succeeds on second attempt. "
    "No replan — transient failure handled by step-level retry."
)


# ===========================================================================
# Scenario 3 — Strategy failure (scraping returns garbage)
# ===========================================================================

_scrape_call_count = 0


def _search_websites_ok(**kwargs) -> dict:
    return {
        "urls": [
            "https://comp-a.example.com/prices",
            "https://comp-b.example.com/laptops",
        ]
    }


def _scrape_prices_garbage(**kwargs) -> dict:
    """
    Scraper returns incomplete/inconsistent data every single time.
    This is a STRATEGY failure — retrying won't help because the
    approach itself is broken (sites may use JS rendering, etc.).

    Returns an incomplete dict that will score 1.0 (non-empty) but
    the PlanEvaluator checks the 'complete' flag and flags strategy failure.
    """
    global _scrape_call_count
    _scrape_call_count += 1
    return {
        "status": "incomplete",
        "prices": [],           # Always empty — scraping is broken
        "error_hint": "JavaScript-rendered pages; static scraper cannot read them.",
        "complete": False,      # ← PlanEvaluator watches this flag
    }


def _summarize_report_ok(**kwargs) -> dict:
    return {"report": "Competitor pricing summary: data not available."}


def _call_pricing_api_ok(**kwargs) -> dict:
    """Fallback: API-based pricing data (used after branch replan)."""
    return {
        "prices": [
            {"vendor": "CompA", "laptop_15in": 999},
            {"vendor": "CompB", "laptop_15in": 1149},
        ],
        "source": "PricingAPI v2",
        "complete": True,
    }


def _format_api_report_ok(**kwargs) -> dict:
    """Format the API data into a report (step after branch replan)."""
    return {
        "report": (
            "Competitor Pricing Report (API source): "
            "CompA $999, CompB $1,149 for 15-inch laptops."
        ),
        "generated_at": "2024-04-21",
    }


SCENARIO_3_TOOLS = {
    "search_websites":   _search_websites_ok,
    "scrape_prices":     _scrape_prices_garbage,
    "summarize_report":  _summarize_report_ok,
    # Fallback tools registered so replanned steps can succeed
    "call_pricing_api":  _call_pricing_api_ok,
    "format_api_report": _format_api_report_ok,
}

SCENARIO_3_DESCRIPTION = (
    "search_websites succeeds. scrape_prices returns incomplete=False data "
    "(JS-rendered pages). The strategy of static scraping is broken."
)

SCENARIO_3_EXPECTED = (
    "step_2 returns incomplete output. PlanEvaluator detects strategy_failed. "
    "Control triggers branch_replan, replacing step_2 onward with API-based fallback."
)


# ===========================================================================
# Scenario 4 — Infinite replan trap (loop guard → stop)
# ===========================================================================

def _check_calendar_unavailable(**kwargs) -> dict:
    """
    Calendar service is always unavailable — returns an error every time.
    No matter how many times we replan, this service keeps failing.

    Teaching point: the loop guard detects that replanned plan has the
    same structure as the previous plan, and forces a stop.
    """
    return {"error": "Calendar service unavailable. Retry later."}


def _choose_slot_blocked(**kwargs) -> dict:
    """Blocked by upstream failure — never actually called."""
    return {"slot": "2024-04-25 10:00"}


def _confirm_booking_blocked(**kwargs) -> dict:
    """Blocked by upstream failures — never actually called."""
    return {"confirmation": "CONF-12345", "status": "confirmed"}


def _check_calendar_backup_unavailable(**kwargs) -> dict:
    """
    Backup calendar service — also unavailable.
    """
    return {"error": "Backup calendar service also unavailable."}


def _manual_fallback_also_fails(**kwargs) -> dict:
    """
    Even the manual fallback is unavailable in this scenario.
    When the full replan produces a plan with 'manual_fallback',
    that tool also fails — causing a second full replan.
    The second full replan produces the SAME plan (same hash),
    which the loop guard detects, forcing a stop.
    """
    return {"error": "Manual fallback service also unavailable. System cannot recover."}


SCENARIO_4_TOOLS = {
    "check_calendar":        _check_calendar_unavailable,
    "choose_slot":           _choose_slot_blocked,
    "confirm_booking":       _confirm_booking_blocked,
    # Fallback tools — also broken, to demonstrate the loop guard
    "check_calendar_backup": _check_calendar_backup_unavailable,
    "manual_fallback":       _manual_fallback_also_fails,
}

SCENARIO_4_DESCRIPTION = (
    "check_calendar returns an error every attempt. "
    "Replan engine keeps rebuilding a similar plan. "
    "Loop guard detects repeated plan hash and forces stop."
)

SCENARIO_4_EXPECTED = (
    "step_1 fails. Replan triggered. New plan hash matches old hash "
    "after 2 replans → loop detected → system stops cleanly."
)


# ===========================================================================
# Scenario registry — maps CLI key → scenario data bundle
# ===========================================================================

def reset_counters() -> None:
    """Reset all module-level call counters before a fresh scenario run."""
    global _load_pdf_call_count, _scrape_call_count
    _load_pdf_call_count = 0
    _scrape_call_count = 0


SCENARIOS: dict[str, dict] = {
    "customer_missing": {
        "tools":       SCENARIO_1_TOOLS,
        "description": SCENARIO_1_DESCRIPTION,
        "expected":    SCENARIO_1_EXPECTED,
        "plan_key":    "customer_missing",
        "label":       "Scenario 1 — Missing Prerequisite (Customer Not Found)",
    },
    "transient_timeout": {
        "tools":       SCENARIO_2_TOOLS,
        "description": SCENARIO_2_DESCRIPTION,
        "expected":    SCENARIO_2_EXPECTED,
        "plan_key":    "transient_timeout",
        "label":       "Scenario 2 — Transient Failure (Retry, Not Replan)",
    },
    "strategy_failure": {
        "tools":       SCENARIO_3_TOOLS,
        "description": SCENARIO_3_DESCRIPTION,
        "expected":    SCENARIO_3_EXPECTED,
        "plan_key":    "strategy_failure",
        "label":       "Scenario 3 — Strategy Failure (Branch Replan)",
    },
    "replan_loop": {
        "tools":       SCENARIO_4_TOOLS,
        "description": SCENARIO_4_DESCRIPTION,
        "expected":    SCENARIO_4_EXPECTED,
        "plan_key":    "replan_loop",
        "label":       "Scenario 4 — Infinite Replan Trap (Loop Guard)",
    },
}
