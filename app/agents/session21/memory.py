"""
Session 21 — Memory
====================
Demonstrates the difference between short-term and long-term memory.

Key teaching points:
    Short-term memory  = session / workflow scoped.
        Lives only for the duration of a workflow run (or a user session).
        Used to cache intermediate state so steps can share data.

    Long-term memory   = persists across workflows.
        Stores reusable knowledge: customer preferences, past resolutions,
        interaction history.  In production this would be a database;
        here we use a simple dict.

    Why both?
        Short-term keeps the current workflow fast and coherent.
        Long-term lets the system learn from past interactions and
        personalize future ones.
"""

from __future__ import annotations

from typing import Any, Optional

from app.agents.session21.models import SupportCase


# ---------------------------------------------------------------------------
# Short-Term Memory — current workflow / session state cache
# ---------------------------------------------------------------------------

class ShortTermMemory:
    """
    In-memory cache for active workflow state.

    Think of this as "working memory" — it holds whatever the
    current workflow needs, and is discarded when the workflow ends.

    In production you might use Redis with a TTL.
    """

    def __init__(self) -> None:
        # case_id -> SupportCase snapshot
        self._store: dict[str, SupportCase] = {}

    def save_case_state(self, case: SupportCase) -> None:
        """Persist current case state into short-term memory."""
        self._store[case.case_id] = case

    def get_case_state(self, case_id: str) -> Optional[SupportCase]:
        """Retrieve case state; returns None if not found."""
        return self._store.get(case_id)

    def clear(self) -> None:
        """Wipe all short-term memory (end of session)."""
        self._store.clear()

    def list_active_cases(self) -> list[str]:
        """Return IDs of all cases currently in memory."""
        return list(self._store.keys())


# ---------------------------------------------------------------------------
# Long-Term Memory — reusable customer knowledge that outlives a workflow
# ---------------------------------------------------------------------------

class LongTermMemory:
    """
    Persistent store for cross-workflow knowledge.

    Stores customer preferences, past resolution outcomes, and
    interaction history so future workflows can personalize.

    In production this would be a database table.
    """

    def __init__(self) -> None:
        # customer_id -> dict of preferences / history
        self._store: dict[str, dict[str, Any]] = {}

        # Pre-seed with some historical data for demo purposes
        self._store["CUST-001"] = {
            "preferred_resolution": "replacement",
            "communication_preference": "email",
            "satisfaction_trend": "stable",
            "total_interactions": 3,
            "last_issue": "delivery_delay",
        }
        self._store["CUST-002"] = {
            "preferred_resolution": "refund",
            "communication_preference": "phone",
            "satisfaction_trend": "declining",
            "total_interactions": 7,
            "last_issue": "damaged_item",
        }
        self._store["CUST-003"] = {
            "preferred_resolution": "refund",
            "communication_preference": "email",
            "satisfaction_trend": "volatile",
            "total_interactions": 15,
            "last_issue": "refund_request",
        }

    def save_customer_memory(self, customer_id: str, data: dict[str, Any]) -> None:
        """
        Upsert customer memory.  Merges new data with existing record.
        """
        if customer_id in self._store:
            self._store[customer_id].update(data)
        else:
            self._store[customer_id] = data

    def get_customer_memory(self, customer_id: str) -> Optional[dict[str, Any]]:
        """Retrieve long-term memory for a customer."""
        return self._store.get(customer_id)

    def record_interaction(self, customer_id: str, issue_type: str, outcome: str) -> None:
        """
        Append an interaction record after a workflow completes.
        This is how long-term memory *grows* over time.
        """
        memory = self._store.get(customer_id, {})
        memory["last_issue"] = issue_type
        memory["last_outcome"] = outcome
        memory["total_interactions"] = memory.get("total_interactions", 0) + 1
        self._store[customer_id] = memory
