"""
agents/session17/control.py
--------------------------
Session 17: Control Decision Object

Defines the typed decision object returned by the control policy.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Literal

ActionType = Literal["retry", "skip", "stop", "replan", "continue"]

@dataclass
class ControlDecision:
    """
    The decision made by the control policy.
    
    Attributes:
        action: What the Orchestrator should do next.
                Must be "retry" | "skip" | "stop" | "replan" | "continue".
        reason: Human-readable explanation.
    """
    action: ActionType
    reason: str
