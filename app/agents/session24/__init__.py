"""
Session 24: Production-Grade Agentic Systems

Session 23 built controlled multi-agent orchestration.
Session 24 makes it inspectable and testable.

This session does NOT build a new agent workflow.
It adds a production reliability layer over the existing
Session 23 multi-agent graph:

- Tracing: structured step-level traces with state diffs
- Evaluation: deterministic trajectory checks (not LLM-as-judge)
- Replay: reproduce and compare runs for regression detection
- Architecture checklist: what production agentic systems need

Key teaching lines:
    "Logs tell you what happened. Traces show how the system moved."
    "Agentic evaluation checks the path, not only the final response."
    "Do not use LLM-as-judge for things deterministic code can verify."
"""
