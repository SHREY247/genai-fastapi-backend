"""
app/agents/session17
---------------------
Session 17: Control Layer — Part 2 (Adaptive Systems)

Closes the execution loop:
  Plan → Execute → Trace → Evaluate → Control → Continue

New in this session:
  memory.py   : ExecutionMemory — tracks retry counts, past evals, failure reasons
  control.py  : ControlDecision — typed decision object (action + reason)
  policy.py   : control_policy() — pure deterministic function, no LLM
  orchestrator: upgraded to act on decisions (retry / skip / stop / continue)

Builds on Session 16 without modifying its source.
Agents (Planner, Executor, Validator) remain stateless.
The Orchestrator owns control + memory.
"""
