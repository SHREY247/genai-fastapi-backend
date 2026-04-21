"""
agents/session18/__init__.py
----------------------------
Session 18: Plan Validity, Failure Propagation & Replanning Systems

This package demonstrates the evolution from step-level control (Session 17)
to plan-level intelligence.

New execution loop:
  Plan → Execute → Trace → Evaluate Step → Update Memory
       → Evaluate Plan → Decide → Replan if needed → Continue

Key additions over Session 17:
  - PlanEvaluator   : determines if the remaining plan is still valid
  - ReplanEngine    : revises the plan deterministically (no LLM)
  - Upgraded control: three-level hierarchy (step / plan / system)
  - Loop guards     : plan hashing prevents infinite replan cycles
"""
