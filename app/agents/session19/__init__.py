"""
agents/session19/__init__.py
-----------------------------
Session 19: Decision Layer — Strategy Generation, Evaluation & Selection

This package extends Session 18 by inserting a DECISION LAYER before execution.

Session 18 flow:
  Plan → Execute → Trace → Evaluate → Control → Replan

Session 19 flow:
  Plan → Generate Strategies → Evaluate → Select → Execute
       → Trace → Evaluate → Control → Replan

Key additions over Session 18:
  - Strategy          : a named approach with steps, cost, latency, risk
  - DecisionTrace     : full record of the strategy selection process
  - StrategyGenerator : produces 2–3 candidate strategies for a goal
  - StrategyEvaluator : scores each strategy on cost, latency, risk
  - StrategySelector  : picks the best strategy by score
  - DecisionEngine    : orchestrates the full decide pipeline
"""
