"""
agents/session20/__init__.py
-----------------------------
Session 20: Evaluation & Trace Debugging

This package extends Session 19 by adding a post-execution analysis layer.

Session 19 flow:
  Generate → Filter → Evaluate → Select → Execute

Session 20 flow:
  Generate → Filter → Evaluate → Select → Execute → EVALUATE DECISION → DEBUG TRACE
                                                      ^^^^^^^^^^^^^^^^   ^^^^^^^^^^^
                                                      Was the decision   Where did
                                                      actually good?     it go wrong?

Key additions over Session 19:
  - EvaluationResult  : scored verdict on the decision + execution quality
  - TraceDebugReport  : root-cause analysis from trace data
  - EvaluationEngine  : scores decision quality, constraint adherence, execution
  - TraceDebugger     : detects failure patterns and recommends fixes
"""
