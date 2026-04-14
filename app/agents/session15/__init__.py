"""
agents/session15
----------------
Session 15: Multi-Agent Systems & Task Decomposition

Architectural upgrade from Session 14:
  Session 14 → one reliable agent with structured outputs + retry logic
  Session 15 → coordinated system of specialised agents with clear role separation

Architecture:
  PlannerAgent   → breaks user query into ordered PlanStep list
  ExecutorAgent  → dispatches individual steps to tools, returns ExecutionResult
  ValidatorAgent → validates each ExecutionResult, returns ValidationResult
  Orchestrator   → coordinates the full flow, builds FinalResponse

Domain: Leave / Policy Assistant (Acme Corp) — same as Sessions 13 and 14.
"""
