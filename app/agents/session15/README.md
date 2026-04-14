# Session 15: Multi-Agent Systems & Task Decomposition

## What This Session Teaches

Session 15 takes the single reliable agent from Session 14 and shows how to
**decompose it into a coordinated multi-agent system** with clear role separation.

The core mental model:

```
User Query
    │
    ▼
┌───────────┐    Plan     ┌────────────┐  ExecutionResult  ┌─────────────┐
│  Planner  │ ──────────▶ │  Executor  │ ─────────────────▶ │  Validator  │
└───────────┘             └────────────┘                    └─────────────┘
                                                                    │
                                                         ValidationResult
                                                                    │
                                                                    ▼
                                                          ┌──────────────────┐
                                                          │   Orchestrator   │
                                                          │  (coordinates    │
                                                          │   everything)    │
                                                          └──────────────────┘
                                                                    │
                                                                    ▼
                                                             FinalResponse
```

---

## Architecture Overview

| Agent | Role | What it does NOT do |
|-------|------|----------------------|
| **PlannerAgent** | Decomposes user query into ordered `PlanStep` list | Call tools, validate results |
| **ExecutorAgent** | Dispatches one `PlanStep` to one tool, returns `ExecutionResult` | Plan, validate, retry |
| **ValidatorAgent** | Validates one `ExecutionResult`, returns `ValidationResult` | Call tools, plan, route |
| **Orchestrator** | Coordinates Planner→Executor→Validator; manages dependencies; builds `FinalResponse` | Plan, execute, validate directly |

---

## File Structure

```
app/agents/session15/
├── __init__.py        Package docstring
├── models.py          PlanStep, Plan, ExecutionResult, ValidationResult, FinalResponse
├── planner.py         PlannerAgent — deterministic rule-based decomposition
├── executor.py        ExecutorAgent — tool dispatch registry
├── validator.py       ValidatorAgent — per-tool deterministic validation rules
├── orchestrator.py    Orchestrator — coordinates all agents, logs [PLAN]/[EXECUTE]/[VALIDATE]/[FINAL]
├── playground.py      CLI runner — classroom demos + ad-hoc queries
└── README.md          This file
```

Reuses from Session 14 (no modifications needed):
- `app/agents/session14/tools.py` — `get_policy_info`, `check_leave_eligibility`, `draft_leave_email`

---

## How Each Agent Differs

### PlannerAgent (`planner.py`)
- Receives a **natural language query**
- Produces a **`Plan`** — a list of `PlanStep` objects with explicit dependencies
- Does NOT call any LLM or any tool
- Rule-based for clarity; a comment shows where to swap in an LLM planner later

### ExecutorAgent (`executor.py`)
- Receives **one `PlanStep`** at a time
- Calls the matching tool from a registry dict (not an if/elif chain)
- Returns a structured **`ExecutionResult`** — success or failure, never raises
- Resolves "placeholder" inputs for conditional steps using prior step outputs
- Guards against drafting an email when the employee is ineligible

### ValidatorAgent (`validator.py`)
- Receives one **`ExecutionResult`**
- Applies deterministic, per-tool checks (required fields, error flags)
- Returns a **`ValidationResult`** — approved/rejected + retry hint
- Intentionally NOT an LLM call — demonstrates that agents can be rule-based

### Orchestrator (`orchestrator.py`)
- Owns the **full control flow**: plan → execute → validate → repeat
- Checks dependencies before each step
- Retries once on transient failures (if validator says `should_retry=True`)
- Stops cleanly if an employee is ineligible (this is a valid outcome, not an error)
- Prints `[PLAN]`, `[EXECUTE]`, `[VALIDATE]`, `[FINAL]` at every stage

---

## How to Run

### Full demo (4 curated classroom scenarios)
```bash
python -m app.agents.session15.playground
# or
python -m app.agents.session15.playground --demo
```

### Ad-hoc query
```bash
python -m app.agents.session15.playground --query "What is the sick leave policy?"

python -m app.agents.session15.playground --query "Can EMP-1004 take 5 days of annual leave?"

python -m app.agents.session15.playground --query "Check whether EMP-1002 can take 3 days of annual leave and draft an email to the manager if eligible."
```

### Demo scenarios included
| # | Scenario | What it shows |
|---|----------|---------------|
| 1 | Policy-only query | Single-step plan, simplest multi-agent flow |
| 2 | Eligibility check (eligible) | Single-step with a boolean decision in output |
| 3 | Eligibility + email draft | Two-step plan with dependency, flagship demo |
| 4 | Ineligible employee, clean stop | Orchestrator stops cleanly — success=True, email NOT drafted |

---

## Why Is This Multi-Agent Architecture?

A common question: "Isn't this just one Python module calling functions in order?"

No. What makes it multi-agent:

1. **Role separation** — each agent has a single, bounded responsibility
2. **Typed contracts** — agents exchange `Plan`, `ExecutionResult`, `ValidationResult` objects, not raw strings or dicts
3. **Independent agents** — each agent can be tested, replaced, or scaled independently
4. **Structured handoffs** — the Orchestrator explicitly transfers control and typed data between agents at each boundary
5. **Extensibility** — adding a new agent (e.g., a SummarizationAgent) requires one new file and one new line in the Orchestrator; nothing else changes

The fact that it runs in one process is an implementation detail, not an architectural one.
In production, each agent could be a separate service, container, or API call —
the typed boundaries are identical.

---

## What Is Intentionally Simplified

| Simplification | Production equivalent |
|----------------|----------------------|
| Rule-based Planner | LLM-based planner with JSON output validation |
| Deterministic Validator | Hybrid rule-based + LLM semantic validation |
| Single-process execution | Agents as separate microservices or async tasks |
| No memory between runs | Shared memory store, vector DB, or message bus |
| Tools are mock Python functions | Real API calls, database queries, external services |
| One retry max | Configurable retry policies with backoff |

These simplifications are intentional — they keep the **architecture visible**
without burying it under infrastructure complexity.

---

## Session Progression

```
Session 13 → Minimal ReAct loop (single agent, free-text parsing)
Session 14 → Reliable agent (structured JSON, validation, retry, observability)
Session 15 → Multi-agent system (Planner + Executor + Validator + Orchestrator)
```
