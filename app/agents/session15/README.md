# Session 15: Multi-Agent Systems & Task Decomposition

> **Course:** Applied GenAI Engineering
> **Branch:** `session15-multi-agent-systems`
> **Run all commands from the repo root** (`genai-fastapi-backend/`)

---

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
├── executor.py        ExecutorAgent — tool dispatch via registry dict
├── validator.py       ValidatorAgent — per-tool deterministic validation rules
├── orchestrator.py    Orchestrator — coordinates all agents; prints [PLAN]/[EXECUTE]/[VALIDATE]/[FINAL]
├── playground.py      CLI runner — 4 classroom demos + ad-hoc --query mode
└── README.md          This file
```

Reuses from Session 14 (no modifications):
- `app/agents/session14/tools.py` — `get_policy_info`, `check_leave_eligibility`, `draft_leave_email`

---

## Employee Reference Data

| ID | Name | Manager | Leave Taken | Cap | Remaining |
|----|------|---------|-------------|-----|-----------|
| EMP-1001 | Alice Sharma | Sarah Chen | 15 days | 18 | 3 days |
| EMP-1002 | Bob Meyers | Sarah Chen | 5 days | 18 | 13 days |
| EMP-1003 | Priya Nair | James Wright | 18 days | 18 | 0 days (**at cap**) |
| EMP-1004 | Carlos Mendez | James Wright | 0 days | 18 | 18 days |

---

## All Commands (Verified ✅)

### Prerequisites

```bash
# Make sure you are on the right branch
git checkout session15-multi-agent-systems

# Confirm you are in the repo root
pwd
# Expected: /path/to/genai-fastapi-backend
```

---

### 1. Full Classroom Demo (4 curated scenarios)

Runs all 4 demo scenarios in sequence. Best for live classroom walkthrough.

```bash
python3 -m app.agents.session15.playground
```

**Also works with `--demo` flag (identical behaviour):**

```bash
python3 -m app.agents.session15.playground --demo
```

**What to watch for:**
- `[PLAN]` — the Planner's decomposition of the query into steps
- `[EXECUTE]` — which tool the Executor called and what it returned
- `[VALIDATE]` — the Validator's verdict on each result
- `[FINAL]` — the assembled FinalResponse

---

### 2. Policy Queries (single-step plan)

#### Annual leave policy
```bash
python3 -m app.agents.session15.playground --query "What is the annual leave policy at Acme Corp?"
```

**Expected output:**
```
[PLAN] 1 step → get_policy_info
[EXECUTE] success=True
[VALIDATE] approved=True — Policy info for 'annual_leave' is valid and contains all required fields.
[FINAL] success=True | plan_summary: get_policy_info
```

---

#### Sick leave policy
```bash
python3 -m app.agents.session15.playground --query "What is the sick leave policy?"
```

**Expected output:**
```
[PLAN] 1 step → get_policy_info
[EXECUTE] success=True
[VALIDATE] approved=True — Policy info for 'sick_leave' is valid and contains all required fields.
[FINAL] success=True | plan_summary: get_policy_info

Key Output:
{
    "policy_type": "sick_leave",
    "display_name": "Sick Leave",
    "annual_cap_days": 12,
    "accrual": "Available from Day 1. Does not roll over.",
    ...
}
```

---

#### Maternity leave policy
```bash
python3 -m app.agents.session15.playground --query "What is the maternity leave policy?"
```

**Expected output:**
```
[PLAN] 1 step → get_policy_info
[EXECUTE] success=True
[VALIDATE] approved=True — Policy info for 'maternity_leave' is valid and contains all required fields.
[FINAL] success=True

Key Output:
{
    "policy_type": "maternity_leave",
    "display_name": "Maternity Leave",
    "duration_weeks": 26,
    "paid_weeks": 16,
    "unpaid_weeks": 10,
    ...
}
```

---

#### Paternity leave policy
```bash
python3 -m app.agents.session15.playground --query "What is the paternity leave policy?"
```

**Expected output:**
```
[PLAN] 1 step → get_policy_info
[EXECUTE] success=True
[VALIDATE] approved=True — Policy info for 'paternity_leave' is valid and contains all required fields.
[FINAL] success=True

Key Output:
{
    "policy_type": "paternity_leave",
    "display_name": "Paternity Leave",
    "duration_weeks": 2,
    "paid_weeks": 2,
    ...
}
```

---

### 3. Eligibility Checks (single-step plan)

#### EMP-1001 — eligible (3 days remaining after request)
```bash
python3 -m app.agents.session15.playground --query "Can EMP-1001 take 3 days of annual leave?"
```

**Expected output:**
```
[PLAN] 1 step → check_leave_eligibility
[EXECUTE] success=True
[VALIDATE] approved=True — EMP-1001 is ELIGIBLE to take 3 day(s) of annual leave.
[FINAL] success=True

Key Output:
  Employee  : Alice Sharma (EMP-1001)
  Eligible  : YES ✓
  Days taken: 15 / 18
  Reason    : Request is within the annual leave cap. 0 day(s) will remain.
```

---

#### EMP-1004 — clearly eligible (0 days taken, 13 remaining after request)
```bash
python3 -m app.agents.session15.playground --query "Can EMP-1004 take 5 days of annual leave?"
```

**Expected output:**
```
[PLAN] 1 step → check_leave_eligibility
[EXECUTE] success=True
[VALIDATE] approved=True — EMP-1004 is ELIGIBLE to take 5 day(s) of annual leave.
[FINAL] success=True

Key Output:
  Employee  : Carlos Mendez (EMP-1004)
  Eligible  : YES ✓
  Days taken: 0 / 18
  Reason    : Request is within the annual leave cap. 13 day(s) will remain.
```

---

### 4. Multi-Step: Eligibility + Email Draft (two-step plan with dependency)

This is the **flagship demo** — the query produces a two-step plan.
`step_2` (draft_leave_email) **depends on** `step_1` (check_leave_eligibility).

#### EMP-1002 — eligible → email IS drafted ✅
```bash
python3 -m app.agents.session15.playground --query "Check whether EMP-1002 can take 3 days of annual leave and draft an email to the manager if eligible."
```

**Expected output:**
```
[PLAN] 2 steps
  step_1: [tool_call]             check_leave_eligibility
  step_2: [conditional_tool_call] draft_leave_email  (depends on: ['step_1'])

[EXECUTE] step_1 — check_leave_eligibility
[VALIDATE] approved=True — EMP-1002 is ELIGIBLE to take 3 day(s) of annual leave.

[EXECUTE] step_2 — draft_leave_email
[VALIDATE] approved=True — Email draft is complete. Subject: 'Leave Request: 3 Day(s) — Bob Meyers'

[FINAL] success=True | plan_summary: check_leave_eligibility → draft_leave_email

  POST-RUN SUMMARY
  Status         : ✓ SUCCESS
  Steps executed : 2
    ✓ step_1: check_leave_eligibility
    ✓ step_2: draft_leave_email

  Subject: Leave Request: 3 Day(s) — Bob Meyers

  Body:
    Dear Sarah Chen,
    I am writing to formally request 3 day(s) of annual paid leave.
    Reason: personal reasons
    ...
    Best regards,
    Bob Meyers
```

---

#### EMP-1003 — NOT eligible → email is NOT drafted, clean stop ✅
```bash
python3 -m app.agents.session15.playground --query "Check whether EMP-1003 can take 3 days of annual leave and draft an email to the manager if eligible."
```

**Expected output:**
```
[PLAN] 2 steps
  step_1: [tool_call]             check_leave_eligibility
  step_2: [conditional_tool_call] draft_leave_email  (depends on: ['step_1'])

[EXECUTE] step_1 — check_leave_eligibility
[VALIDATE] approved=True — EMP-1003 is NOT eligible to take 3 day(s). Request exceeds the annual leave cap.

[EXECUTE] step_2 — draft_leave_email
  (skipped: employee not eligible)
[VALIDATE] Conditional step skipped — recording and continuing.

[FINAL] success=True | plan_summary: check_leave_eligibility → draft_leave_email

  POST-RUN SUMMARY
  Status         : ✓ SUCCESS   ← system worked correctly; answer is just "no"
  Steps executed : 2
    ✓ step_1: check_leave_eligibility
    ✗ step_2: draft_leave_email      ← intentionally skipped

Key Output:
  Employee  : Priya Nair (EMP-1003)
  Eligible  : NO ✗
  Days taken: 18 / 18
  Reason    : Request exceeds the annual leave cap. Employee has only 0 day(s) remaining.
```

> **Teaching moment:** `success=True` even though the email was not drafted.
> The system executed correctly. The *answer* is "not eligible."
> That is different from the system *failing*.

---

### Quick Reference — All Commands at a Glance

```bash
# ── Full Demo (classroom) ─────────────────────────────────────────────────
python3 -m app.agents.session15.playground
python3 -m app.agents.session15.playground --demo

# ── Policy Queries ────────────────────────────────────────────────────────
python3 -m app.agents.session15.playground --query "What is the annual leave policy at Acme Corp?"
python3 -m app.agents.session15.playground --query "What is the sick leave policy?"
python3 -m app.agents.session15.playground --query "What is the maternity leave policy?"
python3 -m app.agents.session15.playground --query "What is the paternity leave policy?"

# ── Eligibility Checks ────────────────────────────────────────────────────
python3 -m app.agents.session15.playground --query "Can EMP-1001 take 3 days of annual leave?"
python3 -m app.agents.session15.playground --query "Can EMP-1004 take 5 days of annual leave?"

# ── Multi-Step: Eligibility + Email ──────────────────────────────────────
# Eligible employee → email IS drafted
python3 -m app.agents.session15.playground --query "Check whether EMP-1002 can take 3 days of annual leave and draft an email to the manager if eligible."

# Ineligible employee → email is NOT drafted (clean stop)
python3 -m app.agents.session15.playground --query "Check whether EMP-1003 can take 3 days of annual leave and draft an email to the manager if eligible."
```

---

## How Each Agent Differs

### PlannerAgent (`planner.py`)
- Receives a **natural language query**
- Produces a **`Plan`** — a list of `PlanStep` objects with explicit dependencies
- Does NOT call any LLM or any tool
- Rule-based for clarity; a comment at the bottom shows where to swap in an LLM planner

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
- Intentionally NOT an LLM call — shows that agents can be pure rule-based logic

### Orchestrator (`orchestrator.py`)
- Owns the **full control flow**: plan → execute → validate → repeat
- Checks dependencies before each step
- Retries once on transient failures (if validator says `should_retry=True`)
- Stops cleanly if an employee is ineligible (valid outcome, not an error)
- Prints `[PLAN]`, `[EXECUTE]`, `[VALIDATE]`, `[FINAL]` at every stage

---

## Why Is This Multi-Agent Architecture?

A common question: *"Isn't this just functions calling other functions?"*

No. What makes it multi-agent:

1. **Role separation** — each agent has a single, bounded responsibility
2. **Typed contracts** — agents exchange `Plan`, `ExecutionResult`, `ValidationResult` — not raw strings or dicts
3. **Independent agents** — each can be tested, replaced, or scaled independently
4. **Structured handoffs** — the Orchestrator explicitly transfers control and typed data at each boundary
5. **Extensibility** — adding a new agent (e.g., `SummarizationAgent`) requires one new file and one new line in the Orchestrator

The fact that it runs in one process is an *implementation detail*, not an architectural one.
In production, each agent could be a separate service, container, or API — the typed boundaries are identical.

---

## What Is Intentionally Simplified

| Simplification | Production equivalent |
|----------------|----------------------|
| Rule-based Planner | LLM-based planner with JSON output validation |
| Deterministic Validator | Hybrid rule-based + LLM semantic validation |
| Single-process execution | Agents as separate microservices or async tasks |
| No shared memory between runs | Shared memory store, vector DB, or message bus |
| Tools are mock Python functions | Real API calls, database queries, external services |
| One retry max per step | Configurable retry policies with exponential backoff |

These simplifications are intentional — they keep the **architecture visible**
without burying it under infrastructure complexity.

---

## Session Progression

```
Session 13 → Minimal ReAct loop (single agent, free-text parsing)
Session 14 → Reliable agent (structured JSON, validation, retry, observability)
Session 15 → Multi-agent system (Planner + Executor + Validator + Orchestrator)
```

| | Session 13 | Session 14 | Session 15 |
|---|---|---|---|
| **Agents** | 1 | 1 (upgraded) | 4 (coordinated) |
| **Planning** | Implicit in prompt | Implicit in prompt | Explicit `PlanStep` objects |
| **Validation** | None | JSON schema check per iteration | Dedicated `ValidatorAgent` |
| **Handoff contracts** | Raw text | Result dict | Typed dataclasses |
| **LLM calls** | Every step | Every step | Zero (architecture demo) |
| **Extensibility** | Rewrite agent | Rewrite agent | Add one file + one line |
