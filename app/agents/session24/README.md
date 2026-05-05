# Session 24 — Production-Grade Agentic Systems

> **Session 23 built controlled multi-agent orchestration. Session 24 makes it inspectable and testable.**

---

## Why This Session Exists

Working once is not production-grade. A production agentic system is reliable when we can:

- **Trace** what happened — step-by-step, not just the final answer
- **Inspect** state changes at every node
- **Evaluate** whether the trajectory was correct
- **Detect** route/risk/HITL failures before users do
- **Replay** or reproduce failures for debugging
- **Prevent regressions** with deterministic test cases

**Session 24 does not build a new agent. It makes the existing Session 23 multi-agent system inspectable and testable.**

---

## What Changed from Session 23

| Session 23 | Session 24 |
|---|---|
| Multi-agent graph runs correctly | We prove it runs correctly with evaluation |
| Audit log records what happened | Traces show how the system moved |
| Worker outputs exist | Worker outputs are evaluated for correctness |
| Interrupt/resume works | Interrupt/resume is verified across test cases |
| One demo shows it working | Evaluation suite checks all scenarios |

---

## Observability: Logs vs Traces vs State Diffs

> **"Logs tell you what happened. Traces show how the system moved."**

| Concept | What It Captures | Example |
|---|---|---|
| **Log** | Events as text | `"supervisor_agent classified as billing_refund"` |
| **Trace** | Structured step records with state changes | Step 1: supervisor_agent, category changed from None → billing_refund |
| **State diff** | What changed between before/after | `{category: {before: None, after: "billing_refund"}}` |
| **Audit log** | Append-only record of agent actions | Full timeline across interrupt/resume |

Logs are necessary but not sufficient. Traces are structured, diffable, and evaluable.

---

## Agentic Evaluation: Trajectory, Not Just Answer Quality

> **"State tells what the system knows. Trace tells how it got there. Evaluation tells whether it was correct."**

Traditional evaluation checks: "Was the final answer correct?"

Agentic evaluation checks the **trajectory**:
- Did the supervisor classify the issue correctly?
- Was the risk level set appropriately?
- Was human review triggered when it should have been?
- Did the graph take the correct route (low_risk vs high_risk)?
- Were policy constraints applied?
- Did the audit log capture the full lifecycle?

**The path matters as much as the destination.**

---

## Deterministic Evals vs LLM-as-Judge

> **"Do not use LLM-as-judge for things deterministic code can verify."**

| Approach | When to Use |
|---|---|
| **Deterministic checks** | Category classification, risk level, route selection, HITL triggering, status codes |
| **LLM-as-judge** | Response quality, tone, helpfulness — subjective qualities that code cannot evaluate |

Session 24 uses deterministic checks exclusively. Every evaluation can be verified by running the code. No API keys, no model calls, no non-determinism.

---

## Failure Taxonomy

| Failure Type | What Went Wrong | How to Detect |
|---|---|---|
| **Classification failure** | Supervisor assigned wrong category | `category_correct` check |
| **Risk assessment failure** | Risk evaluator missed high-risk signals | `risk_level_correct` check |
| **HITL failure** | Human review not triggered when needed (or triggered when not needed) | `human_review_correct` check |
| **Route failure** | Graph took wrong path after risk assessment | `route_correct` check |
| **Completeness failure** | Missing policy, response, or audit entries | `policy_present`, `response_present`, `audit_log_present` checks |
| **Regression** | Same input produces different behavior across runs | Replay comparison |

---

## Replay Concept

> **"Replay requires storing enough information to reproduce the run."**

Session 24's replay is teaching-level: run the same input twice, compare outputs. Production replay would store:

- Full input state
- Checkpoints at every node
- Tool call responses
- External context snapshots
- Complete traces

What Session 24 demonstrates: given deterministic logic, the same input should always produce the same route, risk level, and HITL decision. If it doesn't, something is non-deterministic and must be investigated.

---

## File-by-File Walkthrough

**Recommended teaching order:**

### 1. `trace.py` — Tracing Utilities

- `StepTrace` and `WorkflowTrace` dataclasses
- `summarize_state()` — extract key fields from full state
- `diff_state()` — compare two state snapshots
- `build_trace_from_state()` — construct trace from Session 23 final state
- `print_workflow_trace()` — classroom-friendly step table

### 2. `eval_cases.py` — Evaluation Cases

- `EvalCase` dataclass with expected category, risk, route, HITL behavior
- 4 cases: low-risk refund, high-risk billing+legal, general support, pure legal
- `DEFAULT_HUMAN_FEEDBACK` for high-risk resume

### 3. `evaluator.py` — Deterministic Evaluator

- `EvaluationResult` dataclass with checks, score, failure reasons
- 8 checks: category, risk, HITL, route, status, response, policy, audit log
- Critical check gating: risk, HITL, and status failures cause overall failure
- `print_evaluation_result()` and `print_evaluation_summary()` for clean output

### 4. `replay.py` — Replay / Debugging

- `run_case()` — execute case through Session 23 graph (handles interrupt/resume)
- `replay_case()` — run + evaluate + trace
- `compare_runs()` — diff two run results for regression detection
- `print_comparison()` — formatted comparison output

### 5. `demo_reliability.py` — All Demos Combined

- Demo 1: Trace a low-risk run
- Demo 2: Trace a high-risk run with interrupt/resume
- Demo 3: Run full evaluation suite across all cases
- Demo 4: Replay for regression detection

---

## How to Run

From the project root:

```bash
# Run the full Session 24 reliability demo
python -m app.agents.session24.demo_reliability
```

Verify Session 23 still works:

```bash
python -m app.agents.session23.demo_supervisor_worker
```

No API keys required. All logic is deterministic.

---

## Expected Output

### Demo 1: Low-Risk Trace
```
Step  Node                      Route        Status
1     supervisor_agent          —            executed
2     retrieval_agent           —            executed
3     policy_agent              —            executed
4     risk_evaluator_agent      low_risk     executed
5     response_agent            —            executed
6     finalizer_node            —            executed

✅ low_risk_refund_status — Score: 100% (PASS)
```

### Demo 2: High-Risk Trace
```
Step  Node                      Route        Status
1     supervisor_agent          —            executed
2     retrieval_agent           —            executed
3     policy_agent              —            executed
4     risk_evaluator_agent      high_risk    executed
5     human_review_node         —            interrupted → resumed
6     response_agent            —            executed
7     finalizer_node            —            executed

✅ high_risk_duplicate_charge_legal — Score: 100% (PASS)
```

### Demo 3: Evaluation Summary
```
Case                                   Route        Risk     HITL     Score    Result
low_risk_refund_status                 low_risk     low      False    100%     ✅
high_risk_duplicate_charge_legal       high_risk    high     True     100%     ✅
general_support_low_risk               low_risk     low      False    100%     ✅
legal_complaint_without_billing        high_risk    high     True     100%     ✅
Total: 4/4 passed
```

### Demo 4: Replay
```
✅ Run Comparison: CONSISTENT
  All fields match across both runs.
  Deterministic behavior confirmed.
```

---

## What Is Intentionally NOT Covered

| Topic | Why Not Here |
|---|---|
| LLM-as-judge evaluation | Session 24 uses deterministic checks only |
| LangSmith / external observability | Production concern, not runtime teaching |
| FastAPI endpoints | Deployment layer, separate from reliability |
| Docker / deployment | Infrastructure, not architecture |
| Fine-tuning | Model training, not agent orchestration |
| External LLM/API calls | Session 24 is fully deterministic |
| CrewAI, AutoGen, ADK | Mentioned in Session 23 market map |
| MCP / A2A implementation | Protocol concerns, separate sessions |

### Production API Surface (Reference Only)

A production system might expose:

```
POST /runs              — start a new workflow run
GET  /runs/{id}/trace   — retrieve structured trace
POST /runs/{id}/replay  — replay a specific run
POST /evals/run         — run evaluation suite
GET  /evals/report      — get evaluation report
```

These are not implemented here — they are deployment-layer concerns.

---

## Final Agentic Architecture Checklist

Before shipping an agentic system to production, verify:

| Requirement | Session | Status |
|---|---|---|
| Explicit state (TypedDict, not loose dicts) | 22, 23 | ✅ |
| Bounded tools (each agent has limited scope) | 23 | ✅ |
| Graph/control flow (not free-form agent chat) | 22, 23 | ✅ |
| Deterministic routing where possible | 23 | ✅ |
| Human-in-the-loop at risk boundaries | 22, 23 | ✅ |
| Checkpoint/resume (durable state across interrupts) | 22, 23 | ✅ |
| Traces (structured, not just logs) | **24** | ✅ |
| Evaluation cases (deterministic trajectory checks) | **24** | ✅ |
| Failure handling (taxonomy + detection) | **24** | ✅ |
| Replay/debugging (reproduce and compare runs) | **24** | ✅ |
| API boundary (clean interface for external access) | Future | 🔲 |
| Deployment plan (containerization, scaling) | Future | 🔲 |

**Sessions 21–24 build a complete agentic architecture from stateful workflows to production reliability.**
