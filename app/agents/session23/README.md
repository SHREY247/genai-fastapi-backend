# Session 23 — Controlled Multi-Agent Orchestration

> **Multi-agent does not mean multiple chatbots randomly talking.**
> **Multi-agent is a decomposition strategy.**
> **Split by responsibility, not by personality.**

---

## Why This Session Exists

Session 22 taught graph runtime fundamentals: state, nodes, edges, checkpointing, interrupt/resume. That's the engine.

Session 23 upgrades the engine to support **controlled multi-agent orchestration**: a supervisor coordinates work, specialist worker agents perform bounded responsibilities, and shared state acts as the contract between them.

**The graph controls execution. The supervisor coordinates work. Workers perform bounded tasks.**

---

## What Changed from Session 22

| Session 22 (Graph Runtime) | Session 23 (Multi-Agent) |
|---|---|
| Generic nodes: `classify_case`, `check_policy`, `assess_risk` | Specialist agents: `supervisor_agent`, `retrieval_agent`, `policy_agent`, `risk_evaluator_agent` |
| Flat state fields | `worker_outputs` dict with structured output per agent |
| No coordinator | `supervisor_agent` classifies + plans required workers |
| Single-purpose nodes | Agents with bounded responsibilities and structured outputs |
| No retrieval step | `retrieval_agent` fetches context from knowledge base |
| Same interrupt pattern | Same interrupt pattern (consistency) |

**Key insight:** The runtime pattern is the same. The *architecture* is different. Session 22 is a workflow. Session 23 is a multi-agent system built on the same runtime.

---

## Why Multi-Agent Systems Exist

Single-agent workflows become hard to maintain when:
- **Responsibilities blur** — one node does classification, policy, and risk
- **Debugging is hard** — you can't tell which part of the logic failed
- **Reuse is impossible** — the policy logic is tangled with the routing logic
- **Scaling requires specialization** — different concerns need different expertise

Multi-agent decomposition solves this by giving each concern its own agent with bounded responsibility.

---

## Bad vs Good Multi-Agent Design

### ❌ Bad: "Personality-based" agents
- "Create a friendly agent, an analytical agent, and a creative agent"
- Agents chat back and forth with no structure
- No clear ownership of decisions
- No audit trail

### ✅ Good: "Responsibility-based" agents
- Supervisor plans required work
- Retrieval agent fetches context
- Policy agent applies constraints
- Risk evaluator assesses danger level
- Response agent drafts within constraints
- Each writes structured output to shared state
- Graph controls execution order

**Shared state is the contract between agents.**

---

## Supervisor-Worker Pattern

```
Supervisor                Workers
    │                        │
    ├── classify ────────►  retrieval_agent
    ├── plan workers ────►  policy_agent
    ├── identify risk ───►  risk_evaluator_agent
    │                       response_agent
    │                       human_review_node (if needed)
    │
    └── Does NOT execute work. Only coordinates.
```

The supervisor:
- Inspects the customer message
- Classifies the category
- Plans which workers are needed
- Identifies risk indicators

The workers:
- Each performs one bounded task
- Reads from shared state
- Writes structured output to `worker_outputs`
- Does NOT coordinate with other workers directly

---

## Workflow Diagram

```
START
  │
  ▼
supervisor_agent
  │
  ▼
retrieval_agent
  │
  ▼
policy_agent
  │
  ▼
risk_evaluator_agent
  │
  ├─── low risk ──────► response_agent ──► finalizer_node ──► END
  │
  └─── high risk ─────► human_review_node (interrupt)
                              │
                         [resume with feedback]
                              │
                              ▼
                        response_agent ──► finalizer_node ──► END
```

---

## File-by-File Walkthrough

**Recommended teaching order:**

### 1. `state.py` — Shared State as Contract

- `SupportMultiAgentState` TypedDict with supervisor, retrieval, policy, risk, and response fields
- `worker_outputs: dict[str, Any]` — each agent writes structured output under its key
- `audit_log` with append-reducer (same pattern as Session 22)
- `create_initial_state()` helper

### 2. `nodes.py` — Specialist Agent Nodes

All seven agent/node functions in one file for teaching clarity:
- `supervisor_agent` — classify + plan (billing takes priority over legal for category)
- `retrieval_agent` — fetch context from knowledge base
- `policy_agent` — apply business constraints (adds legal-protective constraints when legal wording detected, even for billing cases)
- `risk_evaluator_agent` — assess risk, set routing signals
- `human_review_node` — interrupt for human feedback (uses LangGraph `interrupt()`)
- `response_agent` — draft response within constraints
- `finalizer_node` — seal the case

### 3. `graph.py` — Multi-Agent Graph (wiring only)

- `route_by_risk()` — conditional routing function
- `build_graph()` — constructs StateGraph with agent nodes and edges
- `compile_graph()` — attaches MemorySaver checkpointer
- All node functions are imported from `nodes.py`

### 4. `demo_supervisor_worker.py` — Both Scenarios

- Demo A: Low-risk (billing refund status) — auto-completes
- Demo B: High-risk (duplicate charge + legal threat) — interrupt → resume
- Shows worker_outputs and audit_log for both

### 5. `market_map.md` — Ecosystem Awareness

- LangGraph, CrewAI, AutoGen, Google ADK, OpenAI Agents SDK
- MCP vs A2A distinction
- Comparison table
- How to choose

---

## How to Run

From the project root:

```bash
# Run both low-risk and high-risk demos
python -m app.agents.session23.demo_supervisor_worker
```

No API keys required. All logic is deterministic.

---

## Expected Outputs

### Demo A: Low-Risk
```
supervisor_agent → category: billing_refund, workers: 4
retrieval_agent  → retrieved context for billing_refund
policy_agent     → standard refund policy applied
risk_evaluator   → risk: low, no human review
response_agent   → response drafted
finalizer_node   → case completed
✅ No interrupt — completed automatically
```

### Demo B: High-Risk (Interrupt → Resume)
```
supervisor_agent → category: billing_refund, legal/escalation signals detected, workers: 5
retrieval_agent  → retrieved billing/duplicate-charge context
policy_agent     → duplicate charge verification + no legal fault admission constraints
risk_evaluator   → risk: high, human review required
⏸️  PAUSED at human_review_node
  status: waiting_for_human, interrupted_at: human_review_node
[resume with human feedback]
response_agent   → response drafted with feedback
finalizer_node   → case completed
✅ Audit log continuous across interrupt/resume (8 entries)
```

---

## Common Mistakes

| Mistake | Why It's Wrong | What to Do |
|---|---|---|
| Agents chat with each other directly | Loses graph control and auditability | Agents write to shared state; graph controls order |
| Supervisor does the work | Supervisor should plan, not execute | Separate coordination from execution |
| No structured outputs | Can't inspect what each agent contributed | Write to `worker_outputs[agent_name]` |
| Splitting by personality | "Creative agent" vs "analytical agent" has no architectural meaning | Split by responsibility |
| Skipping policy/risk for low-risk | Inconsistent graph; harder to teach | Run all agents; let risk evaluator decide routing |

---

## Market Map Reference

See [`market_map.md`](market_map.md) for ecosystem awareness:
- LangGraph, CrewAI, AutoGen, Google ADK, OpenAI Agents SDK
- MCP (Agent ↔ Tools) vs A2A (Agent ↔ Agent)
- How to choose

**Framework choice matters less than architecture discipline.**

---

## What Is Intentionally NOT Covered

| Topic | Why Not Here |
|---|---|
| CrewAI, AutoGen, ADK implementation | Mentioned in market_map.md for awareness only |
| MCP server/client | Tool-access protocol, separate concern |
| A2A protocol | Inter-agent protocol, separate concern |
| FastAPI integration | Deployment layer, separate from orchestration |
| LangSmith / observability | Production monitoring, not runtime teaching |
| External LLM / API calls | Session 23 uses deterministic mocks for reliability |
| Streaming / async execution | Adds complexity without new concepts |
| Dynamic agent spawning | Advanced pattern, not foundational |

---

## Key Takeaways

1. **Multi-agent is a decomposition strategy** — not multiple chatbots talking
2. **Split by responsibility, not by personality** — retrieval, policy, risk, response
3. **Supervisor coordinates, workers execute** — clear separation of concerns
4. **Shared state is the contract** — structured `worker_outputs` per agent
5. **Graph controls execution** — agents don't call each other directly
6. **Same runtime, upgraded architecture** — LangGraph from Session 22
7. **Audit everything** — `audit_log` + `worker_outputs` = full inspection
8. **Framework choice matters less than architecture discipline**
