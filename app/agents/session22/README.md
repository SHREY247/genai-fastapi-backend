# Session 22 — Graph Runtime Engineering with LangGraph

> **Session 21 designed the workflow model. Session 22 builds the runtime model.**

---

## Why This Session Exists

Session 21 taught you to build stateful workflows with plain Python: dataclasses for state, functions for steps, if/else for routing, and manual trace logging. That's the right way to learn the *concepts*.

But manual orchestration breaks down when you need:
- **Persistent execution** — the workflow should survive process restarts
- **True interrupt/resume** — pause mid-execution, inspect state, inject feedback, continue from the exact point
- **Conditional routing** — declarative, inspectable branching instead of buried if/else chains
- **Execution identity** — each workflow run has a unique thread that can be queried, replayed, or debugged

**LangGraph is the implementation vehicle; graph runtime engineering is the concept.**

The graph is the control plane of the workflow.

---

## What Changed from Session 21

| Session 21 (Plain Python) | Session 22 (LangGraph) |
|---------------------------|------------------------|
| `SupportCase` dataclass | `SupportWorkflowState` TypedDict with reducers |
| Function pipeline (`step1() → step2()`) | Graph nodes + edges (`add_node` / `add_edge`) |
| `if/else` branching in code | Conditional edges (`add_conditional_edges`) |
| `human_approval_gate()` blocks | `interrupt()` + `Command(resume=...)` |
| `ShortTermMemory` dict | `MemorySaver` checkpointer |
| `add_trace()` manual calls | `Annotated[list, operator.add]` reducer |
| `run_support_workflow()` | `graph.invoke()` / `graph.get_state()` |

**Key insight:** The concepts are the same. The runtime is different. Session 21 is a hand-built engine. Session 22 uses a framework-provided engine.

---

## Graph Runtime Concepts

### State = Runtime Contract

State is not just data. It's the contract between all nodes. Every node reads from and writes to the same typed state schema. The state contains everything needed for:
- **Routing** — `risk_level` and `requires_human_review` determine the path
- **Resume** — `human_feedback` is injected when the workflow resumes
- **Audit** — `audit_log` captures every step (append-only via reducer)
- **Debugging** — `current_step` and `status` show where we are

### Nodes = Pure Functions

Each node is a function: `state → partial_update`. Nodes do not modify state in place. They return a dict of the fields they want to update. LangGraph merges the updates.

### Edges = Transitions

Edges define how nodes connect. Unconditional edges are linear transitions. Conditional edges route based on a routing function's return value.

### Checkpointing = Execution Memory

The checkpointer saves state after every node execution. This enables:
- **Interrupt** — pause mid-graph, state is preserved
- **Resume** — continue from the exact point with injected data
- **Inspection** — query the state at any time via `graph.get_state()`

### Interrupt = Runtime Pause

**Interrupt is a runtime pause, not just asking a human.**

When `interrupt()` is called inside a node, LangGraph:
1. Saves the current state to the checkpointer
2. Returns control to the caller with an `__interrupt__` marker
3. The caller inspects the state and decides what to do
4. To resume: `graph.invoke(Command(resume=value), config)`
5. The `interrupt()` call returns the resume value

**Resume should continue the same execution, not restart from zero.**

### Workflow Identity = Thread ID

Each execution is identified by a `thread_id` in the config. This allows:
- Multiple concurrent workflows
- State queries by thread
- Resume of a specific paused workflow

---

## Workflow Diagram

```
START
  │
  ▼
classify_case
  │
  ▼
check_policy
  │
  ▼
assess_risk
  │
  ├─── low risk ──────► draft_response ──► finalize_case ──► END
  │
  └─── high risk ─────► human_review (interrupt)
                              │
                         [resume with feedback]
                              │
                              ▼
                        draft_response ──► finalize_case ──► END
```

---

## File-by-File Walkthrough

**Recommended teaching order:**

### 1. `state.py` — The Runtime Contract

- Defines `SupportWorkflowState` as a `TypedDict`
- Uses `Annotated[list[str], operator.add]` for the audit_log reducer
- Provides `create_initial_state()` helper
- **Teaching point:** State is not just a bag of fields. The reducer pattern (`operator.add`) tells LangGraph how to merge updates. Without it, every node would need to copy and append manually.

### 2. `nodes.py` — Pure Functions

- Five node functions: `classify_case`, `check_policy`, `assess_risk`, `draft_response`, `finalize_case`
- Each returns a partial state update dict
- Deterministic logic — no LLM calls, no API keys needed
- **Teaching point:** Nodes are stateless. They receive state, compute, and return updates. LangGraph handles the merge.

### 3. `graph.py` — The Control Plane

- `build_graph()` — constructs the `StateGraph` with nodes and edges
- `route_by_risk()` — conditional routing function
- `human_review_node()` — uses `interrupt()` for runtime pause
- `compile_graph()` — attaches a `MemorySaver` checkpointer
- **Teaching point:** The graph *is* the orchestration. You declare the topology; the runtime executes it.

### 4. `demo_low_risk.py` — Happy Path

- Runs a billing query through the full graph
- No interrupt, completes automatically
- Shows final state and audit log

### 5. `demo_high_risk_interrupt.py` — Interrupt

- Runs a legal complaint through the graph
- Graph pauses at `human_review`
- Shows the interrupt payload and preserved state
- State shows `status: waiting_for_human` and `interrupted_at: human_review`
- **Teaching point:** The graph is paused, not crashed. State is in the checkpoint.

### 6. `demo_resume.py` — Full Cycle (in one process)

- Starts a high-risk case → interrupts
- Injects human feedback via `Command(resume=...)`
- Graph resumes → `draft_response` → `finalize_case` → END
- Shows continuous audit log across the interrupt boundary
- **Note:** This demo runs the full interrupt → resume pattern in a single process using the same in-memory graph/checkpointer. It does NOT continue from the paused state in `demo_high_risk_interrupt.py` (MemorySaver is in-memory; separate scripts cannot share state).
- **Teaching point:** Resume continues the same execution. The audit log proves it. In production with a durable checkpointer (PostgreSQL/Redis), the interrupt and resume could happen in different processes.

---

## How to Run

From the project root:

```bash
# Low-risk case — full execution, no interrupt
python -m app.agents.session22.demo_low_risk

# High-risk case — interrupt at human review
python -m app.agents.session22.demo_high_risk_interrupt

# Full interrupt → resume cycle
python -m app.agents.session22.demo_resume
```

### Prerequisites

```bash
pip install langgraph
```

No API keys required. All logic is deterministic.

---

## Expected Outputs

### Low-Risk Demo
```
classify_case → category: billing/refund
check_policy  → billing policy retrieved
assess_risk   → risk: low, human_review_required: False
draft_response → response drafted (low risk)
finalize_case  → case completed
✅ No interrupt — completed automatically
```

### High-Risk Interrupt Demo
```
classify_case → category: escalation/legal
check_policy  → legal policy retrieved
assess_risk   → risk: high, human_review_required: True
⏸️  WORKFLOW PAUSED at human_review
   State preserved in checkpoint
   No draft_response yet
   No final_response yet
```

### Resume Demo
```
Phase 1: Runs to interrupt
Phase 2: Human provides feedback
Phase 3: Resume → draft_response → finalize_case → END
✅ Final response incorporates human feedback
📜 Audit log is continuous (6+ entries, no gaps)
```

---

## Common Mistakes

| Mistake | Why It's Wrong | What to Do |
|---------|---------------|------------|
| Treating interrupt as an error | Interrupt is a designed pause point | Check for `__interrupt__` in the result |
| Restarting instead of resuming | Loses all prior state and audit trail | Use `Command(resume=value)` with the same `thread_id` |
| Modifying state in-place in nodes | LangGraph expects partial update dicts | Return `{'field': new_value}` instead |
| Forgetting the checkpointer | No checkpoint = no interrupt/resume | Always pass a checkpointer to `compile()` |
| Using `operator.add` on non-lists | The reducer expects list + list | Return `{'audit_log': ['entry']}` (list), not `'entry'` (string) |

---

## What Is Intentionally NOT Covered

These topics belong to later sessions:

| Topic | Why Not Here |
|-------|-------------|
| Multi-agent orchestration | Session 22 is single-workflow graph fundamentals |
| CrewAI, AutoGen, ADK | Framework comparison comes later |
| MCP, A2A protocols | Inter-agent communication is a separate concern |
| FastAPI integration | Deployment layer is separate from runtime |
| LangSmith / observability | Session 22 focuses on the runtime, not monitoring |
| Durable checkpointers (Postgres) | MemorySaver is sufficient for learning the pattern |
| Streaming / async execution | Adds complexity without new concepts |
| Sub-graphs / graph nesting | Advanced pattern, not foundational |

---

## Key Takeaways

1. **State is the runtime contract** — not just data, but the interface between all nodes
2. **Nodes are pure functions** — state in, partial update out
3. **The graph is the control plane** — declare topology, runtime executes
4. **Interrupt is a runtime pause** — state preserved, execution resumable
5. **Resume continues, not restarts** — same thread, same audit trail
6. **Checkpointing enables everything** — without it, interrupt/resume is impossible
7. **LangGraph is the vehicle, not the concept** — the concepts transfer to any graph runtime
