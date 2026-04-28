# Session 21: Stateful Agent Workflows — Memory, Human-in-the-Loop, and Production Control

## What This Session Teaches

This session bridges the gap between **reactive agents** (which process a single request and return) and **production agent systems** (which manage evolving state, enforce policies, and involve humans when appropriate).

You will learn:

| Concept | What It Means |
|---------|---------------|
| **State** | The current, mutable snapshot of where a workflow is right now |
| **Trace** | An append-only log of every step the workflow has taken |
| **Memory** | Persisted knowledge that outlives a single workflow run |
| **Human-in-the-Loop** | A gate that pauses the workflow for human review when risk is high |
| **Risk-Based Autonomy** | The system decides *how much* autonomy it should take based on risk |
| **Policy-Grounded Actions** | Decisions cite retrieved policy text, never invented rules |
| **Workflow Metrics** | Quantitative measures of tool accuracy, completion, human intervention, and efficiency |

## Use Case: Customer Support Resolution Workflow

```
Customer message
  → classify issue
  → determine priority
  → attach policy
  → enrich with business data (order + customer lookup)
  → decide resolution
  → apply risk guard
  → human approval gate (if needed)
  → draft response
  → create ticket / log
  → compute workflow metrics
```

## How to Run

```bash
python -m app.agents.session21.demo
```

No external APIs, no LLM calls, no API keys required. Everything is deterministic.

## File Structure

```
app/agents/session21/
├── __init__.py        # Package docstring
├── models.py          # All data models (SupportCase, TraceEvent, etc.)
├── memory.py          # Short-term & long-term memory stores
├── policy_store.py    # Mock policy retrieval (simulates RAG)
├── tools.py           # Deterministic mock tools (order, customer, ticket)
├── workflow.py        # The complete workflow engine (9 steps)
├── metrics.py         # Workflow-level metrics
├── demo.py            # Runnable demo with 5 scenarios
└── README.md          # This file
```

## Key Concepts in Depth

### State vs Trace vs Memory

- **State** (`SupportCase`): Mutable. Represents "where we are right now." Every workflow step reads and writes to it.
- **Trace** (`list[TraceEvent]`): Append-only. Represents "how we got here." Used for debugging and audit.
- **Memory**: Persists beyond the workflow.
  - **Short-term** (`ShortTermMemory`): Session-scoped cache. Discarded when the session ends.
  - **Long-term** (`LongTermMemory`): Cross-session knowledge. Customer preferences, past resolutions.

### Human-in-the-Loop

The `human_approval_gate` is a **synchronous gate**, not a suggestion:
- If risk is **low** → workflow auto-completes
- If risk is **high** → workflow **pauses** (`status = waiting_for_human`)
- The caller must explicitly pass `approve=True` or `approve=False` to resume

### Risk-Based Autonomy

The system adapts its level of autonomy:
- **Low risk**: Delivery updates → fully automated
- **Medium risk**: High-value items → automated with extra logging
- **High risk**: Large refunds, VIP threats → human must approve

### Workflow Metrics

| Metric | Formula | What It Tells You |
|--------|---------|-------------------|
| Tool Selection Accuracy | Jaccard(expected, used) | Did the agent use the right tools? |
| Task Completion | 1.0 if terminal state | Did the workflow finish? |
| Human Intervention | 1.0 if approval needed | How often do humans need to step in? |
| Step Efficiency | expected_steps / actual_steps | Was the workflow bloated? |

## Demo Scenarios

| Case | Issue | Risk | Human Approval | Outcome |
|------|-------|------|----------------|---------|
| A | Delivery delay | Low | Not required | Auto-completed |
| B | Damaged item ($2,499) | Medium | Not required | Evidence requested, completed |
| C1 | VIP threat ($5,899) | High | Pending (None) | Paused for human |
| C2 | VIP threat ($5,899) | High | Approved | Completed |
| C3 | VIP threat ($5,899) | High | Rejected | Rejected |

## What Comes Next: LangGraph (Session 22)

This session builds everything with **plain Python functions and data structures**. This is intentional — you need to understand the *concepts* before adopting a framework.

In the next session, we'll rebuild this workflow using **LangGraph**, which gives you:
- Visual graph-based workflow definition
- Built-in state management with typed state schemas
- Native support for human-in-the-loop (interrupts + resume)
- Conditional edges and branching
- Persistence and checkpointing out of the box
- Production-ready deployment with LangGraph Platform

The concepts from this session map directly to LangGraph primitives:

| Session 21 (Plain Python) | Session 22 (LangGraph) |
|---------------------------|------------------------|
| `SupportCase` dataclass | `TypedDict` state schema |
| Function pipeline | Graph nodes + edges |
| `if/else` branching | Conditional edges |
| `human_approval_gate()` | `interrupt()` + `Command(resume=...)` |
| `ShortTermMemory` dict | `MemorySaver` checkpointer |
| `add_trace()` | Built-in state history |
| `run_support_workflow()` | `graph.invoke()` / `graph.stream()` |

By building it manually first, you'll appreciate *why* LangGraph exists and *what problems* it solves.
