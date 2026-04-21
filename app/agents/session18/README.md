# Session 18 — Plan Validity, Failure Propagation & Replanning Systems

## What Changed from Session 17

Session 17 introduced **step-level control**: after every step, the system could
retry, skip, or stop based on the step evaluation score.

Session 18 introduces **plan-level intelligence**: the system now also asks
*"Is the plan itself still valid?"* — a different and higher-level question.

| | Session 17 | Session 18 |
|---|---|---|
| Control levels | 1 (step) | 3 (system / plan / step) |
| After step failure | retry / skip / stop | also: local_replan / branch_replan / full_replan |
| Memory | per-step retries and evals | + replan count, replan history, plan hashes |
| Loop prevention | none needed | plan hash comparison (loop guard) |
| Execution loop | execute → trace → eval → control | + eval plan → decide → replan if needed |

The central insight:
> **A failed step ≠ an invalid plan. A successful step ≠ a valid plan.**

---

## New Execution Loop

```
Plan → Execute → Trace → Evaluate Step → Update Memory
     → Evaluate Plan → Decide (3-level) → Replan if needed → Continue
```

## Package Structure

```
app/agents/session18/
    __init__.py         Package docs
    models.py           New typed dataclasses (PlanEvaluation, PlanState, PlanRevision, ReplanDecision)
    planner.py          Standalone planner with 4 scenario plan templates
    executor.py         Executor with injectable tool registry (scenario-aware)
    evaluator.py        Extended step evaluator (adds score=0.5 for strategy signals)
    memory.py           Extended ExecutionMemory with plan-level state + loop detection
    plan_evaluator.py   PlanEvaluator — 4 deterministic rules for plan validity
    control.py          3-level control hierarchy with proper decision precedence
    replan_engine.py    ReplanEngine — 3 replan types (local / branch / full)
    orchestrator.py     Main orchestrator with the 8-step loop
    scenarios.py        4 deterministic teaching scenarios with mock tools
    playground.py       CLI runner
```

---

## The Role of PlanEvaluator

`PlanEvaluator.evaluate()` is called after every step.  It answers:
*"Given what just happened — is the remaining plan still achievable?"*

It uses **4 deterministic rules** (no LLM):

| Rule | Condition | Result |
|---|---|---|
| 1 | Critical step failed AND downstream steps depend on it | `dependency_broken=True`, `replan_scope="full"` |
| 2 | Same step retried more than `MAX_RETRY_THRESHOLD` times | `repeated_failure_pattern=True`, `replan_scope="branch"` |
| 3 | Step returned `complete=False` (incomplete strategy output) | `strategy_failed=True`, `replan_scope="branch"` |
| 4 | Soft failure (empty output, within retry budget) | `requires_replan=False` — let step-level retry handle it |

---

## The Role of ReplanEngine

`ReplanEngine` makes **deterministic plan revisions** when the control layer
decides a replan is needed.

Three revision types:

1. **Local repair** — swap one step near the failure with an alternative
   - Least disruptive; preserves all other steps
   - Example: replace `fetch_customer_history` with `fetch_from_archive`

2. **Branch repair** — replace the failing step and *everything after it*
   - Used when the whole remaining strategy is wrong
   - Example: replace static scraper + report with API + formatter

3. **Full regeneration** — discard entire plan, rebuild from goal
   - Most drastic; used when strategy has fundamentally failed across the board
   - Example: booking goal fails → try backup calendar service

The engine uses a **fallback catalogue** (hardcoded dict) keyed by scenario + repair type.
No LLM is called — every replan decision is directly readable in the source.

---

## How Loop Safety Works

After every replan, the orchestrator:

1. Generates the new plan via `ReplanEngine`
2. Calls `memory.is_plan_loop(new_plan)` — computes an MD5 hash of the plan
   structure (step_id + tool_name ordered list) and compares it to
   `memory._last_plan_hash` (stored from the previous plan)
3. If the hashes match → the replan produced the same plan → **stop immediately**

This prevents:
- Infinite replan cycles where the engine keeps generating the same steps
- Runaway costs in a production system

Additional guards:
- `MAX_TOTAL_REPLANS = 3` — hard cap on replan events per run
- `MAX_RETRIES_PER_STEP = 1` — per-step retry budget

---

## How to Run the Scenarios

```bash
# Individual scenarios
python3 -m app.agents.session18.playground --scenario customer_missing
python3 -m app.agents.session18.playground --scenario transient_timeout
python3 -m app.agents.session18.playground --scenario strategy_failure
python3 -m app.agents.session18.playground --scenario replan_loop

# Run all four in sequence
python3 -m app.agents.session18.playground
```

---

## Scenario Summary

| Scenario | Goal | Key Failure | Expected Outcome |
|---|---|---|---|
| `customer_missing` | Generate retention email | Customer not in CRM | Full replan → still fails → but shows replan logic |
| `transient_timeout` | Summarise document | PDF loader times out once | Retry only (no replan) → SUCCESS |
| `strategy_failure` | Competitor pricing report | Scraping always incomplete | Branch replan → API fallback → SUCCESS |
| `replan_loop` | Book appointment | Calendar always down | Full replan × 2 → loop guard → FAILED cleanly |

---

## Architectural Decisions

### 1. `replan_scope` drives action priority in `control.py`
Rather than checking flags in isolation, the control layer checks `replan_scope`
first (`"full"` > `"branch"` > `"local"`). This prevents a `dependency_broken`
flag from silently routing a full-scope replan as a local patch.

### 2. `goal_still_reachable=True` for most failure cases
Even critical step failures set `goal_still_reachable=True` so the control layer
gets one chance at replanning before giving up. The STOP emerges from the loop
guard or the replan limit — not from the PlanEvaluator pre-empting recovery.

### 3. Score=0.5 is a new evaluator band
Session 16/17 only used 0.0 / 0.2 / 1.0. Session 18 adds 0.5 for outputs
with `complete=False`. This lets the evaluator signal "tool ran but strategy
is broken" without conflating it with "tool crashed" or "tool timed out".

### 4. `_reindex_steps` preserves dependency chains
After replanning, step IDs are renumbered sequentially AND `depends_on`
references are translated to the new IDs. This allows the orchestrator to
correctly detect blocked steps in replanned plans.

### 5. Tool registry is injected, not hardcoded
`executor.TOOL_REGISTRY` starts empty and is populated by the Orchestrator
before each run. This makes every scenario self-contained without module-level
side effects.

### 6. Deterministic everywhere
No LLM calls. No randomness. Every scenario produces identical output on
every run. This is intentional for classroom use — students can pause on any
line and predict what happens next.
