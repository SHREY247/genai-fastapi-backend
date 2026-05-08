# Session 25 — Architecture Recommender

> **Session 24 proved that agentic systems work. Session 25 asks: "Which of these layers do you actually need?"**

---

## Why This Session Exists

Most AI projects fail not because the model was wrong, but because the **architecture was wrong**.

Before writing any code, an AI solution architect must answer:
- Does this system need **private knowledge** or **public knowledge**?
- Does it need to **take actions** or just **generate text**?
- Does it need **multi-step coordination** or a **single pipeline**?
- Are there **strict business rules** that must be exact?
- What is the **risk level** — can the system act autonomously?

**Session 25 converts these questions into deterministic decision logic.**

---

## What Changed from Previous Sessions

| Previous Sessions | Session 25 |
|---|---|
| Built RAG pipelines (Session 7) | Defines WHEN to use RAG |
| Built agents with tools (Session 13) | Defines WHEN to use agents/tools |
| Built stateful workflows (Session 21) | Defines WHEN to add memory |
| Built graph runtimes (Session 22) | Defines WHEN to use coordination |
| Built multi-agent systems (Session 23) | Defines WHEN agents are overkill |
| Built evaluation (Session 24) | Defines WHEN evaluation is critical |

**Session 25 steps back from implementation to ask: "Which of these layers do you actually need?"**

---

## Core Framework

> **"Choose the architecture before choosing the model."**

| Architecture Layer | What It Provides | When to Use |
|---|---|---|
| **RAG** | Knowledge | Private data, latest info, citations |
| **Fine-tuning** | Behavior | Consistent style, format, domain adaptation |
| **Tools** | Action | API calls, database writes, external systems |
| **Agents** | Coordination | Multi-step workflows, routing, recovery |
| **Memory** | Continuity | User preferences, conversation history |
| **Evaluation** | Proof | Correctness, reliability, safety metrics |
| **HITL** | Safety | Human oversight for high-risk decisions |
| **Deterministic Code** | Business Rules | Exact calculations, strict policies |

---

## Architecture Decision Logic

### How Decisions Are Made

Each use case is described by **feature flags** (boolean needs + risk levels). Each architecture layer has a **deterministic rule** that checks those flags:

```
UseCase.needs_private_knowledge = True  →  RAG recommended
UseCase.has_strict_business_rules = True  →  Deterministic Code recommended
UseCase.risk_level == "high"  →  HITL + Evaluation recommended
```

### Common Mistakes the System Warns About

| Mistake | Warning |
|---|---|
| Fine-tuning for changing knowledge | "Use RAG for changing knowledge, not fine-tuning" |
| External actions without safety rails | "Actions need validation, logging, and rollback" |
| Business rules in model judgment | "Strict rules should be deterministic code" |
| Agents without tools | "Confirm whether real external actions are needed" |
| Citations without RAG | "Citations usually imply retrieval architecture" |

---

## File-by-File Walkthrough

**Recommended teaching order:**

### 1. `models.py` — The Input/Output Schema

- `UseCase` dataclass: 13 feature flags + risk/criticality levels
- `ArchitectureRecommendation` dataclass: recommended, not_recommended, reasoning, warnings
- Every flag maps to one architecture layer — requirements drive decisions

### 2. `decision_rules.py` — One Rule Per Layer

- 8 functions, one per architecture layer
- Each returns `tuple[bool, str]` — decision + educational reason
- Positive AND negative reasons are clear and teachable
- Same function signature for all rules — clean, consistent pattern

### 3. `architecture_recommender.py` — The Engine

- `ARCHITECTURE_RULES` registry maps layer names to rule functions
- `recommend_architecture()` runs all rules, collects results
- `_add_architecture_warnings()` catches common architectural mistakes
- Fully typed: `Callable[[UseCase], tuple[bool, str]]`

### 4. `use_cases.py` — 7 Teaching Examples

- Each use case designed to teach a specific architecture pattern
- Range from minimal (FAQ Bot) to maximal (Shopping Assistant)
- Interactive: have students predict before running

### 5. `demo_architecture_decisions.py` — Runnable Demo

- Formatted terminal output with emojis
- Shows recommended/not recommended/reasoning/warnings/JSON for each case
- Summary table at the end

---

## How to Run

From the project root:

```bash
python -m app.agents.session25.demo_architecture_decisions
```

No API keys required. No network calls. All logic is deterministic.

---

## Expected Output

### Use Case: HR Policy Assistant
```
  ✅ Recommended Architecture Layers:
      • RAG
      • Evaluation

  📖 Reasoning:
      ✅ RAG: RAG is recommended because the use case requires: private knowledge access, source-grounded citations.
      ✅ Evaluation: Evaluation is recommended because: citation accuracy must be verified; risk level is medium.
```

### Use Case: Refund Automation Agent
```
  ✅ Recommended Architecture Layers:
      • RAG
      • Tools
      • Agents
      • Deterministic Code
      • HITL
      • Evaluation

  ⚠️  Warnings:
      ⚠️  Strict business rules should be enforced with deterministic code, not model judgment.
```

### Summary Table
```
  Use Case                                 Recommended Layers
  ---------------------------------------- ------------------------------
  HR Policy Assistant                      RAG, Evaluation
  Brand Tone Email Generator               Fine-tuning
  Refund Automation Agent                  RAG, Tools, Agents, Deterministic Code, HITL, Evaluation
  Structured Support Triage                Fine-tuning, Deterministic Code, Evaluation
  AnyCompany Fashion Shopping Assistant    RAG, Fine-tuning, Tools, Agents, Memory, HITL, Evaluation
  Invoice Total Calculator                 Deterministic Code, HITL, Evaluation
  Simple FAQ Bot                           (minimal)
```

---

## Teaching Notes

### Fine-tuning is not a replacement for RAG
Fine-tuning changes model **behavior** (style, format, tone). It does not give the model **new knowledge**. If the system needs private or changing data, use RAG. Fine-tuning + RAG can complement each other.

### Agents are not needed for every AI feature
An agent adds coordination overhead. If the task is a single prompt → response, a simple pipeline is better. Only add agents when you need multi-step workflows, routing, or recovery. The Simple FAQ Bot proves this.

### Deterministic code should enforce strict business rules
Tax calculations, refund eligibility, compliance checks — these must produce exact, repeatable results. Never delegate strict business logic to a model. The Invoice Total Calculator is the canonical example.

### Evaluation proves behavior before release
If the system takes actions, produces citations, or handles high-risk requests, you need evaluation to **prove** it works correctly. "It seems fine" is not evidence. Session 24 built this layer.

### HITL is required for high-risk workflows
When real money, legal consequences, or safety are involved, a human must be in the loop. The system should surface decisions for review, not act autonomously.

### Not every system needs AI
The Simple FAQ Bot recommends zero architecture layers. This is intentional. Sometimes a static lookup table, a regex, or a simple database query is the right answer. The best AI architecture decision is sometimes "don't use AI."

---

## What Is Intentionally NOT Covered

| Topic | Why Not Here |
|---|---|
| LLM API calls | This is decision logic, not model integration |
| Model training | Fine-tuning is discussed as an architecture choice, not implemented |
| LangGraph / LangChain | Framework choice comes after architecture decisions |
| Deployment / Docker | Infrastructure is a separate concern |
| Prompt engineering | Prompts are implementation details within a chosen architecture |
| Cost analysis | Production concern, not teaching scope |

---

## Session Progression

| Session | Focus |
|---|---|
| Sessions 7–12 | RAG foundations and retrieval engineering |
| Sessions 13–20 | Step-level and plan-level agent intelligence |
| Session 21 | Stateful agent workflows |
| Session 22 | Graph runtime engineering (LangGraph) |
| Session 23 | Multi-agent orchestration |
| Session 24 | Production reliability (traces, evals, replay) |
| **Session 25** | **Architecture decision framework** |

**Sessions 7–24 taught you how to build each layer. Session 25 teaches you when to use them.**
