# Session 23 Market Map — Agentic AI Frameworks and Protocols

> **Know the ecosystem. Do not chase frameworks blindly.**
> **Architecture discipline matters more than framework branding.**

---

## Why This Document Exists

Session 23 implements multi-agent orchestration using LangGraph. But LangGraph is not the only option in the ecosystem. Students should understand what exists, what each tool is good for, and — critically — what the **architectural concepts** are beneath the framework branding.

This is a market-awareness document, not a recommendation to adopt everything.

---

## LangGraph

**What it is:** Graph runtime and orchestration framework for controlled, stateful, long-running agent workflows.

**Core idea:** Define nodes (functions), edges (transitions), and state (TypedDict). The graph controls execution. Supports checkpointing, interrupt/resume, conditional routing, and workflow identity.

**When to use:** When you need deterministic control over agent execution order, durable state, and human-in-the-loop patterns.

**What we use it for:** Sessions 22 and 23 — graph runtime and multi-agent orchestration.

---

## CrewAI

**What it is:** Role-based agent crew framework for collaborative task automation.

**Core idea:** Define agents with roles, goals, and backstories. Assign tasks. The crew executes collaboratively.

**When to use:** Quick prototyping of role-based agent teams. Good for task automation where agents have clear personas and collaborate on a shared goal.

**Limitation:** Less fine-grained control over execution order compared to graph-based approaches.

---

## AutoGen

**What it is:** Multi-agent conversation and collaboration framework (originally from Microsoft Research).

**Core idea:** Agents communicate through message passing. Supports human-in-the-loop, code execution, and group chat patterns.

**When to use:** Agent-to-agent problem solving, collaborative code generation, research workflows where agents debate or iterate.

**Limitation:** Conversation-heavy patterns can be harder to debug and audit compared to graph-controlled execution.

---

## Google ADK (Agent Development Kit)

**What it is:** Framework for building, deploying, and orchestrating agents, especially relevant in the Google ecosystem.

**Core idea:** Provides tooling for agent construction, tool integration, and deployment. Designed to work with Google's model and cloud infrastructure.

**When to use:** Building agents within the Google ecosystem (Gemini models, Google Cloud, Vertex AI).

---

## OpenAI Agents SDK

**What it is:** Framework and tooling for building agents around OpenAI models with tools, handoffs, and guardrails.

**Core idea:** Define agents with instructions, tools, and handoff rules. Supports guardrails for input/output validation.

**When to use:** Building agents tightly integrated with OpenAI's model ecosystem.

---

## MCP (Model Context Protocol)

**What it is:** Standard protocol for connecting AI applications and agents to tools, data sources, and context.

**Core idea:** A standard interface for how agents access external capabilities — tools, data sources, and context providers.

**Key point:** MCP connects agents to **tools and data**, not to other agents.

```
MCP = Agent/Application ↔ Tools / Data / Context
```

**When to use:** When an agent needs to access databases, APIs, file systems, or other external resources through a standardized interface.

---

## A2A (Agent-to-Agent Protocol)

**What it is:** Standard protocol for agents communicating with other agents.

**Core idea:** A communication standard so that agents built with different frameworks can discover, negotiate with, and delegate work to each other.

**Key point:** A2A connects agents to **other agents**, not to tools.

```
A2A = Agent ↔ Agent
```

**When to use:** When different agents (potentially built with different frameworks) need to communicate and collaborate.

---

## Critical Distinction: MCP vs A2A

| | MCP | A2A |
|---|---|---|
| **Connects** | Agent ↔ Tools/Data/Context | Agent ↔ Agent |
| **Purpose** | Standard interface for accessing external capabilities | Standard interface for inter-agent communication |
| **Example** | Agent queries a database via standard protocol | Agent delegates subtask to another agent via standard protocol |

**These are complementary, not competing.** An agent system might use MCP to access tools AND A2A to coordinate with other agents.

---

## LangSmith / Observability

**What it is:** Observability and evaluation platform for LLM applications (part of LangChain ecosystem).

**When relevant:** Production monitoring, trace debugging, evaluation of agent behavior over time.

**Session 23 stance:** We build audit trails and worker_outputs for inspection. LangSmith-style observability is a deployment concern for later sessions.

---

## Comparison Table

| Framework / Protocol | Type | Best For |
|---|---|---|
| **LangGraph** | Graph runtime | Controlled, stateful agent orchestration |
| **CrewAI** | Agent crew | Quick role-based task automation |
| **AutoGen** | Multi-agent conversation | Agent-to-agent problem solving |
| **Google ADK** | Agent framework | Google ecosystem agent development |
| **OpenAI Agents SDK** | Agent framework | OpenAI ecosystem agent development |
| **MCP** | Protocol | Agent ↔ Tools/Data connection |
| **A2A** | Protocol | Agent ↔ Agent communication |
| **LangSmith** | Observability | Production monitoring and evaluation |

---

## How to Choose

1. **Start with the architecture, not the framework.** Understand what your agents need to do before picking tools.
2. **Controlled orchestration?** → LangGraph (or similar graph runtimes)
3. **Quick role-based prototyping?** → CrewAI
4. **Agent conversation/debate?** → AutoGen
5. **Need tool access?** → MCP
6. **Need inter-agent communication?** → A2A
7. **Locked into an ecosystem?** → Use that ecosystem's SDK (Google ADK, OpenAI Agents SDK)
8. **Production monitoring?** → LangSmith or equivalent observability platform

**The concepts transfer across frameworks. The architecture discipline is what you keep.**
