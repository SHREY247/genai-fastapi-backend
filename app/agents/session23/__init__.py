"""
Session 23: Controlled Multi-Agent Orchestration

Session 22 built the graph runtime. Session 23 upgrades to multi-agent.

Multi-agent does NOT mean multiple chatbots randomly talking.
Multi-agent means specialized responsibilities coordinated through
shared state, graph control, and bounded worker roles.

This session teaches:
- Supervisor-worker pattern (coordinator + specialist agents)
- Shared state as the contract between agents
- Deterministic routing with conditional edges
- Human review for high-risk workflows
- Structured worker outputs for audit and inspection
- Agent ecosystem market awareness (LangGraph, CrewAI, AutoGen, ADK, MCP, A2A)

Business scenario: Customer support workflow with specialist agent nodes.
LangGraph is the implementation vehicle; architecture discipline is the concept.
"""
