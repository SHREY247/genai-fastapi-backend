"""
Session 22: Graph Runtime Engineering with LangGraph

Session 21 designed the workflow model. Session 22 builds the runtime model.

This session teaches how to convert a manually orchestrated workflow into a
graph runtime with:
- Shared state (TypedDict with reducers)
- Nodes (pure functions that accept and return state)
- Edges (explicit transitions + conditional routing)
- Checkpointing (MemorySaver for durable execution state)
- Interrupt and resume (runtime pause, not just asking a human)
- Workflow identity (thread_id for execution tracking)
- Execution inspection (state snapshots at any point)

Business scenario: Customer support workflow for refund / billing / complaint cases.

LangGraph is the implementation vehicle; graph runtime engineering is the concept.
"""
