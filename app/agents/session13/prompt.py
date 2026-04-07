"""
agents/session13/prompt.py
---------------------------
Session 13: Prompt Builder

Builds the full agent prompt for each LLM call.

The prompt consists of three sections:
  1. System block  — role, tools, strict output format rules
  2. Scratchpad    — the accumulated Thought/Action/Observation history
  3. User goal     — the original task the agent is solving

Teaching note:
  The prompt is rebuilt from scratch on every iteration.
  This is the simplest, most transparent approach.
  In production you'd manage tokens carefully — but for teaching,
  explicit is better than clever.
"""

from app.agents.session13.tools import TOOL_DESCRIPTIONS


# ---------------------------------------------------------------------------
# System prompt template
# ---------------------------------------------------------------------------

# This is the "instruction manual" we give the LLM at the start of every call.
# Explicit constraints reduce noisy loops and keep classroom demos clean.

_SYSTEM_TEMPLATE = """\
You are a helpful Leave and Policy Assistant for Acme Corp employees.
Your job is to answer questions or complete tasks using the tools provided below.

{tools}

==============================
OUTPUT FORMAT — STRICT RULES
==============================

You MUST respond in EXACTLY one of these two formats:

FORMAT A — When you need to call a tool:
  Thought: <your step-by-step reasoning>
  Action: <exact tool name — must be one of the tools listed above>
  Action Input: {{"key": "value"}}

FORMAT B — When you have a complete answer:
  Final Answer: <your full, clear response to the user>

CRITICAL CONSTRAINTS:
- Use the MINIMUM number of tool calls necessary. If you already have enough information, give a Final Answer immediately.
- Only use tool names EXACTLY as listed above. Do not invent or abbreviate tool names.
- Action Input must be valid JSON. Use double quotes for strings.
- Never mix Format A and Format B in the same response.
- Never include any text before "Thought:" or before "Final Answer:".
- Once the goal is fully resolved, return Final Answer immediately — do not call more tools.
- Do not repeat a tool call you have already made with the same inputs.
"""


# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------

def build_prompt(goal: str, scratchpad: str) -> str:
    """
    Builds the full prompt for a single agent LLM call.

    Args:
        goal:       The original user request (unchanged across iterations).
        scratchpad: String accumulation of all prior Thought/Action/Observation turns.

    Returns:
        A single string prompt ready to send to the LLM.

    Teaching note:
        We concatenate everything into one string because the existing
        GroqProvider.generate() takes a single prompt string (no separate
        system/user message structure). In production you'd use the messages
        API with explicit system/user roles.
    """
    system = _SYSTEM_TEMPLATE.format(tools=TOOL_DESCRIPTIONS)

    # Build the full prompt as one readable string
    prompt_parts = [
        system,
        "==============================",
        "TASK",
        "==============================",
        f"Goal: {goal}",
    ]

    if scratchpad.strip():
        prompt_parts += [
            "",
            "==============================",
            "WORK SO FAR (do not repeat these steps)",
            "==============================",
            scratchpad.strip(),
        ]

    prompt_parts += [
        "",
        "Now continue. Respond in exactly one of the two formats above.",
    ]

    return "\n".join(prompt_parts)
