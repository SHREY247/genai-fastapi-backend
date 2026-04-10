"""
agents/session14/prompt.py
---------------------------
Session 14: Prompt Builder — Structured JSON Output Edition

KEY UPGRADE from Session 13:
  Session 13 used free-text output format (Thought: / Action: / Action Input:)
  Session 14 instructs the LLM to return a strict JSON object on every turn.

Why?
  Free-text parsing is fragile:
    - LLMs add extra newlines, commentary, markdown fences
    - Substring matching ("Action:" somewhere in the text) breaks easily
    - You end up writing increasingly hacky parsers

  JSON parsing is deterministic:
    - json.loads() either works or it doesn't
    - Fields are explicitly named
    - Validation can check types, required keys, allowed values

Teaching note:
  The prompt does the heavy lifting here. We don't rely on
  response_format or function-calling APIs — just a very clear
  instruction. This keeps the lesson provider-agnostic.
"""

from app.agents.session14.tools import TOOL_DESCRIPTIONS, TOOL_REGISTRY


# ---------------------------------------------------------------------------
# System prompt template
# ---------------------------------------------------------------------------

_SYSTEM_TEMPLATE = """\
You are a helpful Leave and Policy Assistant for Acme Corp employees.
Your job is to answer questions or complete tasks using the tools provided below.

{tools}

==============================
OUTPUT FORMAT — STRICT JSON
==============================

You MUST respond with a single JSON object on every turn. No markdown fences,
no commentary before or after the JSON. Just the raw JSON object.

There are exactly two valid response shapes:

SHAPE A — When you need to call a tool:
{{
  "type": "action",
  "thought": "<one sentence explaining your reasoning>",
  "tool": "<exact tool name from the list above>",
  "input": {{<arguments as key-value pairs>}}
}}

SHAPE B — When you have a complete answer for the user:
{{
  "type": "final",
  "thought": "<one sentence explaining why you are done>",
  "answer": "<your full, clear response to the user>"
}}

CRITICAL CONSTRAINTS:
- Respond with ONLY the JSON object. No other text.
- "type" must be exactly "action" or "final".
- "tool" must be one of: {tool_names}
- "input" must be a JSON object with the correct argument keys for the chosen tool.
- Use the MINIMUM number of tool calls necessary.
- If you already have enough information, use type "final" immediately.
- Do NOT invent or abbreviate tool names.
- Do NOT repeat a tool call you have already made with the same inputs.
- Keep "thought" to one concise sentence.
"""


# ---------------------------------------------------------------------------
# Correction prompt — sent after a validation failure
# ---------------------------------------------------------------------------

CORRECTION_TEMPLATE = """\
Your previous response could not be parsed or failed validation.

Error: {error}

You MUST respond with a single valid JSON object matching one of these shapes:

Action: {{"type": "action", "thought": "...", "tool": "<tool_name>", "input": {{...}}}}
Final:  {{"type": "final", "thought": "...", "answer": "..."}}

Valid tool names: {tool_names}
Respond with ONLY the JSON object. No markdown, no commentary.
"""


# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------

def build_prompt(goal: str, scratchpad: str) -> str:
    """
    Builds the full prompt for a single agent LLM call.

    Args:
        goal:       The original user request (unchanged across iterations).
        scratchpad: JSON-formatted accumulation of prior steps and observations.

    Returns:
        A single string prompt ready to send to the LLM.
    """
    tool_names = ", ".join(f'"{name}"' for name in TOOL_REGISTRY.keys())
    system = _SYSTEM_TEMPLATE.format(
        tools=TOOL_DESCRIPTIONS,
        tool_names=tool_names,
    )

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
        "Now continue. Respond with ONLY a single JSON object.",
    ]

    return "\n".join(prompt_parts)


def build_correction_prompt(error_message: str) -> str:
    """
    Builds a short correction prompt after a parse/validation failure.

    This is appended to the scratchpad so the LLM sees its mistake
    and can self-correct on the next turn.
    """
    tool_names = ", ".join(f'"{name}"' for name in TOOL_REGISTRY.keys())
    return CORRECTION_TEMPLATE.format(
        error=error_message,
        tool_names=tool_names,
    )
