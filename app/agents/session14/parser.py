"""
agents/session14/parser.py
---------------------------
Session 14: Structured Output Parser + Validation Layer

KEY UPGRADES from Session 13:
  1. Primary parsing mode is JSON (not string matching)
  2. Explicit validation: required fields, type checking, tool existence
  3. Clear, structured error messages for every failure mode
  4. Fallback text parsing kept only as a last resort

Teaching note:
  Session 13's parser used string operations like partition("Action:").
  That works — until the LLM adds a stray "Action:" in its reasoning,
  or wraps the JSON in markdown fences, or puts commentary after it.

  Session 14 says: "Give me JSON. I'll validate it. If it's wrong,
  I'll tell you exactly what's wrong so you can fix it."

  This is the core teaching message:
    structured outputs + validation = predictable agents
"""

import json
from typing import Any

from app.agents.session14.tools import TOOL_REGISTRY, TOOL_SCHEMAS


# ---------------------------------------------------------------------------
# Parsed step types (just plain dicts — no dataclass overhead)
# ---------------------------------------------------------------------------
# Action step:  {"type": "action", "thought": str, "tool": str, "input": dict}
# Final step:   {"type": "final",  "thought": str, "answer": str}
# Error step:   {"type": "error",  "raw": str, "reason": str}


# ---------------------------------------------------------------------------
# Public parse + validate function
# ---------------------------------------------------------------------------

def parse_and_validate(raw: str) -> dict[str, Any]:
    """
    Parses the raw LLM response string and validates the result.

    This is the single entry point for the agent loop.

    Steps:
      1. Try JSON parse (primary path)
      2. If JSON fails, try legacy text parse (fallback)
      3. Validate the parsed result (fields, types, tool existence)

    Args:
        raw: The unprocessed string returned by the LLM.

    Returns:
        One of:
          {"type": "action", "thought": str, "tool": str, "input": dict}
          {"type": "final",  "thought": str, "answer": str}
          {"type": "error",  "raw": str, "reason": str}
    """
    text = raw.strip()

    # ----- Primary path: JSON parsing -----
    parsed = _try_parse_json_response(text)

    # ----- Fallback: legacy text parsing (Session 13 style) -----
    if parsed is None:
        parsed = _try_parse_text_fallback(text)

    # ----- Nothing worked -----
    if parsed is None:
        return {
            "type": "error",
            "raw": raw,
            "reason": (
                "Response is not valid JSON and does not match the legacy text format.\n"
                'Expected a JSON object with "type": "action" or "type": "final".'
            ),
        }

    # ----- Validate the parsed result -----
    validation_error = _validate(parsed)
    if validation_error:
        return {
            "type": "error",
            "raw": raw,
            "reason": validation_error,
        }

    return parsed


# ---------------------------------------------------------------------------
# JSON parsing
# ---------------------------------------------------------------------------

def _try_parse_json_response(text: str) -> dict | None:
    """
    Attempts to extract and parse a JSON object from the LLM response.

    Handles common LLM quirks:
      - Markdown fences: ```json ... ```
      - Leading/trailing whitespace or commentary
    """
    cleaned = text

    # Strip markdown code fences if present
    if "```" in cleaned:
        # Extract content between first ``` and last ```
        parts = cleaned.split("```")
        if len(parts) >= 3:
            # Content is in parts[1]; strip optional "json" language tag
            inner = parts[1]
            if inner.startswith("json"):
                inner = inner[4:]
            cleaned = inner.strip()

    # Find the outermost { ... } block
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end < start:
        return None

    candidate = cleaned[start: end + 1]
    try:
        result = json.loads(candidate)
        if isinstance(result, dict) and "type" in result:
            # Only accept JSON objects that look like agent step responses.
            # This prevents grabbing inner JSON fragments from legacy text
            # format (e.g. Action Input: {"policy_type": "annual_leave"})
            # and treating them as the full response — which would block
            # the text fallback parser from running.
            return result
        return None
    except json.JSONDecodeError:
        return None


# ---------------------------------------------------------------------------
# Legacy text fallback (Session 13 compatibility)
# ---------------------------------------------------------------------------

def _try_parse_text_fallback(text: str) -> dict | None:
    """
    Fallback parser using the Session 13 text format:
      Thought: ...
      Action: ...
      Action Input: {...}
    or:
      Final Answer: ...

    This exists only as a safety net. The primary contract is JSON.
    """
    # Check for Final Answer
    if "Final Answer:" in text:
        _, _, answer_part = text.partition("Final Answer:")
        answer = answer_part.strip()
        if answer:
            return {"type": "final", "thought": "", "answer": answer}
        return None

    # Check for Action + Action Input
    if "Action:" in text and "Action Input:" in text:
        # Extract tool name
        _, _, after_action = text.partition("Action:")
        tool_part, _, _ = after_action.partition("Action Input:")
        tool_name = tool_part.strip()

        # Extract input
        _, _, raw_input = text.rpartition("Action Input:")
        raw_input = raw_input.strip()

        if not tool_name:
            return None

        # Parse the input JSON
        input_start = raw_input.find("{")
        input_end = raw_input.rfind("}")
        if input_start == -1 or input_end == -1:
            return None

        try:
            tool_input = json.loads(raw_input[input_start: input_end + 1])
            if not isinstance(tool_input, dict):
                return None
        except json.JSONDecodeError:
            return None

        # Extract thought if present
        thought = ""
        if "Thought:" in text:
            _, _, after_thought = text.partition("Thought:")
            thought_part, _, _ = after_thought.partition("Action:")
            thought = thought_part.strip()

        return {
            "type": "action",
            "thought": thought,
            "tool": tool_name,
            "input": tool_input,
        }

    return None


# ---------------------------------------------------------------------------
# Validation layer
# ---------------------------------------------------------------------------

def _validate(parsed: dict) -> str | None:
    """
    Validates a parsed step dict. Returns an error message string
    if validation fails, or None if everything is OK.

    Checks performed:
      1. "type" field exists and is "action" or "final"
      2. For "action": "tool" and "input" fields exist
      3. For "action": tool name is in TOOL_REGISTRY
      4. For "action": input is a dict
      5. For "action": required arguments are present (per TOOL_SCHEMAS)
      6. For "action": argument types match schema expectations
      7. For "final": "answer" field exists and is non-empty

    Teaching note:
      Each check returns a specific, actionable error message.
      This is the validation layer that Session 13 lacked — and it's
      what makes Session 14 agents *significantly* more reliable.
    """
    step_type = parsed.get("type")

    # --- Check 1: type field ---
    if step_type not in ("action", "final"):
        return (
            f'"type" must be "action" or "final", got: {step_type!r}. '
            'Respond with {{"type": "action", ...}} or {{"type": "final", ...}}.'
        )

    # --- Final answer validation ---
    if step_type == "final":
        answer = parsed.get("answer")
        if not answer or not str(answer).strip():
            return '"type" is "final" but "answer" is missing or empty.'
        return None  # Valid

    # --- Action validation ---

    # Check 2: required fields
    if "tool" not in parsed:
        return '"type" is "action" but "tool" field is missing.'
    if "input" not in parsed:
        return '"type" is "action" but "input" field is missing.'

    tool_name = parsed["tool"]
    tool_input = parsed["input"]

    # Check 3: tool exists
    if tool_name not in TOOL_REGISTRY:
        valid = ", ".join(f'"{n}"' for n in TOOL_REGISTRY.keys())
        return (
            f'Unknown tool: "{tool_name}". '
            f"Valid tool names are: {valid}."
        )

    # Check 4: input is a dict
    if not isinstance(tool_input, dict):
        return (
            f'"input" must be a JSON object (dict), got {type(tool_input).__name__}. '
            f'Example: "input": {{"key": "value"}}'
        )

    # Checks 5 & 6: schema-based validation
    schema = TOOL_SCHEMAS.get(tool_name)
    if schema:
        # Check required arguments
        missing = [k for k in schema["required"] if k not in tool_input]
        if missing:
            return (
                f'Tool "{tool_name}" is missing required argument(s): {missing}. '
                f'Required: {schema["required"]}.'
            )

        # Check argument types
        for arg_name, expected_type in schema.get("types", {}).items():
            if arg_name in tool_input:
                value = tool_input[arg_name]
                if expected_type is int and isinstance(value, str):
                    # Auto-coerce string → int if possible
                    try:
                        tool_input[arg_name] = int(value)
                    except ValueError:
                        return (
                            f'Argument "{arg_name}" for tool "{tool_name}" should be '
                            f"an integer, got string that cannot be converted: {value!r}."
                        )
                elif not isinstance(value, expected_type):
                    return (
                        f'Argument "{arg_name}" for tool "{tool_name}" should be '
                        f"{expected_type.__name__}, got {type(value).__name__}: {value!r}."
                    )

    return None  # All checks passed
