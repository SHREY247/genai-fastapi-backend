"""
agents/session13/parser.py
---------------------------
Session 13: LLM Output Parser

Parses the raw string output from the LLM into one of three structured results:
  - {"type": "action",  "tool": "...", "input": {...}}
  - {"type": "final",   "answer": "..."}
  - {"type": "error",   "raw": "...", "reason": "..."}

Teaching note:
  The parser is deliberately simple and defensive.
  It uses basic string operations and a single JSON parse — no regex magic.
  This makes it easy to read, debug, and explain live.

  The explicit "error" type means the agent loop can handle parse failures
  gracefully (count them, warn the user, and stop early if needed).
"""

import json
from typing import Any


# ---------------------------------------------------------------------------
# Public parse function
# ---------------------------------------------------------------------------

def parse_llm_output(raw: str) -> dict[str, Any]:
    """
    Parses the raw LLM response string into a structured result.

    Args:
        raw: The unprocessed string returned by the LLM.

    Returns:
        One of:
          {"type": "action",  "tool": str,  "input": dict}
          {"type": "final",   "answer": str}
          {"type": "error",   "raw": str,   "reason": str}

    Teaching note:
        We try "Final Answer" first because it's the simplest exit path.
        If both "Action:" and "Action Input:" are present, we attempt a JSON parse.
        If JSON fails, we return type="error" with an explanation.
    """
    text = raw.strip()

    # ---- Check for Final Answer ----
    # The LLM may produce "Final Answer:" anywhere in the text.
    # We look for it and extract everything after that marker.
    if "Final Answer:" in text:
        _, _, answer_part = text.partition("Final Answer:")
        answer = answer_part.strip()
        if answer:
            return {"type": "final", "answer": answer}
        else:
            return {
                "type": "error",
                "raw": raw,
                "reason": "Found 'Final Answer:' but the answer text was empty.",
            }

    # ---- Check for Action + Action Input ----
    if "Action:" in text and "Action Input:" in text:
        tool_name = _extract_between(text, "Action:", "Action Input:").strip()
        raw_input = _extract_after(text, "Action Input:").strip()

        if not tool_name:
            return {
                "type": "error",
                "raw": raw,
                "reason": "Found 'Action:' but tool name was empty.",
            }

        # Attempt to parse Action Input as JSON
        parsed_input = _try_parse_json(raw_input)
        if parsed_input is None:
            return {
                "type": "error",
                "raw": raw,
                "reason": (
                    f"Could not parse 'Action Input' as JSON.\n"
                    f"  Raw input string: {raw_input!r}\n"
                    f"  Tip: Action Input must be a valid JSON object, e.g. {{\"key\": \"value\"}}"
                ),
            }

        return {
            "type": "action",
            "tool": tool_name,
            "input": parsed_input,
        }

    # ---- Neither format matched ----
    return {
        "type": "error",
        "raw": raw,
        "reason": (
            "Response did not match either expected format.\n"
            "  Expected one of:\n"
            "    Thought: ...\n"
            "    Action: <tool_name>\n"
            "    Action Input: {\"key\": \"value\"}\n"
            "  OR:\n"
            "    Final Answer: <your answer>"
        ),
    }


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _extract_between(text: str, start_marker: str, end_marker: str) -> str:
    """Returns the substring between start_marker and end_marker."""
    _, _, after_start = text.partition(start_marker)
    before_end, _, _ = after_start.partition(end_marker)
    return before_end


def _extract_after(text: str, marker: str) -> str:
    """Returns everything after the last occurrence of marker."""
    _, _, after = text.rpartition(marker)
    return after


def _try_parse_json(raw: str) -> dict | None:
    """
    Attempts to parse a string as JSON.
    Returns None on failure instead of raising an exception.

    We attempt a small cleanup first: find the outermost { ... } block,
    because LLMs sometimes include trailing text after the JSON object.
    """
    # Find the outermost JSON object boundaries
    start = raw.find("{")
    end = raw.rfind("}")

    if start == -1 or end == -1 or end < start:
        return None

    candidate = raw[start: end + 1]
    try:
        result = json.loads(candidate)
        # We only accept dicts (not lists, scalars, etc.)
        if isinstance(result, dict):
            return result
        return None
    except json.JSONDecodeError:
        return None
