"""
agents/session13/agent.py
--------------------------
Session 13: The Agent Control Loop

This is the heart of Session 13 — the ReAct (Reason + Act) loop.

The loop:
  1. Build a prompt (goal + accumulated scratchpad)
  2. Call the LLM
  3. Parse the response
     a. "action"  → look up the tool, execute it, record the observation
     b. "final"   → return the answer immediately
     c. "error"   → record the failure, check consecutive failure count
  4. Repeat until: Final Answer | max_iterations | consecutive failures >= 2

Key design choices (for teaching):
  - The loop is explicit and readable — each step printed clearly.
  - The scratchpad accumulates as plain text (not a list structure).
  - Failures are counted so the loop terminates gracefully, not infinitely.
  - The GroqProvider in app/providers/ is FastAPI-coupled (raises HTTPException).
    We use AgentLLMCaller — a thin wrapper in this module — so the agent runs
    cleanly as a CLI script with no FastAPI stack required.

Teaching note:
  The printed trace (THOUGHT, ACTION, OBSERVATION, FINAL ANSWER) is
  intentionally verbose. In a classroom, every line should be explainable.
"""

import json
from typing import Any

from app.agents.session13.llm_caller import AgentLLMCaller
from app.agents.session13.prompt import build_prompt
from app.agents.session13.parser import parse_llm_output
from app.agents.session13.tools import TOOL_REGISTRY


# ---------------------------------------------------------------------------
# Print helpers — classroom-friendly trace output
# ---------------------------------------------------------------------------

_WIDTH = 70

def _print_separator(char: str = "-") -> None:
    print(char * _WIDTH)

def _print_section(label: str, content: str) -> None:
    """Prints a clearly labelled section for the trace."""
    print(f"\n  [{label}]")
    # Indent each content line for readability
    for line in content.strip().splitlines():
        print(f"    {line}")


# ---------------------------------------------------------------------------
# PolicyAgent
# ---------------------------------------------------------------------------

class PolicyAgent:
    """
    A minimal single-agent that uses the ReAct loop to answer
    leave and policy questions for Acme Corp employees.

    Args:
        max_iterations: Maximum number of Thought→Action→Observation cycles.
                        Prevents infinite loops. Default: 6.
        provider:       LLM provider name (currently only "groq" is supported).
                        Extend this in a future session to support OpenAI/Anthropic.
    """

    def __init__(self, max_iterations: int = 6, provider: str = "groq"):
        self.max_iterations = max_iterations
        self.provider_name = provider

        # Reuse the same Groq config (API key, model) as the RAG sessions,
        # but via AgentLLMCaller which has no FastAPI dependency.
        self.llm = AgentLLMCaller()

    # -----------------------------------------------------------------------
    # Public interface
    # -----------------------------------------------------------------------

    def run(self, goal: str) -> dict[str, Any]:
        """
        Executes the agent loop for the given goal.

        Args:
            goal: The user's request as a plain English string.

        Returns:
            A result dict:
            {
                "answer":     str,   # The final answer (or failure message)
                "steps":      list,  # Every step taken (for inspection)
                "iterations": int,   # How many LLM calls were made
                "success":    bool,  # True if a Final Answer was produced
            }
        """
        print()
        _print_separator("=")
        print(f"  AGENT GOAL: {goal}")
        _print_separator("=")

        scratchpad = ""       # Accumulated Thought/Action/Observation text
        steps = []            # Full step log for return value
        consecutive_failures = 0  # Tracks back-to-back parse/tool errors

        for iteration in range(1, self.max_iterations + 1):
            print(f"\n  --- Iteration {iteration} / {self.max_iterations} ---")

            # ----------------------------------------------------------
            # Step 1: Build the prompt
            # ----------------------------------------------------------
            prompt = build_prompt(goal=goal, scratchpad=scratchpad)

            # ----------------------------------------------------------
            # Step 2: Call the LLM
            # ----------------------------------------------------------
            try:
                raw_response = self.llm.generate(prompt)
            except Exception as exc:
                # LLM call failed (network error, rate limit, etc.)
                failure_msg = f"LLM call failed: {exc}"
                print(f"\n  [ERROR] {failure_msg}")
                return self._failure_result(failure_msg, steps, iteration)

            # ----------------------------------------------------------
            # Step 3: Parse the response
            # ----------------------------------------------------------
            parsed = parse_llm_output(raw_response)

            # ----------------------------------------------------------
            # Step 4: Route on parse result type
            # ----------------------------------------------------------

            if parsed["type"] == "final":
                # Happy path: agent produced a complete answer.
                answer = parsed["answer"]
                _print_section("FINAL ANSWER", answer)
                _print_separator("=")

                step = {"iteration": iteration, "type": "final", "answer": answer}
                steps.append(step)

                return {
                    "answer": answer,
                    "steps": steps,
                    "iterations": iteration,
                    "success": True,
                }

            elif parsed["type"] == "action":
                # Agent wants to call a tool.
                tool_name = parsed["tool"]
                tool_input = parsed["input"]

                # Extract thought for display (it's in the raw response before Action:)
                thought = _extract_thought(raw_response)
                if thought:
                    _print_section("THOUGHT", thought)
                _print_section("ACTION", f"{tool_name}\n  Input: {json.dumps(tool_input, indent=2)}")

                # Execute the tool
                observation = self._execute_tool(tool_name, tool_input)
                obs_text = json.dumps(observation, indent=2)
                _print_section("OBSERVATION", obs_text)

                # Count failures: unknown tool or wrong-arg error still count.
                # A successful tool call (no "error" key) resets the counter.
                # This prevents the agent from looping indefinitely on
                # hallucinated tool names or mis-specified arguments.
                if "error" in observation:
                    consecutive_failures += 1
                    print(f"  (consecutive failures: {consecutive_failures})")
                    if consecutive_failures >= 2:
                        msg = (
                            "Agent terminated early: 2 consecutive tool or parse failures. "
                            "The LLM may be calling a non-existent tool or passing wrong arguments. "
                            f"Last error: {observation.get('error')}"
                        )
                        print(f"\n  [TERMINATED] {msg}")
                        _print_separator("=")
                        # Still add the step before returning
                        steps.append({
                            "iteration": iteration, "type": "action",
                            "thought": thought, "tool": tool_name,
                            "input": tool_input, "observation": observation,
                        })
                        return self._failure_result(msg, steps, iteration)
                else:
                    # Successful tool call — reset the failure counter
                    consecutive_failures = 0

                # Append this turn to the scratchpad
                turn = (
                    f"Thought: {thought}\n"
                    f"Action: {tool_name}\n"
                    f"Action Input: {json.dumps(tool_input)}\n"
                    f"Observation: {obs_text}"
                )
                scratchpad += "\n\n" + turn

                step = {
                    "iteration": iteration,
                    "type": "action",
                    "thought": thought,
                    "tool": tool_name,
                    "input": tool_input,
                    "observation": observation,
                }
                steps.append(step)

            else:
                # Parse error or unrecognised format
                consecutive_failures += 1
                reason = parsed.get("reason", "Unknown parse error")

                print(f"\n  [PARSE ERROR] {reason}")
                print(f"  (consecutive failures: {consecutive_failures})")

                # Append the failure as an observation so the LLM can self-correct
                correction_hint = (
                    f"Your last response could not be parsed.\n"
                    f"Reason: {reason}\n"
                    f"Please respond using EXACTLY one of the two formats specified."
                )
                scratchpad += f"\n\nObservation (parse error): {correction_hint}"

                step = {
                    "iteration": iteration,
                    "type": "error",
                    "reason": reason,
                    "raw": parsed.get("raw", ""),
                }
                steps.append(step)

                # Early termination: consecutive parse/tool failures
                if consecutive_failures >= 2:
                    msg = (
                        "Agent terminated early: 2 consecutive parse or tool failures. "
                        "This usually means the LLM is not following the required output format."
                    )
                    print(f"\n  [TERMINATED] {msg}")
                    _print_separator("=")
                    return self._failure_result(msg, steps, iteration)

        # ------------------------------------------------------------------
        # Max iterations reached without a Final Answer
        # ------------------------------------------------------------------
        msg = (
            f"Agent stopped after {self.max_iterations} iterations without producing "
            f"a Final Answer. Try rephrasing your goal or increasing max_iterations."
        )
        print(f"\n  [TIMEOUT] {msg}")
        _print_separator("=")
        return self._failure_result(msg, steps, self.max_iterations)

    # -----------------------------------------------------------------------
    # Private helpers
    # -----------------------------------------------------------------------

    def _execute_tool(self, tool_name: str, tool_input: dict) -> Any:
        """
        Looks up the tool in the registry and calls it.

        If the tool name is unknown, returns an informative error dict
        that lists the valid tool names — this is fed back to the LLM
        as an Observation so it can self-correct.

        If the tool raises an exception (e.g. wrong argument type),
        that is also caught and returned as an Observation dict.
        """
        if tool_name not in TOOL_REGISTRY:
            valid_names = list(TOOL_REGISTRY.keys())
            return {
                "error": f"Unknown tool: '{tool_name}'.",
                "valid_tool_names": valid_names,
                "hint": "Use one of the valid tool names exactly as listed.",
            }

        tool_fn = TOOL_REGISTRY[tool_name]
        try:
            return tool_fn(**tool_input)
        except TypeError as exc:
            # Wrong arguments passed to the tool
            return {
                "error": f"Tool '{tool_name}' was called with incorrect arguments.",
                "detail": str(exc),
                "hint": "Check the tool's argument names and types.",
            }
        except Exception as exc:
            return {
                "error": f"Tool '{tool_name}' raised an unexpected error.",
                "detail": str(exc),
            }

    @staticmethod
    def _failure_result(message: str, steps: list, iterations: int) -> dict:
        """Returns a standardised failure result dict."""
        return {
            "answer": message,
            "steps": steps,
            "iterations": iterations,
            "success": False,
        }


# ---------------------------------------------------------------------------
# Helper: extract the Thought line from a raw LLM response
# ---------------------------------------------------------------------------

def _extract_thought(raw: str) -> str:
    """
    Extracts the content after 'Thought:' and before 'Action:'.
    Returns an empty string if not found.
    """
    if "Thought:" not in raw:
        return ""
    _, _, after = raw.partition("Thought:")
    thought, _, _ = after.partition("Action:")
    return thought.strip()
