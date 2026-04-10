"""
agents/session14/agent.py
--------------------------
Session 14: The Reliable Agent Control Loop

KEY UPGRADES from Session 13:
  1. Structured JSON outputs  — primary contract is JSON, not free text
  2. Validation layer         — malformed outputs are caught *before* tool calls
  3. Bounded retry/fallback   — format errors get max_format_retries correction
                                attempts within each iteration (not infinite loops)
  4. Tool selection control   — prompt constraints + validation prevent hallucinated tools
  5. Observability            — every iteration logs: raw output, parsed step,
                                tool result, and any retry/error context
  6. Structured result object — the run() return value includes a full trace

Teaching narrative:
  Session 13 said: "the agent works."
  Session 14 says: "the agent behaves predictably and fails safely."

  The core loop structure is the same (build prompt → call LLM → parse → route).
  What changes is how we handle the edges:
    - What if the LLM returns garbage?  → validate, retry with correction prompt
    - What if it invents a tool?        → validation catches it before dispatch
    - What if it loops forever?         → max_iterations + max_format_retries
    - What went wrong?                  → structured trace tells you exactly
"""

import json
from typing import Any

from app.agents.session13.llm_caller import AgentLLMCaller  # Reuse — no changes needed
from app.agents.session14.prompt import build_prompt, build_correction_prompt
from app.agents.session14.parser import parse_and_validate
from app.agents.session14.tools import TOOL_REGISTRY


# ---------------------------------------------------------------------------
# Print helpers — classroom-friendly trace output
# ---------------------------------------------------------------------------

_WIDTH = 70

def _print_separator(char: str = "-") -> None:
    print(char * _WIDTH)

def _print_section(label: str, content: str, indent: int = 4) -> None:
    """Prints a clearly labelled section for the trace."""
    print(f"\n  [{label}]")
    for line in content.strip().splitlines():
        print(f"{' ' * indent}{line}")


# ---------------------------------------------------------------------------
# ReliablePolicyAgent
# ---------------------------------------------------------------------------

class ReliablePolicyAgent:
    """
    A reliability-upgraded version of Session 13's PolicyAgent.

    Improvements:
      - JSON-first output parsing with validation
      - Bounded format-error retries (correction prompts, not infinite loops)
      - Clearer structured trace for observability
      - Graceful termination on repeated failures

    Args:
        max_iterations:     Max Reason→Act→Observe cycles. Default: 5.
        max_format_retries: Max correction attempts per iteration when the
                            LLM returns invalid format. Default: 2.
        provider:           LLM provider name. Default: "groq".
    """

    def __init__(
        self,
        max_iterations: int = 5,
        max_format_retries: int = 2,
        provider: str = "groq",
    ):
        self.max_iterations = max_iterations
        self.max_format_retries = max_format_retries
        self.provider_name = provider
        self.llm = AgentLLMCaller()

    # -----------------------------------------------------------------------
    # Public interface
    # -----------------------------------------------------------------------

    def run(self, goal: str) -> dict[str, Any]:
        """
        Executes the reliable agent loop for the given goal.

        Returns:
            {
                "answer":     str,    # Final answer or failure message
                "steps":      list,   # Detailed trace of every step
                "iterations": int,    # How many LLM calls were made
                "success":    bool,   # True if a Final Answer was produced
                "termination_reason": str,  # Why the agent stopped
            }
        """
        print()
        _print_separator("=")
        print(f"  AGENT GOAL: {goal}")
        _print_separator("=")

        scratchpad = ""          # Accumulated step history
        steps: list[dict] = []   # Full trace for return value
        total_llm_calls = 0      # Count every LLM invocation
        consecutive_tool_errors = 0  # Track back-to-back tool failures

        for iteration in range(1, self.max_iterations + 1):
            print(f"\n  {'─' * 50}")
            print(f"  │ Iteration {iteration} / {self.max_iterations}")
            print(f"  {'─' * 50}")

            # ----------------------------------------------------------
            # Step 1: Build the prompt
            # ----------------------------------------------------------
            prompt = build_prompt(goal=goal, scratchpad=scratchpad)

            # ----------------------------------------------------------
            # Step 2: Call the LLM (with format-retry loop)
            # ----------------------------------------------------------
            parsed = None
            raw_response = ""
            format_retries = 0

            for attempt in range(1, self.max_format_retries + 2):  # +2: 1 initial + N retries
                try:
                    raw_response = self.llm.generate(prompt)
                    total_llm_calls += 1
                except Exception as exc:
                    failure_msg = f"LLM call failed: {exc}"
                    print(f"\n  [ERROR] {failure_msg}")
                    return self._build_result(
                        failure_msg, steps, total_llm_calls,
                        success=False, reason="llm_error",
                    )

                # Print raw output for observability
                _print_section(
                    f"RAW LLM OUTPUT (attempt {attempt})",
                    raw_response[:500] + ("..." if len(raw_response) > 500 else ""),
                )

                # ----------------------------------------------------------
                # Step 3: Parse + Validate
                # ----------------------------------------------------------
                parsed = parse_and_validate(raw_response)

                if parsed["type"] != "error":
                    # Successfully parsed — exit the retry loop
                    break

                # Format/validation error — attempt correction
                format_retries += 1
                error_reason = parsed["reason"]
                print(f"\n  [VALIDATION ERROR] {error_reason}")
                print(f"  (format retry {format_retries}/{self.max_format_retries})")

                if format_retries > self.max_format_retries:
                    # Exhausted retries — give up on this iteration
                    print(f"  [RETRY EXHAUSTED] Could not get valid format after {self.max_format_retries} retries.")
                    break

                # Build a correction prompt and try again
                correction = build_correction_prompt(error_reason)
                prompt = prompt + "\n\n" + correction

            # ----------------------------------------------------------
            # Step 4: Route on parsed result type
            # ----------------------------------------------------------

            if parsed["type"] == "error":
                # All format retries exhausted — terminate gracefully
                error_reason = parsed.get("reason", "Unknown parse error")

                step = {
                    "iteration": iteration,
                    "type": "error",
                    "reason": error_reason,
                    "raw": raw_response[:300],
                    "format_retries": format_retries,
                }
                steps.append(step)

                msg = (
                    f"Agent terminated: could not get valid output format after "
                    f"{self.max_format_retries} correction attempts.\n"
                    f"Last error: {error_reason}"
                )
                print(f"\n  [TERMINATED] {msg}")
                _print_separator("=")
                return self._build_result(
                    msg, steps, total_llm_calls,
                    success=False, reason="format_failure",
                )

            elif parsed["type"] == "final":
                # Happy path: agent produced a complete answer
                answer = parsed["answer"]
                thought = parsed.get("thought", "")

                if thought:
                    _print_section("THOUGHT", thought)
                _print_section("FINAL ANSWER", answer)
                _print_separator("=")

                step = {
                    "iteration": iteration,
                    "type": "final",
                    "thought": thought,
                    "answer": answer,
                }
                steps.append(step)

                return self._build_result(
                    answer, steps, total_llm_calls,
                    success=True, reason="final_answer",
                )

            elif parsed["type"] == "action":
                # Agent wants to call a tool
                tool_name = parsed["tool"]
                tool_input = parsed["input"]
                thought = parsed.get("thought", "")

                if thought:
                    _print_section("THOUGHT", thought)
                _print_section("ACTION", f"{tool_name}")
                _print_section("INPUT", json.dumps(tool_input, indent=2))

                # Execute the tool
                observation = self._execute_tool(tool_name, tool_input)
                obs_text = json.dumps(observation, indent=2)
                _print_section("OBSERVATION", obs_text)

                # Track consecutive tool errors
                if "error" in observation:
                    consecutive_tool_errors += 1
                    print(f"  (consecutive tool errors: {consecutive_tool_errors})")
                    if consecutive_tool_errors >= 2:
                        msg = (
                            "Agent terminated: 2 consecutive tool execution failures. "
                            f"Last error: {observation.get('error')}"
                        )
                        print(f"\n  [TERMINATED] {msg}")
                        _print_separator("=")
                        steps.append({
                            "iteration": iteration, "type": "action",
                            "thought": thought, "tool": tool_name,
                            "input": tool_input, "observation": observation,
                        })
                        return self._build_result(
                            msg, steps, total_llm_calls,
                            success=False, reason="tool_failure",
                        )
                else:
                    consecutive_tool_errors = 0

                # Update scratchpad with structured step record
                step_record = json.dumps({
                    "step": iteration,
                    "type": "action",
                    "thought": thought,
                    "tool": tool_name,
                    "input": tool_input,
                    "observation": observation,
                }, indent=2)
                scratchpad += f"\n\nPrevious step:\n{step_record}"

                step = {
                    "iteration": iteration,
                    "type": "action",
                    "thought": thought,
                    "tool": tool_name,
                    "input": tool_input,
                    "observation": observation,
                    "format_retries": format_retries,
                }
                steps.append(step)

        # ------------------------------------------------------------------
        # Max iterations reached without a Final Answer
        # ------------------------------------------------------------------
        msg = (
            f"Agent stopped after {self.max_iterations} iterations without "
            f"producing a Final Answer. Try rephrasing your goal or increasing max_iterations."
        )
        print(f"\n  [TIMEOUT] {msg}")
        _print_separator("=")
        return self._build_result(
            msg, steps, total_llm_calls,
            success=False, reason="max_iterations",
        )

    # -----------------------------------------------------------------------
    # Private helpers
    # -----------------------------------------------------------------------

    def _execute_tool(self, tool_name: str, tool_input: dict) -> Any:
        """
        Looks up the tool in the registry and calls it.

        Note: By this point, the validation layer has already confirmed
        the tool exists and the input fields are correct. So errors here
        are truly unexpected (wrong argument types that passed validation,
        or runtime exceptions inside the tool function).
        """
        if tool_name not in TOOL_REGISTRY:
            # Should not happen after validation — but defense in depth
            return {
                "error": f"Unknown tool: '{tool_name}'.",
                "valid_tool_names": list(TOOL_REGISTRY.keys()),
            }

        tool_fn = TOOL_REGISTRY[tool_name]
        try:
            return tool_fn(**tool_input)
        except TypeError as exc:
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
    def _build_result(
        answer: str,
        steps: list,
        total_llm_calls: int,
        success: bool,
        reason: str,
    ) -> dict:
        """
        Builds the structured result object returned by run().

        Teaching note:
          Session 13 returned {answer, steps, iterations, success}.
          Session 14 adds termination_reason and total_llm_calls for
          better observability. You can tell *why* the agent stopped
          and how many LLM calls it actually made (including retries).
        """
        return {
            "answer": answer,
            "steps": steps,
            "iterations": len(steps),
            "total_llm_calls": total_llm_calls,
            "success": success,
            "termination_reason": reason,
        }
