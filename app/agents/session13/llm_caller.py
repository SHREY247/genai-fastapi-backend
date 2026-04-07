"""
agents/session13/llm_caller.py
--------------------------------
Session 13: Standalone LLM Caller

A lightweight Groq API caller with ZERO FastAPI dependency.
This lets the agent run as a plain Python CLI script without
needing the full FastAPI application stack.

Reuses the same API key and model from app.core.config (which itself
only needs python-dotenv — no FastAPI).

Teaching note:
  This is intentionally minimal. It shows students that calling an LLM
  is just an HTTP POST — no framework magic required.
  The existing GroqProvider in app/providers/ wraps the same logic but
  adds FastAPI-specific error types (HTTPException). We separate those
  concerns here so the agent module is self-contained and CLI-safe.
"""

import time
import requests
from app.core.config import GROQ_API_KEY, GROQ_MODEL


class AgentLLMCaller:
    """
    Thin Groq API wrapper for the agent's control loop.

    Raises:
        ValueError: if GROQ_API_KEY is missing (no API key configured)
        RuntimeError: on HTTP/network errors or unexpected response shape
    """

    def __init__(self):
        self.api_key = GROQ_API_KEY
        self.model = GROQ_MODEL
        self.base_url = "https://api.groq.com/openai/v1/chat/completions"

    def generate(self, prompt: str) -> str:
        """
        Sends a prompt to Groq and returns the text response.

        Args:
            prompt: The full prompt string (system + task + scratchpad).

        Returns:
            The LLM's response as a plain string.

        Raises:
            ValueError: If GROQ_API_KEY is not set.
            RuntimeError: On HTTP errors or unexpected response shape.
        """
        if not self.api_key:
            raise ValueError(
                "GROQ_API_KEY is not set. "
                "Add it to your .env file: GROQ_API_KEY=<your_key>"
            )

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        payload = {
            "model": self.model,
            "messages": [
                {"role": "user", "content": prompt},
            ],
            # Temperature 0 for determinism — better for classroom demos
            "temperature": 0,
        }

        # Retry up to 2 times on 429 (rate limit) — common on Groq free tier.
        # Wait 5 seconds between attempts so classroom demos recover gracefully.
        max_attempts = 2
        last_error: Exception | None = None

        for attempt in range(1, max_attempts + 1):
            try:
                response = requests.post(
                    self.base_url,
                    headers=headers,
                    json=payload,
                    timeout=30,
                )
                response.raise_for_status()
                break  # Success — exit the retry loop
            except requests.Timeout:
                raise RuntimeError("Groq API request timed out (30s). Check your network.")
            except requests.HTTPError as exc:
                status = exc.response.status_code if exc.response is not None else None
                if status == 429 and attempt < max_attempts:
                    # Rate limit hit — wait and retry
                    wait_seconds = 5
                    print(f"  [RATE LIMIT] Groq 429 — waiting {wait_seconds}s before retry...")
                    time.sleep(wait_seconds)
                    last_error = exc
                    continue
                body = exc.response.text[:300] if exc.response is not None else ""
                raise RuntimeError(
                    f"Groq API HTTP error {status}: {body}"
                ) from exc
            except requests.RequestException as exc:
                raise RuntimeError(f"Groq API network error: {exc}") from exc
        else:
            # All attempts exhausted
            raise RuntimeError(
                f"Groq API rate limit still active after {max_attempts} attempts. "
                "Wait a minute and try again."
            ) from last_error

        data = response.json()
        try:
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError) as exc:
            raise RuntimeError(
                f"Unexpected Groq response shape. Got: {str(data)[:300]}"
            ) from exc
