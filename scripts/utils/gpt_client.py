"""
OpenAI API wrapper for LLM-based translation (Phase 3).

Provides a retry-enabled client calling the OpenAI Responses API (2026)
with reasoning={"effort": "none"} for cost-efficient, deterministic output.
"""

from __future__ import annotations

import os
import time

from dotenv import load_dotenv
from openai import OpenAI, RateLimitError, APIError

load_dotenv()

_client: OpenAI | None = None


def get_client() -> OpenAI:
    """Lazily initialize and return the OpenAI client."""
    global _client
    if _client is None:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "OPENAI_API_KEY is not set. Copy .env.example to .env and fill it in."
            )
        _client = OpenAI(api_key=api_key)
    return _client


def responses_completion(
    system_prompt: str,
    user_prompt: str,
    model: str | None = None,
    max_retries: int = 5,
    retry_delay: float = 10.0,
) -> str:
    """
    Call the OpenAI Responses API with reasoning disabled.

    Uses client.responses.create() — the primary API as of 2026.
    reasoning={"effort": "none"} skips extended thinking tokens for
    cost-efficient translation tasks.

    Args:
        system_prompt: Instructions / system context.
        user_prompt:   User message with the actual task.
        model:         Model override; falls back to OPENAI_MODEL env var or gpt-5.4-nano.
        max_retries:   Maximum retry attempts on transient errors.
        retry_delay:   Initial back-off delay in seconds (doubles each retry).

    Returns:
        The model's reply as a plain string.

    Raises:
        RuntimeError: If all retries are exhausted.
    """
    model = model or os.getenv("OPENAI_MODEL", "gpt-5.4-nano")
    client = get_client()

    delay = retry_delay
    for attempt in range(1, max_retries + 1):
        try:
            response = client.responses.create(
                model=model,
                instructions=system_prompt,
                input=user_prompt,
                reasoning={"effort": "none"},
            )
            return response.output_text.strip()
        except RateLimitError:
            if attempt == max_retries:
                raise
            print(
                f"[GPT] Rate limit. Retrying in {delay:.0f}s "
                f"(attempt {attempt}/{max_retries})..."
            )
            time.sleep(delay)
            delay = min(delay * 2, 120.0)
        except APIError as e:
            if attempt == max_retries:
                raise RuntimeError(
                    f"OpenAI API error after {max_retries} attempts: {e}"
                ) from e
            print(f"[GPT] API error: {e}. Retrying in {delay:.0f}s...")
            time.sleep(delay)
            delay = min(delay * 2, 120.0)

    raise RuntimeError("Unreachable")  # pragma: no cover
