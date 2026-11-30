"""
LLM client — all calls go through OpenRouter (OpenAI-compatible API).

- Model: LLM_MODEL env (default "openai/gpt-5.4-nano"); bare names get "openai/" prefix.
- Reasoning disabled (effort "none"); routed to the OpenAI provider only, no fallbacks.
- Every attempt is appended to logs/llm_calls/<date>.jsonl (tokens, cost, latency,
  status, prompt hash, response) for later cost recomputation.
- Transient errors (429, 5xx, timeouts, connection, empty output) are retried with
  backoff. After retries: LLMCallError (caller should skip the item and continue).
- Fatal errors (401/402/403/404, bad request): LLMFatalError (caller should save
  checkpoint and stop — e.g. out of credits).

Public API:
    responses_completion(system, user, model=None) -> str      (raises on failure)
    safe_completion(system, user, model=None) -> str | None    (None on LLMCallError)
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from openai import (
    OpenAI, APIConnectionError, APITimeoutError, APIStatusError, RateLimitError,
)

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

BASE_URL       = "https://openrouter.ai/api/v1"
DEFAULT_MODEL  = "openai/gpt-5.4-nano"
LOG_DIR        = ROOT / "logs" / "llm_calls"
REQUEST_TIMEOUT = float(os.getenv("LLM_TIMEOUT", "120"))
LOG_PROMPTS    = os.getenv("LLM_LOG_PROMPTS", "0") == "1"

_client: OpenAI | None = None
_client_lock = threading.Lock()
_log_lock = threading.Lock()


class LLMCallError(RuntimeError):
    """Transient failure that persisted after all retries. Skip item, continue."""


class LLMFatalError(RuntimeError):
    """Non-retryable failure (auth, credits, bad model). Save state and stop."""


def get_client() -> OpenAI:
    global _client
    with _client_lock:
        if _client is None:
            api_key = os.getenv("OPENROUTER_API_KEY")
            if not api_key:
                raise LLMFatalError("OPENROUTER_API_KEY is not set in .env")
            _client = OpenAI(api_key=api_key, base_url=BASE_URL,
                             timeout=REQUEST_TIMEOUT, max_retries=0)
    return _client


def _resolve_model(model: str | None) -> str:
    m = model or os.getenv("LLM_MODEL") or DEFAULT_MODEL
    return m if "/" in m else f"openai/{m}"


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def _log(rec: dict) -> None:
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        path = LOG_DIR / f"{datetime.now(timezone.utc):%Y-%m-%d}.jsonl"
        line = json.dumps(rec, ensure_ascii=False)
        with _log_lock, open(path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception as e:  # logging must never break a run
        print(f"[LLM-log] failed to write log: {e}", file=sys.stderr)


def _usage_fields(resp) -> dict:
    u = getattr(resp, "usage", None)
    if u is None:
        return {}
    d = u.model_dump() if hasattr(u, "model_dump") else dict(u)
    details = d.get("prompt_tokens_details") or {}
    return {
        "prompt_tokens":     d.get("prompt_tokens"),
        "completion_tokens": d.get("completion_tokens"),
        "cached_tokens":     details.get("cached_tokens"),
        "reasoning_tokens":  (d.get("completion_tokens_details") or {}).get("reasoning_tokens"),
        "cost_usd":          d.get("cost"),
    }


def _is_fatal_status(code: int | None) -> bool:
    return code in (400, 401, 402, 403, 404, 422)


def responses_completion(
    system_prompt: str,
    user_prompt: str,
    model: str | None = None,
    max_retries: int = 8,
    retry_delay: float = 5.0,
) -> str:
    """Call the LLM via OpenRouter. Returns stripped text; raises LLMCallError / LLMFatalError."""
    model = _resolve_model(model)
    client = get_client()
    base = {
        "ts": None, "run": os.getenv("LLM_RUN_TAG", ""), "script": Path(sys.argv[0]).name if sys.argv else "",
        "model": model, "sys_sha": _sha(system_prompt), "user_sha": _sha(user_prompt),
    }
    if LOG_PROMPTS:
        base["system"] = system_prompt
        base["user"] = user_prompt

    delay = retry_delay
    last_err = ""
    for attempt in range(1, max_retries + 1):
        t0 = time.time()
        rec = dict(base, attempt=attempt)
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                extra_body=(
                    {"reasoning": {"effort": "none"},
                     "provider": {"order": ["openai"], "allow_fallbacks": False},
                     "usage": {"include": True}}
                    if model.startswith("openai/") else
                    # non-OpenAI models (e.g. LLM judges): provider default, no reasoning override
                    {"usage": {"include": True}}
                ),
                temperature=None if model.startswith("openai/") else 0,
            )
            text = ""
            if getattr(resp, "choices", None):
                text = (resp.choices[0].message.content or "").strip()
            rec.update(_usage_fields(resp))
            rec.update(ts=datetime.now(timezone.utc).isoformat(),
                       latency_s=round(time.time() - t0, 2),
                       gen_id=getattr(resp, "id", None),
                       provider=getattr(resp, "provider", None))
            if not text:
                last_err = "empty response"
                rec.update(status="empty")
                _log(rec)
            else:
                rec.update(status="ok", response=text)
                _log(rec)
                return text
        except APIStatusError as e:
            code = getattr(e, "status_code", None)
            last_err = f"HTTP {code}: {str(e)[:300]}"
            rec.update(ts=datetime.now(timezone.utc).isoformat(), status="error",
                       http=code, error=last_err, latency_s=round(time.time() - t0, 2))
            _log(rec)
            if _is_fatal_status(code) and not isinstance(e, RateLimitError):
                raise LLMFatalError(last_err) from e
        except (APIConnectionError, APITimeoutError) as e:
            last_err = f"{type(e).__name__}: {str(e)[:300]}"
            rec.update(ts=datetime.now(timezone.utc).isoformat(), status="error",
                       error=last_err, latency_s=round(time.time() - t0, 2))
            _log(rec)
        except LLMFatalError:
            raise
        except Exception as e:  # unexpected (parsing etc.) — treat as transient
            last_err = f"{type(e).__name__}: {str(e)[:300]}"
            rec.update(ts=datetime.now(timezone.utc).isoformat(), status="error",
                       error=last_err, latency_s=round(time.time() - t0, 2))
            _log(rec)

        if attempt < max_retries:
            sleep = min(delay, 120.0) * (1 + 0.25 * random.random())
            print(f"[LLM] {last_err} — retry {attempt}/{max_retries} in {sleep:.0f}s",
                  file=sys.stderr)
            time.sleep(sleep)
            delay *= 2

    raise LLMCallError(f"failed after {max_retries} attempts: {last_err}")


def safe_completion(system_prompt: str, user_prompt: str, model: str | None = None) -> str | None:
    """Like responses_completion, but returns None on transient failure (fatal still raises)."""
    try:
        return responses_completion(system_prompt, user_prompt, model=model)
    except LLMCallError as e:
        print(f"[LLM] giving up on item: {e}", file=sys.stderr)
        return None


llm_completion = responses_completion
