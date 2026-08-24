"""
llm_client.py — Step 1: Unified LLM client setup with retry/backoff.

Selects a provider (Groq -> OpenAI -> Mistral) based on whichever API key
is present in the environment, and exposes a shared `client`, `MODEL`, and
a `call_with_retry` helper so transient API errors (rate limits, timeouts,
dropped connections) don't crash a long-running multi-agent debate run.

FIX 26 (CRITICAL): added call_with_retry exponential backoff wrapper.
agent.py now wraps every chat-completion call with this.
"""

import os
import time
from pathlib import Path
from typing import Optional
from openai import OpenAI
from dotenv import load_dotenv

# Bulletproof Windows Path Resolution: Forcefully look up the absolute parent directory path
env_path = Path(__file__).resolve().parent / '.env'
load_dotenv(dotenv_path=env_path)


def get_client():
    groq_key = os.getenv("GROQ_API_KEY")
    openai_key = os.getenv("OPENAI_API_KEY")
    mistral_key = os.getenv("MISTRAL_API_KEY")

    if groq_key:
        return OpenAI(
            api_key=groq_key,
            base_url="https://api.groq.com/openai/v1"
        ), "llama-3.1-8b-instant"
    elif openai_key:
        return OpenAI(api_key=openai_key), "gpt-4o-mini"
    elif mistral_key:
        return OpenAI(
            api_key=mistral_key,
            base_url="https://api.mistral.ai/v1"
        ), "mistral-small-2506"
    else:
        raise ValueError("No API key found. Check your .env file.")


client, MODEL = get_client()
print(f"Using model: {MODEL}")


def call_with_retry(fn, retries: int = 5, backoff: float = 2.0):
    """
    Wrap a zero-argument callable (typically `lambda: client.chat.completions.create(...)`)
    with exponential backoff retry.

    Prevents a single transient API error (rate limit, timeout, connection
    reset) from crashing a long evaluation run (e.g. 50 questions x 5 seeds
    x 5 topologies x 8 agents x several rounds).
    """
    last_exc: Optional[Exception] = None
    for attempt in range(retries):
        try:
            return fn()
        except Exception as e:
            last_exc = e
            if attempt == retries - 1:
                raise
            wait = backoff ** attempt
            print(f"  [API] Error: {e}. Retrying in {wait:.1f}s... (attempt {attempt + 1}/{retries})")
            time.sleep(wait)
    raise last_exc  # pragma: no cover