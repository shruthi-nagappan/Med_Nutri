"""
llm_client.py — Thin LLM wrapper supporting OpenAI and Anthropic.

Usage:
    from llm_client import chat
    response = chat("You are helpful.", "What foods have high protein?")
"""

import os
import logging
import httpx
from config import (
    LLM_PROVIDER, OPENAI_API_KEY, ANTHROPIC_API_KEY,
    OPENAI_MODEL_FAST, OPENAI_MODEL_STRONG,
    ANTHROPIC_MODEL_FAST, ANTHROPIC_MODEL_STRONG,
    LLM_TEMPERATURE, LLM_MAX_TOKENS
)

logger = logging.getLogger(__name__)


def chat(
    system_prompt: str,
    user_prompt: str,
    strong: bool = False,
    max_tokens: int = LLM_MAX_TOKENS,
    temperature: float = LLM_TEMPERATURE,
) -> str:
    """
    Send a chat message to the configured LLM and return the text response.

    Args:
        system_prompt: System/instruction prompt.
        user_prompt:   User message.
        strong:        If True, use the stronger (more expensive) model.
        max_tokens:    Maximum tokens in the response.
        temperature:   Sampling temperature (0.0 = deterministic).

    Returns:
        The model's text response as a string.
    """
    provider = LLM_PROVIDER.lower()

    if provider == "anthropic":
        return _chat_anthropic(system_prompt, user_prompt, strong, max_tokens, temperature)
    else:
        return _chat_openai(system_prompt, user_prompt, strong, max_tokens, temperature)


def _chat_openai(system_prompt, user_prompt, strong, max_tokens, temperature) -> str:
    import openai
    key = OPENAI_API_KEY or os.getenv("OPENAI_API_KEY", "")
    if not key:
        raise ValueError(
            "OPENAI_API_KEY not set. Add it to your .env file or environment."
        )
    client = openai.OpenAI(api_key=key)
    model = OPENAI_MODEL_STRONG if strong else OPENAI_MODEL_FAST
    logger.debug("OpenAI %s — prompt len %d", model, len(user_prompt))
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_prompt},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return resp.choices[0].message.content.strip()


def _chat_anthropic(system_prompt, user_prompt, strong, max_tokens, temperature) -> str:
    import anthropic
    key = ANTHROPIC_API_KEY or os.getenv("ANTHROPIC_API_KEY", "")
    if not key:
        raise ValueError(
            "ANTHROPIC_API_KEY not set. Add it to your .env file or environment."
        )
    client = anthropic.Anthropic(api_key=key, timeout=httpx.Timeout(45.0, connect=10.0))
    model = ANTHROPIC_MODEL_STRONG if strong else ANTHROPIC_MODEL_FAST
    logger.debug("Anthropic %s — prompt len %d", model, len(user_prompt))
    resp = client.messages.create(
        model=model,
        system=system_prompt,
        messages=[{"role": "user", "content": user_prompt}],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return resp.content[0].text.strip()
