import itertools
import json
import threading

import groq
import logfire
import openai
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI

from src.config.config import settings

# Errors that mean "this key/account/gateway is unavailable".
# Auth and validation errors are not included: they should fail loudly.
_RETRYABLE = (
    groq.RateLimitError,
    groq.APIConnectionError,
    groq.InternalServerError,
    groq.APITimeoutError,
    openai.RateLimitError,
    openai.APIConnectionError,
    openai.InternalServerError,
    openai.APITimeoutError,
)

# ---------- direct Groq (last-resort fallback) ----------
_GROQ_KEYS = [
    k
    for k in (
        settings.GROQ_API_KEY_1,
        settings.GROQ_API_KEY_2,
        settings.GROQ_API_KEY_3,
        settings.GROQ_API_KEY_4,
    )
    if k
]
_key_cycle = itertools.cycle(_GROQ_KEYS) if _GROQ_KEYS else None
_key_lock = threading.Lock()

# ---------- Cloudflare aliases (Groq keys stored in the gateway) ----------
_ALIASES = [
    a
    for a in (
        settings.GROQ_SLUG,
        settings.GROQ_SLUG_2,
        settings.GROQ_SLUG_3,
        settings.GROQ_SLUG_4,
    )
    if a
]
_alias_cycle = itertools.cycle(_ALIASES) if _ALIASES else None
_alias_lock = threading.Lock()

_CF_BASE_URL = (
    f"https://gateway.ai.cloudflare.com/v1/"
    f"{settings.CF_ACCOUNT_ID}/{settings.CF_GATEWAY_ID}/compat"
)


def _resolve(feature: str, model):
    m = model or (
        settings.GROQ_MODEL_PLANNER if feature == "planner" else settings.GROQ_MODEL
    )
    max_tok = 150 if feature == "planner" else 950
    return m, max_tok


def _direct_groq(model: str, max_tok: int):
    """Direct Groq call. Starts on the next key, falls to the others on 429/5xx."""
    if not _GROQ_KEYS:
        raise RuntimeError("No Groq API key configured. Set GROQ_API_KEY_1..4 in .env.")

    with _key_lock:
        first = next(_key_cycle)

    def build(key: str) -> ChatGroq:
        return ChatGroq(
            api_key=key,
            model=model,
            temperature=0,
            max_tokens=max_tok,
            max_retries=2,
            timeout=60,
        )

    llm = build(first)
    others = [build(k) for k in _GROQ_KEYS if k != first]
    if others:
        llm = llm.with_fallbacks(others, exceptions_to_handle=_RETRYABLE)
    return llm


def _cloudflare(feature: str, model: str, max_tok: int):
    """Cloudflare AI Gateway. Each alias is a Groq key stored in the gateway."""
    with _alias_lock:
        first = next(_alias_cycle)
    ordered = [first] + [a for a in _ALIASES if a != first]

    def build(alias: str) -> ChatOpenAI:
        return ChatOpenAI(
            api_key=settings.CF_API_TOKEN,  # Cloudflare token (stored-key / BYOK mode)
            base_url=_CF_BASE_URL,
            model=f"groq/{model}",  # provider/model format
            temperature=0,
            max_tokens=max_tok,
            max_retries=1,
            timeout=60,
            default_headers={
                "cf-aig-byok-alias": alias,
                "cf-aig-cache-ttl": "3600",  # cache identical requests for 1 hour
                "cf-aig-metadata": json.dumps(
                    {"feature": feature, "environment": settings.APP_ENV}
                ),
            },
        )

    logfire.info(f"LLM via Cloudflare: feature={feature} alias={first} model={model}")
    llm = build(ordered[0])
    others = [build(a) for a in ordered[1:]]
    return llm.with_fallbacks(others, exceptions_to_handle=_RETRYABLE)


def get_langchain_llm(feature: str = "rag", model: str = None):
    m, max_tok = _resolve(feature, model)

    if not (settings.USE_CLOUDFLARE and _ALIASES and settings.CF_API_TOKEN):
        logfire.info(f"LLM direct Groq: feature={feature} model={m}")
        return _direct_groq(m, max_tok)

    # Cloudflare first; if the gateway itself is unavailable, fall back to direct Groq.
    return _cloudflare(feature, m, max_tok).with_fallbacks(
        [_direct_groq(m, max_tok)], exceptions_to_handle=_RETRYABLE
    )


def extract_cache_status(response) -> str:
    for attr in ("_raw_response", "_response", "_http_response"):
        raw = getattr(response, attr, None)
        if raw is not None:
            status = getattr(raw, "headers", {}).get("cf-aig-cache-status", "")
            if status:
                return status.upper()
    return "MISS"
