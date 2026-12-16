"""Chat model with automatic fallback.

Gemini is the primary model. If it errors out (rate limit, quota, 5xx, timeout) the
same request goes to a local model through Ollama. Which model actually answered is
kept in the response metadata, so it shows up in traces and in eval results.
"""

import logging

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama

from agent.config import Settings

log = logging.getLogger(__name__)


def primary_llm(cfg: Settings) -> BaseChatModel:
    return ChatGoogleGenerativeAI(
        model=cfg.primary_model,
        temperature=cfg.temperature,
        timeout=cfg.llm_timeout_s,
        max_retries=1,  # retries are ours to control, fail fast and fall back
    )


def fallback_llm(cfg: Settings) -> BaseChatModel:
    return ChatOllama(
        model=cfg.fallback_model, base_url=cfg.ollama_url, temperature=cfg.temperature
    )


def build_llm(cfg: Settings, tools: list | None = None) -> Runnable:
    primary, fallback = primary_llm(cfg), fallback_llm(cfg)
    if tools:
        primary, fallback = primary.bind_tools(tools), fallback.bind_tools(tools)
    return primary.with_fallbacks([fallback])


def answered_by(message) -> str:
    meta = getattr(message, "response_metadata", {}) or {}
    return meta.get("model_name") or meta.get("model") or "unknown"
