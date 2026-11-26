"""Groq + Gemini 2.5 Flash multimodal LLM client with circuit-breaker failover."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Optional

from app.core.config import get_settings

logger = logging.getLogger(__name__)

GROQ_PRIMARY_MODEL = "openai/gpt-oss-120b"
GROQ_FALLBACK_MODEL = "openai/gpt-oss-20b"
GEMINI_MODEL = "gemini-2.5-flash"


class ProviderCircuitBreaker:
    """Lightweight per-provider circuit breaker to avoid cascading timeouts."""

    def __init__(self, failure_threshold: int = 3, cooldown_seconds: float = 30.0) -> None:
        self.failure_threshold = failure_threshold
        self.cooldown_seconds = cooldown_seconds
        self._failures = 0
        self._open_until = 0.0

    def is_available(self) -> bool:
        return time.monotonic() >= self._open_until

    def record_success(self) -> None:
        self._failures = 0
        self._open_until = 0.0

    def record_failure(self) -> None:
        self._failures += 1
        if self._failures >= self.failure_threshold:
            self._open_until = time.monotonic() + self.cooldown_seconds


class LLMService:
    """Unified async gateway to Groq (primary text/RAG) and Gemini 2.5 Flash (fallback + vision)."""

    def __init__(self) -> None:
        self._groq_cb = ProviderCircuitBreaker()
        self._gemini_cb = ProviderCircuitBreaker()

    def _has_groq(self) -> bool:
        key = (get_settings().GROQ_API_KEY or "").strip()
        return bool(key and not key.endswith("..."))

    def _has_gemini(self) -> bool:
        key = (get_settings().GEMINI_API_KEY or "").strip()
        return bool(key and not key.endswith("..."))

    async def _call_groq_text(
        self,
        system_prompt: str,
        messages: list[dict[str, str]],
        max_tokens: int = 768,
        temperature: float = 0.25,
    ) -> Optional[str]:
        if not self._has_groq() or not self._groq_cb.is_available():
            return None

        try:
            from groq import AsyncGroq
        except ImportError:
            return None

        settings = get_settings()
        client = AsyncGroq(api_key=settings.GROQ_API_KEY, timeout=12.0)
        full_messages = [{"role": "system", "content": system_prompt}, *messages]

        for model_name in (GROQ_PRIMARY_MODEL, GROQ_FALLBACK_MODEL):
            try:
                effective_max_tokens = max(256, max_tokens)
                completion = await asyncio.wait_for(
                    client.chat.completions.create(
                        model=model_name,
                        messages=full_messages,  # type: ignore[arg-type]
                        max_tokens=effective_max_tokens,
                        temperature=temperature,
                    ),
                    timeout=14.0,
                )
                content = (completion.choices[0].message.content or "").strip()
                if content:
                    self._groq_cb.record_success()
                    return content
            except Exception as exc:
                logger.warning("Groq call failed (model=%s, err=%s).", model_name, type(exc).__name__)
                continue

        self._groq_cb.record_failure()
        return None

    async def _call_gemini_text(
        self,
        system_prompt: str,
        messages: list[dict[str, str]],
        max_tokens: int = 768,
        temperature: float = 0.25,
    ) -> Optional[str]:
        if not self._has_gemini() or not self._gemini_cb.is_available():
            return None

        try:
            from google import genai
            from google.genai import types
        except ImportError:
            return None

        settings = get_settings()

        def _sync_call() -> Optional[str]:
            client = genai.Client(
                api_key=settings.GEMINI_API_KEY,
                http_options=types.HttpOptions(api_version="v1beta"),
            )
            prompt_lines = []
            for m in messages:
                role_label = "User" if m.get("role") == "user" else "Lensy AI"
                prompt_lines.append(f"{role_label}: {m.get('content', '')}")
            combined = "\n".join(prompt_lines)
            resp = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=combined,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    max_output_tokens=max(256, max_tokens),
                    temperature=temperature,
                ),
            )
            return (resp.text or "").strip() or None

        try:
            text = await asyncio.wait_for(asyncio.to_thread(_sync_call), timeout=15.0)
            if text:
                self._gemini_cb.record_success()
                return text
        except Exception as exc:
            logger.warning("Gemini text call failed: %s", type(exc).__name__)
            self._gemini_cb.record_failure()
        return None

    async def generate_text(
        self,
        system_prompt: str,
        messages: list[dict[str, str]],
        max_tokens: int = 768,
        temperature: float = 0.25,
        prefer_gemini: bool = False,
    ) -> Optional[str]:
        """Execute LLM text generation with circuit-breaker failover."""
        if prefer_gemini:
            out = await self._call_gemini_text(system_prompt, messages, max_tokens, temperature)
            if out:
                return out
            return await self._call_groq_text(system_prompt, messages, max_tokens, temperature)

        out = await self._call_groq_text(system_prompt, messages, max_tokens, temperature)
        if out:
            return out
        return await self._call_gemini_text(system_prompt, messages, max_tokens, temperature)

    async def generate_vision(
        self,
        system_prompt: str,
        user_prompt: str,
        image_bytes: bytes,
        mime_type: str = "image/jpeg",
        max_tokens: int = 600,
    ) -> Optional[str]:
        """Run Gemini 2.5 Flash multimodal vision over ephemeral RAM image bytes."""
        if not self._has_gemini() or not self._gemini_cb.is_available():
            return None

        try:
            from google import genai
            from google.genai import types
        except ImportError:
            return None

        settings = get_settings()

        def _sync_vision() -> Optional[str]:
            client = genai.Client(
                api_key=settings.GEMINI_API_KEY,
                http_options=types.HttpOptions(api_version="v1beta"),
            )
            image_part = types.Part.from_bytes(data=image_bytes, mime_type=mime_type)
            resp = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=[image_part, user_prompt],
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    max_output_tokens=max_tokens,
                    temperature=0.2,
                ),
            )
            return (resp.text or "").strip() or None

        try:
            text = await asyncio.wait_for(asyncio.to_thread(_sync_vision), timeout=16.0)
            if text:
                self._gemini_cb.record_success()
                return text
        except Exception as exc:
            logger.warning("Gemini vision call failed: %s", type(exc).__name__)
            self._gemini_cb.record_failure()
        return None

    def status_summary(self) -> dict[str, Any]:
        return {
            "groq_configured": self._has_groq(),
            "groq_available": self._groq_cb.is_available(),
            "gemini_configured": self._has_gemini(),
            "gemini_available": self._gemini_cb.is_available(),
        }


llm_service = LLMService()
