"""Multimodal LLM gateway: Groq (text/RAG), Cloudflare Workers AI via OpenAI SDK (vision), & Gemini fallback."""

from __future__ import annotations

import asyncio
import base64
import logging
import time
from typing import Any, Optional

from app.core.config import get_settings

logger = logging.getLogger(__name__)

# Text / RAG Q&A models (Groq primary -> Gemini fallback)
GROQ_PRIMARY_MODEL = "openai/gpt-oss-120b"
GROQ_FALLBACK_MODEL = "openai/gpt-oss-20b"
GEMINI_MODEL = "gemini-2.5-flash"

# Multimodal Vision models (Cloudflare Workers AI primary via OpenAI SDK -> Gemini -> Groq fallback)
CLOUDFLARE_VISION_PRIMARY = "@cf/google/gemma-4-26b-a4b-it"
CLOUDFLARE_VISION_FALLBACK = "@cf/meta/llama-3.2-11b-vision-instruct"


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
    """Unified async gateway:
    - Text / PDF & DOCX RAG Q&A: Groq (primary) -> Gemini 2.5 Flash (fallback)
    - Image Vision Q&A: Cloudflare Workers AI via OpenAI SDK
      (`@cf/google/gemma-4-26b-a4b-it` -> `@cf/meta/llama-3.2-11b-vision-instruct`)
      -> Gemini 2.5 Flash (fallback) -> Groq text/OCR fallback
    """

    def __init__(self) -> None:
        self._groq_cb = ProviderCircuitBreaker()
        self._gemini_cb = ProviderCircuitBreaker()
        self._cloudflare_cb = ProviderCircuitBreaker()

    def _has_groq(self) -> bool:
        key = (get_settings().GROQ_API_KEY or "").strip()
        return bool(key and not key.endswith("..."))

    def _has_gemini(self) -> bool:
        key = (get_settings().GEMINI_API_KEY or "").strip()
        return bool(key and not key.endswith("..."))

    def _has_cloudflare(self) -> bool:
        settings = get_settings()
        acc = (settings.CLOUDFLARE_ACCOUNT_ID or "").strip()
        tok = (settings.CLOUDFLARE_API_TOKEN or "").strip()
        return bool(acc and tok and not acc.endswith("...") and not tok.endswith("..."))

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
        client = AsyncGroq(api_key=settings.GROQ_API_KEY, timeout=14.0)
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
                    timeout=16.0,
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
            text = await asyncio.wait_for(asyncio.to_thread(_sync_call), timeout=16.0)
            if text:
                self._gemini_cb.record_success()
                return text
        except Exception as exc:
            logger.warning("Gemini text call failed: %s", type(exc).__name__)
            self._gemini_cb.record_failure()
        return None

    async def _call_cloudflare_vision(
        self,
        system_prompt: str,
        user_prompt: str,
        image_bytes: bytes,
        mime_type: str = "image/jpeg",
        max_tokens: int = 768,
        history_messages: Optional[list[dict[str, str]]] = None,
    ) -> Optional[str]:
        """Run Cloudflare Workers AI multimodal vision via standard OpenAI SDK with base64 data URI."""
        if not self._has_cloudflare() or not self._cloudflare_cb.is_available():
            return None

        try:
            from openai import AsyncOpenAI
        except ImportError:
            logger.warning("openai package not installed; skipping Cloudflare Workers AI vision.")
            return None

        settings = get_settings()
        base_url = (
            f"https://api.cloudflare.com/client/v4/accounts/"
            f"{settings.CLOUDFLARE_ACCOUNT_ID.strip()}/ai/v1"
        )
        b64_data = base64.b64encode(image_bytes).decode("ascii")
        safe_mime = mime_type if mime_type.startswith("image/") else "image/jpeg"
        data_uri = f"data:{safe_mime};base64,{b64_data}"

        # Build OpenAI-format multimodal message list preserving multi-turn conversation history
        messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        if history_messages:
            for turn in history_messages[-8:]:
                role = "assistant" if turn.get("role") == "assistant" else "user"
                text_val = (turn.get("content") or "").strip()
                if text_val:
                    messages.append({"role": role, "content": text_val})

        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_prompt},
                    {"type": "image_url", "image_url": {"url": data_uri}},
                ],
            }
        )

        client = AsyncOpenAI(
            api_key=settings.CLOUDFLARE_API_TOKEN.strip(),
            base_url=base_url,
            timeout=20.0,
        )

        try:
            for model_name in (CLOUDFLARE_VISION_PRIMARY, CLOUDFLARE_VISION_FALLBACK):
                try:
                    completion = await asyncio.wait_for(
                        client.chat.completions.create(
                            model=model_name,
                            messages=messages,  # type: ignore[arg-type]
                            max_tokens=max(256, max_tokens),
                            temperature=0.2,
                        ),
                        timeout=22.0,
                    )
                    content = (completion.choices[0].message.content or "").strip()
                    if content:
                        self._cloudflare_cb.record_success()
                        return content
                except Exception as exc:
                    logger.warning(
                        "Cloudflare Workers AI vision failed (model=%s, err=%s).",
                        model_name,
                        type(exc).__name__,
                    )
                    continue
        finally:
            try:
                await client.close()
            except Exception:
                pass

        self._cloudflare_cb.record_failure()
        return None

    async def _call_gemini_vision(
        self,
        system_prompt: str,
        user_prompt: str,
        image_bytes: bytes,
        mime_type: str = "image/jpeg",
        max_tokens: int = 768,
        history_messages: Optional[list[dict[str, str]]] = None,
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
            prompt_text = user_prompt
            if history_messages:
                hist_lines = [
                    f"{'User' if m.get('role') == 'user' else 'Lensy AI'}: {m.get('content', '')}"
                    for m in history_messages[-6:]
                    if m.get("content")
                ]
                if hist_lines:
                    prompt_text = (
                        "Previous conversation:\n"
                        + "\n".join(hist_lines)
                        + f"\n\nCurrent question about the image:\n{user_prompt}"
                    )

            resp = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=[image_part, prompt_text],
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    max_output_tokens=max(256, max_tokens),
                    temperature=0.2,
                ),
            )
            return (resp.text or "").strip() or None

        try:
            text = await asyncio.wait_for(asyncio.to_thread(_sync_vision), timeout=18.0)
            if text:
                self._gemini_cb.record_success()
                return text
        except Exception as exc:
            logger.warning("Gemini vision call failed: %s", type(exc).__name__)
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
        """Execute LLM text / RAG generation: Groq primary -> Gemini fallback."""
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
        max_tokens: int = 768,
        history_messages: Optional[list[dict[str, str]]] = None,
    ) -> Optional[str]:
        """Execute multimodal vision: Cloudflare Workers AI -> Gemini 2.5 Flash -> Groq fallback."""
        # 1. Primary: Cloudflare Workers AI via OpenAI SDK (@cf/google/gemma-4-26b-a4b-it -> llama-3.2-11b-vision)
        out = await self._call_cloudflare_vision(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            image_bytes=image_bytes,
            mime_type=mime_type,
            max_tokens=max_tokens,
            history_messages=history_messages,
        )
        if out:
            return out

        # 2. Fallback 1: Google Gemini 2.5 Flash multimodal vision
        out = await self._call_gemini_vision(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            image_bytes=image_bytes,
            mime_type=mime_type,
            max_tokens=max_tokens,
            history_messages=history_messages,
        )
        if out:
            return out

        # 3. Fallback 2: If both vision APIs are temporarily unavailable, attempt OCR text + Groq
        try:
            from app.services.ocr_service import extract_text_blocks

            blocks = await extract_text_blocks(image_bytes, 640, 480, allow_gemini_fallback=False)
            ocr_text = "\n".join(b.text for b in blocks if b.text).strip()
            if ocr_text:
                fallback_msgs = [*(history_messages or [])[-4:]]
                fallback_msgs.append(
                    {
                        "role": "user",
                        "content": (
                            f"{user_prompt}\n\n[Extracted visible text from the attached image]:\n{ocr_text[:2500]}"
                        ),
                    }
                )
                return await self._call_groq_text(
                    system_prompt=system_prompt,
                    messages=fallback_msgs,
                    max_tokens=max_tokens,
                    temperature=0.2,
                )
        except Exception:
            pass

        return None

    def status_summary(self) -> dict[str, Any]:
        return {
            "cloudflare_vision_configured": self._has_cloudflare(),
            "cloudflare_vision_available": self._cloudflare_cb.is_available(),
            "groq_configured": self._has_groq(),
            "groq_available": self._groq_cb.is_available(),
            "gemini_configured": self._has_gemini(),
            "gemini_available": self._gemini_cb.is_available(),
        }


llm_service = LLMService()
