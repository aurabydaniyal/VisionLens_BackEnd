"""Upstash Redis client with TTLCache circuit-breaker fallback, 90s cache, OTP & 10s-bucket Lite quota."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from cachetools import TTLCache
import redis.asyncio as aioredis

from app.core.config import get_settings

logger = logging.getLogger(__name__)


def utc_date_str() -> str:
    """Current UTC date key YYYY-MM-DD for Lite daily quotas."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def seconds_until_utc_midnight() -> int:
    """Remaining seconds until next UTC midnight (minimum 1)."""
    now = datetime.now(timezone.utc)
    tomorrow = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    return max(1, int((tomorrow - now).total_seconds()))


class RedisCacheManager:
    """Resilient Upstash Redis wrapper with seamless in-process TTLCache fallback.

    Provides:
    - Per-user 60-120s (default 90s) vision frame cache (`cache:vision:{user_id}:{hash}`)
    - Translation cache (`cache:trans:{target_lang}:{hash}`)
    - 40s Email-OTP storage with max 5 wrong attempts + rate limiting (3 req / 15 min)
    - Plus upgrade attempt rate limiting (5 attempts / 15 min)
    - Concurrency-safe 10-second bucketed Lite quota metering (`quota:lite:{user_id}:{YYYY-MM-DD}`)
    """

    def __init__(self) -> None:
        self._client: Optional[aioredis.Redis] = None
        self._lock = asyncio.Lock()
        self._circuit_open_until: float = 0.0
        self._consecutive_failures: int = 0
        self._failure_threshold: int = 3
        self._recovery_seconds: float = 30.0

        # Dedicated bounded in-memory TTL stores when Redis is unavailable or unconfigured
        self._vision_fallback: TTLCache[str, str] = TTLCache(maxsize=512, ttl=90)
        self._trans_fallback: TTLCache[str, str] = TTLCache(maxsize=2048, ttl=3600)
        self._kv_fallback: dict[str, tuple[str, float]] = {}

    async def connect(self) -> None:
        """Initialize Upstash Redis connection if REDIS_URL is configured."""
        settings = get_settings()
        self._vision_fallback = TTLCache(maxsize=512, ttl=settings.VISION_CACHE_TTL_SECONDS)

        redis_url = (settings.REDIS_URL or "").strip()
        if not redis_url or "[password]" in redis_url or "[endpoint]" in redis_url:
            logger.info("REDIS_URL not configured; using in-process TTLCache fallback.")
            self._client = None
            return

        # Upstash Redis requires TLS (`rediss://`); auto-upgrade if `redis://` was supplied
        if redis_url.startswith("redis://") and "upstash.io" in redis_url.lower():
            redis_url = "rediss://" + redis_url[len("redis://") :]

        try:
            self._client = aioredis.from_url(
                redis_url,
                encoding="utf-8",
                decode_responses=True,
                socket_connect_timeout=3.5,
                socket_timeout=3.5,
                retry_on_timeout=False,
            )
            await self._client.ping()
            self._consecutive_failures = 0
            self._circuit_open_until = 0.0
            logger.info("Connected to Upstash Redis successfully.")
        except Exception as exc:
            logger.warning("Redis unavailable at startup (%s: %s); falling back to TTLCache.", type(exc).__name__, exc)
            self._consecutive_failures = self._failure_threshold
            self._circuit_open_until = time.monotonic() + self._recovery_seconds

    async def close(self) -> None:
        if self._client is not None:
            try:
                await self._client.aclose()
            except Exception:
                pass
            self._client = None

    def _redis_available(self) -> bool:
        if self._client is None:
            return False
        if time.monotonic() < self._circuit_open_until:
            return False
        return True

    def _record_failure(self) -> None:
        self._consecutive_failures += 1
        if self._consecutive_failures >= self._failure_threshold:
            self._circuit_open_until = time.monotonic() + self._recovery_seconds

    def _record_success(self) -> None:
        self._consecutive_failures = 0
        self._circuit_open_until = 0.0

    def _purge_expired_local(self) -> None:
        now = time.monotonic()
        expired = [k for k, (_, exp) in self._kv_fallback.items() if exp <= now]
        for k in expired:
            self._kv_fallback.pop(k, None)

    async def get_raw(self, key: str) -> Optional[str]:
        if self._redis_available():
            try:
                val = await self._client.get(key)  # type: ignore[union-attr]
                self._record_success()
                if val is not None:
                    return val
            except Exception:
                self._record_failure()

        async with self._lock:
            entry = self._kv_fallback.get(key)
            if entry is None:
                return None
            val, exp = entry
            if exp <= time.monotonic():
                self._kv_fallback.pop(key, None)
                return None
            return val

    async def set_raw(self, key: str, value: str, ttl_seconds: int) -> None:
        if self._redis_available():
            try:
                await self._client.set(key, value, ex=ttl_seconds)  # type: ignore[union-attr]
                self._record_success()
                return
            except Exception:
                self._record_failure()

        async with self._lock:
            self._purge_expired_local()
            self._kv_fallback[key] = (value, time.monotonic() + ttl_seconds)

    async def set_nx_ex(self, key: str, value: str, ttl_seconds: int) -> bool:
        """Atomically set key with TTL only if it does not exist."""
        if self._redis_available():
            try:
                result = await self._client.set(key, value, ex=ttl_seconds, nx=True)  # type: ignore[union-attr]
                self._record_success()
                return bool(result)
            except Exception:
                self._record_failure()

        async with self._lock:
            now = time.monotonic()
            existing = self._kv_fallback.get(key)
            if existing is not None and existing[1] > now:
                return False
            self._kv_fallback[key] = (value, now + ttl_seconds)
            return True

    async def delete_key(self, key: str) -> None:
        if self._redis_available():
            try:
                await self._client.delete(key)  # type: ignore[union-attr]
                self._record_success()
            except Exception:
                self._record_failure()

        async with self._lock:
            self._kv_fallback.pop(key, None)

    async def incr_with_ttl(self, key: str, amount: int, ttl_seconds: int) -> int:
        """Atomically increment an integer counter and ensure TTL is applied."""
        if self._redis_available():
            try:
                pipe = self._client.pipeline()  # type: ignore[union-attr]
                pipe.incrby(key, amount)
                pipe.expire(key, ttl_seconds, nx=True)
                results = await pipe.execute()
                self._record_success()
                return int(results[0])
            except Exception:
                self._record_failure()

        async with self._lock:
            now = time.monotonic()
            entry = self._kv_fallback.get(key)
            if entry is None or entry[1] <= now:
                new_val = amount
                exp = now + ttl_seconds
            else:
                new_val = int(entry[0]) + amount
                exp = entry[1]
            self._kv_fallback[key] = (str(new_val), exp)
            return new_val

    # --- Per-User Short-Lived Vision Cache (60-120s, default 90s) ---

    async def get_vision_cache(self, user_id: str, frame_hash: str) -> Optional[dict[str, Any]]:
        key = f"cache:vision:{user_id}:{frame_hash}"
        if self._redis_available():
            try:
                raw = await self._client.get(key)  # type: ignore[union-attr]
                self._record_success()
                if raw:
                    return json.loads(raw)
                return None
            except Exception:
                self._record_failure()

        async with self._lock:
            raw = self._vision_fallback.get(key)
            return json.loads(raw) if raw else None

    async def set_vision_cache(self, user_id: str, frame_hash: str, payload: dict[str, Any]) -> None:
        settings = get_settings()
        key = f"cache:vision:{user_id}:{frame_hash}"
        serialized = json.dumps(payload, ensure_ascii=False)
        if self._redis_available():
            try:
                await self._client.set(key, serialized, ex=settings.VISION_CACHE_TTL_SECONDS)  # type: ignore[union-attr]
                self._record_success()
                return
            except Exception:
                self._record_failure()

        async with self._lock:
            self._vision_fallback[key] = serialized

    # --- Translation Cache ---

    async def get_translation_cache(self, target_lang: str, text_hash: str) -> Optional[str]:
        key = f"cache:trans:{target_lang}:{text_hash}"
        if self._redis_available():
            try:
                val = await self._client.get(key)  # type: ignore[union-attr]
                self._record_success()
                return val
            except Exception:
                self._record_failure()

        async with self._lock:
            return self._trans_fallback.get(key)

    async def set_translation_cache(self, target_lang: str, text_hash: str, translated: str) -> None:
        key = f"cache:trans:{target_lang}:{text_hash}"
        if self._redis_available():
            try:
                await self._client.set(key, translated, ex=3600)  # type: ignore[union-attr]
                self._record_success()
                return
            except Exception:
                self._record_failure()

        async with self._lock:
            self._trans_fallback[key] = translated

    # --- Short-Lived Ephemeral Session Image Context (10 min RAM/Redis for multi-turn image Q&A) ---

    async def set_session_image_cache(
        self, user_id: str, session_id: str, image_b64: str, mime_type: str, ttl_seconds: int = 600
    ) -> None:
        key = f"lensy:img:{user_id}:{session_id}"
        payload = json.dumps({"b64": image_b64, "mime": mime_type})
        await self.set_raw(key, payload, ttl_seconds)

    async def get_session_image_cache(
        self, user_id: str, session_id: str
    ) -> Optional[tuple[str, str]]:
        raw = await self.get_raw(f"lensy:img:{user_id}:{session_id}")
        if not raw:
            return None
        try:
            data = json.loads(raw)
            b64 = str(data.get("b64") or "")
            mime = str(data.get("mime") or "image/jpeg")
            if b64:
                return b64, mime
        except Exception:
            pass
        return None

    # --- 40s OTP Storage & Verification Attempts ---

    async def store_otp(self, email: str, otp_hash: str, ttl_seconds: int) -> None:
        key = f"otp:data:{email}"
        payload = json.dumps({"hash": otp_hash, "attempts": 0, "max_attempts": 5})
        await self.set_raw(key, payload, ttl_seconds)

    async def get_otp_record(self, email: str) -> Optional[dict[str, Any]]:
        raw = await self.get_raw(f"otp:data:{email}")
        if not raw:
            return None
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return None

    async def increment_otp_attempts(self, email: str) -> int:
        """Increment failed OTP attempt counter, invalidating OTP once 5 attempts reached."""
        key = f"otp:data:{email}"
        record = await self.get_otp_record(email)
        if not record:
            return 5
        attempts = int(record.get("attempts", 0)) + 1
        max_attempts = int(record.get("max_attempts", 5))
        if attempts >= max_attempts:
            await self.delete_key(key)
            return attempts

        record["attempts"] = attempts
        # Preserve remaining short window
        settings = get_settings()
        await self.set_raw(key, json.dumps(record), settings.OTP_EXPIRE_SECONDS)
        return attempts

    async def clear_otp(self, email: str) -> None:
        await self.delete_key(f"otp:data:{email}")

    # --- Rate Limiting ---

    async def check_and_increment_rate_limit(
        self, scope_key: str, limit: int, window_seconds: int
    ) -> tuple[bool, int]:
        """Returns (allowed, current_count) for sliding/fixed window rate limits."""
        count = await self.incr_with_ttl(scope_key, 1, window_seconds)
        return count <= limit, count

    # --- Deterministic 10-Second Bucketed Lite Quota ---

    async def get_lite_quota_used(self, user_id: str) -> int:
        key = f"quota:lite:{user_id}:{utc_date_str()}"
        raw = await self.get_raw(key)
        try:
            return int(raw) if raw is not None else 0
        except ValueError:
            return 0

    async def meter_lite_quota(
        self,
        user_id: str,
        now_timestamp: Optional[float] = None,
    ) -> tuple[bool, int, int]:
        """Enforce and bill Lite 10-second active camera processing buckets.

        Returns `(allowed, used_seconds, retry_after_seconds)`.
        - Checks current UTC-day usage against 600s limit before billing.
        - Computes `bucket = int(now // 10)` and atomically claims
          `quota:bucket:{user_id}:{bucket}` (`TTL = 10s`) via `SET NX EX 10`.
        - Only increments `quota:lite:{user_id}:{YYYY-MM-DD}` (`TTL = 86400s`) by 10
          if this 10-second bucket has not been billed yet.
        """
        settings = get_settings()
        limit = settings.LITE_DAILY_QUOTA_SECONDS
        bucket_size = settings.LITE_QUOTA_BUCKET_SECONDS

        used = await self.get_lite_quota_used(user_id)
        if used >= limit:
            return False, used, seconds_until_utc_midnight()

        ts = time.time() if now_timestamp is None else now_timestamp
        bucket = int(ts // bucket_size)
        bucket_key = f"quota:bucket:{user_id}:{bucket}"
        claimed = await self.set_nx_ex(bucket_key, "1", bucket_size)
        if claimed:
            quota_key = f"quota:lite:{user_id}:{utc_date_str()}"
            used = await self.incr_with_ttl(quota_key, bucket_size, 86400)

        return True, min(used, limit), 0

    async def reset_local_state_for_tests(self) -> None:
        """Clear in-memory fallback caches during automated test runs."""
        async with self._lock:
            self._vision_fallback.clear()
            self._trans_fallback.clear()
            self._kv_fallback.clear()


redis_manager = RedisCacheManager()
