"""FastAPI dependencies: structured APIError, 5-day JWT + token_version auth, Plus guard & Lite quota."""

from __future__ import annotations

from typing import Optional
from uuid import UUID

from fastapi import Depends, Header
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.database import get_db
from app.core.redis_client import redis_manager
from app.core.security import InvalidTokenError, decode_access_token
from app.models.tables import User
from app.schemas.auth import QuotaInfo, UserProfile
from app.services.localization import get_localized_message


class APIError(Exception):
    """Structured domain exception serialized as `{"detail", "code", "upgrade_required"}`."""

    def __init__(
        self,
        status_code: int,
        detail: str,
        code: str,
        upgrade_required: bool = False,
        headers: Optional[dict[str, str]] = None,
    ) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail
        self.code = code
        self.upgrade_required = upgrade_required
        self.headers = headers or {}


async def build_quota_info(user: User) -> QuotaInfo:
    settings = get_settings()
    if user.plan_tier == "plus":
        return QuotaInfo(
            used_seconds=0,
            limit_seconds=settings.LITE_DAILY_QUOTA_SECONDS,
            unlimited=True,
        )
    used = await redis_manager.get_lite_quota_used(str(user.id))
    return QuotaInfo(
        used_seconds=min(used, settings.LITE_DAILY_QUOTA_SECONDS),
        limit_seconds=settings.LITE_DAILY_QUOTA_SECONDS,
        unlimited=False,
    )


async def build_user_profile(user: User) -> UserProfile:
    settings = get_settings()
    quota = await build_quota_info(user)
    retention_days = (
        settings.PLUS_RETENTION_DAYS
        if user.plan_tier == "plus"
        else settings.LITE_RETENTION_DAYS
    )
    return UserProfile(
        id=user.id,
        email=user.email,
        username=user.username,
        country=user.country,
        gender=user.gender,
        plan_tier=user.plan_tier,  # type: ignore[arg-type]
        output_language=user.output_language,  # type: ignore[arg-type]
        voice_mode=user.voice_mode,  # type: ignore[arg-type]
        speaker_enabled=user.speaker_enabled,
        quota=quota,
        retention_days=retention_days,
    )


async def get_current_user(
    authorization: Optional[str] = Header(default=None),
    db: AsyncSession = Depends(get_db),
) -> User:
    """Authenticate Bearer JWT and verify `token_version` matches DB for instant logout revocation."""
    if not authorization or not authorization.lower().startswith("bearer "):
        raise APIError(
            status_code=401,
            detail=get_localized_message("unauthorized", "en"),
            code="UNAUTHORIZED",
        )

    token = authorization.split(" ", 1)[1].strip()
    try:
        payload = decode_access_token(token)
        user_id = UUID(str(payload["sub"]))
        token_ver = int(payload["ver"])
    except (InvalidTokenError, ValueError, KeyError):
        raise APIError(
            status_code=401,
            detail=get_localized_message("unauthorized", "en"),
            code="INVALID_TOKEN",
        )

    user = await db.get(User, user_id)
    if user is None or user.token_version != token_ver:
        raise APIError(
            status_code=401,
            detail=get_localized_message("unauthorized", "en"),
            code="TOKEN_REVOKED",
        )

    return user


async def require_plus_user(current_user: User = Depends(get_current_user)) -> User:
    """Enforce Plus-only access on Lensy AI & document RAG endpoints."""
    if current_user.plan_tier != "plus":
        raise APIError(
            status_code=403,
            detail=get_localized_message("plus_required", current_user.output_language),
            code="PLUS_REQUIRED",
            upgrade_required=True,
        )
    return current_user


async def enforce_lite_quota(user: User) -> QuotaInfo:
    """Meter 10-second active camera buckets for Lite users; Plus users are unmetered."""
    settings = get_settings()
    if user.plan_tier == "plus":
        return QuotaInfo(
            used_seconds=0,
            limit_seconds=settings.LITE_DAILY_QUOTA_SECONDS,
            unlimited=True,
        )

    allowed, used_seconds, retry_after = await redis_manager.meter_lite_quota(str(user.id))
    if not allowed:
        raise APIError(
            status_code=429,
            detail=get_localized_message("lite_quota_exceeded", user.output_language),
            code="LITE_QUOTA_EXCEEDED",
            upgrade_required=True,
            headers={"Retry-After": str(retry_after)},
        )

    return QuotaInfo(
        used_seconds=used_seconds,
        limit_seconds=settings.LITE_DAILY_QUOTA_SECONDS,
        unlimited=False,
    )
