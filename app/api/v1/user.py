"""User settings, Lite <-> Plus passkey transition, saved history, and account deletion routes."""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, status
from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import APIError, build_user_profile, get_current_user
from app.core.config import get_settings
from app.core.database import get_db
from app.core.redis_client import redis_manager
from app.core.security import verify_plus_secret_code
from app.models.tables import HistoryItem, User
from app.schemas.auth import (
    HistoryItemOut,
    HistoryListResponse,
    MessageResponse,
    PlanUpgradeRequest,
    SettingsUpdateRequest,
    UserProfile,
)
from app.services.localization import get_localized_message

router = APIRouter(prefix="/user", tags=["User & Subscription"])


@router.patch("/settings", response_model=UserProfile)
async def update_settings(
    payload: SettingsUpdateRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> UserProfile:
    """Update output language, voice mode, or speaker state with strict Lite language lock."""
    if payload.output_language is not None:
        if current_user.plan_tier == "lite" and payload.output_language != "en":
            raise APIError(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=get_localized_message("plus_required", current_user.output_language),
                code="PLUS_REQUIRED",
                upgrade_required=True,
            )
        current_user.output_language = payload.output_language

    if payload.voice_mode is not None:
        current_user.voice_mode = payload.voice_mode

    if payload.speaker_enabled is not None:
        current_user.speaker_enabled = payload.speaker_enabled

    await db.commit()
    await db.refresh(current_user)
    return await build_user_profile(current_user)


@router.post("/upgrade-plus", response_model=UserProfile)
async def upgrade_to_plus(
    payload: PlanUpgradeRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> UserProfile:
    """Unlock Plus tier using constant-time verification against `PLUS_SECRET_CODE` (max 5 attempts / 15 min)."""
    allowed, _ = await redis_manager.check_and_increment_rate_limit(
        f"rl:upgrade:{current_user.id}", limit=5, window_seconds=900
    )
    if not allowed:
        raise APIError(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=get_localized_message("upgrade_rate_limited", current_user.output_language),
            code="UPGRADE_RATE_LIMITED",
            headers={"Retry-After": "900"},
        )

    if not verify_plus_secret_code(payload.secret_code):
        raise APIError(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=get_localized_message("invalid_secret_code", current_user.output_language),
            code="INVALID_SECRET_CODE",
        )

    current_user.plan_tier = "plus"
    await db.commit()
    await db.refresh(current_user)
    return await build_user_profile(current_user)


@router.post("/downgrade-lite", response_model=UserProfile)
async def downgrade_to_lite(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> UserProfile:
    """Switch account back to Lite and enforce English (`en`) output language."""
    current_user.plan_tier = "lite"
    current_user.output_language = "en"
    await db.commit()
    await db.refresh(current_user)
    return await build_user_profile(current_user)


@router.get("/history", response_model=HistoryListResponse)
async def list_user_history(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> HistoryListResponse:
    """Return user's active non-expired saved history items."""
    settings = get_settings()
    now = datetime.now(timezone.utc)
    stmt = (
        select(HistoryItem)
        .where(
            HistoryItem.user_id == current_user.id,
            HistoryItem.expires_at > now,
        )
        .order_by(desc(HistoryItem.created_at))
        .limit(100)
    )
    rows = (await db.execute(stmt)).scalars().all()
    retention_days = (
        settings.PLUS_RETENTION_DAYS
        if current_user.plan_tier == "plus"
        else settings.LITE_RETENTION_DAYS
    )
    return HistoryListResponse(
        items=[HistoryItemOut.model_validate(item) for item in rows],
        retention_days=retention_days,
    )


@router.delete("/account", response_model=MessageResponse)
async def delete_account(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> MessageResponse:
    """Permanently delete user account and CASCADE all user documents, chats, and history."""
    await db.delete(current_user)
    await db.commit()
    return MessageResponse(message="Account deleted")
