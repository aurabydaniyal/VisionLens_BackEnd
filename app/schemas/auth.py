"""Pydantic schemas for Authentication, User Profile, Settings, Subscription, and History."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, Optional
from uuid import UUID

from pydantic import BaseModel, ConfigDict, EmailStr, Field

PlanTier = Literal["lite", "plus"]
OutputLanguage = Literal["en", "ur", "ar", "tr", "zh"]
VoiceMode = Literal["off", "tap", "auto"]


class RegisterRequest(BaseModel):
    country: str = Field(..., min_length=2, max_length=80)
    gender: str = Field(..., min_length=1, max_length=32)
    username: str = Field(..., min_length=2, max_length=80)
    email: EmailStr


class RegisterResponse(BaseModel):
    message: str
    email: str


class OTPRequest(BaseModel):
    email: EmailStr


class OTPRequestResponse(BaseModel):
    message: str
    expires_in_seconds: int = 40
    dev_otp: Optional[str] = None


class OTPVerifyRequest(BaseModel):
    email: EmailStr
    otp: str = Field(..., min_length=6, max_length=6, pattern=r"^\d{6}$")


class QuotaInfo(BaseModel):
    used_seconds: int = 0
    limit_seconds: int = 600
    unlimited: bool = False


class UserProfile(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    email: str
    username: str
    country: str
    gender: str
    plan_tier: PlanTier
    output_language: OutputLanguage
    voice_mode: VoiceMode
    speaker_enabled: bool
    quota: QuotaInfo
    retention_days: int


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in_days: int = 5
    user: UserProfile


class SettingsUpdateRequest(BaseModel):
    output_language: Optional[OutputLanguage] = None
    voice_mode: Optional[VoiceMode] = None
    speaker_enabled: Optional[bool] = None


class PlanUpgradeRequest(BaseModel):
    secret_code: str = Field(..., min_length=1, max_length=128)


class HistoryItemOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    item_type: str
    source_text: Optional[str] = None
    translated_text: str
    detected_lang: Optional[str] = None
    target_lang: str
    metadata_json: Optional[dict[str, Any]] = None
    created_at: datetime
    expires_at: datetime


class HistoryListResponse(BaseModel):
    items: list[HistoryItemOut]
    retention_days: int


class MessageResponse(BaseModel):
    message: str
