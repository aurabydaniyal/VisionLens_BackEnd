"""Pydantic schemas for Vision Frame Processing, Tap-to-Identify, Text Actions, and TTS."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

from app.schemas.auth import OutputLanguage, QuotaInfo

TextDirection = Literal["ltr", "rtl"]


class LanguageAlternative(BaseModel):
    lang: str
    score: float


class VisionTextItem(BaseModel):
    id: str
    bbox: list[float] = Field(..., min_length=4, max_length=4)
    source_text: str
    detected_lang: str
    detected_lang_name: str
    confidence: float
    alternatives: list[LanguageAlternative] = Field(default_factory=list)
    translated_text: str
    direction: TextDirection


class PaginationMeta(BaseModel):
    page: int
    page_size: int
    total_items: int
    total_pages: int


class FrameProcessResponse(BaseModel):
    cache_hit: bool = False
    output_language: OutputLanguage
    direction: TextDirection
    is_long_text: bool = False
    full_source_text: str = ""
    full_translated_text: str = ""
    notice: Optional[str] = None
    pagination: PaginationMeta
    items: list[VisionTextItem] = Field(default_factory=list)
    actions_available: list[str] = Field(default_factory=list)
    quota: QuotaInfo


class TapIdentifyResponse(BaseModel):
    status: Literal["identified", "uncertain"]
    source_engine: str
    label: Optional[str] = None
    raw_class: Optional[str] = None
    categories: list[str] = Field(default_factory=list)
    confidence: Optional[float] = None
    bbox: Optional[list[float]] = None
    message: Optional[str] = None
    direction: TextDirection = "ltr"
    more_info_available: bool = False
    upgrade_required: bool = False
    quota: Optional[QuotaInfo] = None


class TextActionRequest(BaseModel):
    action: Literal["translate_full", "summarize"]
    text: str = Field(..., min_length=1, max_length=12000)


class TextActionResponse(BaseModel):
    action: Literal["translate_full", "summarize"]
    result_text: str
    output_language: OutputLanguage
    direction: TextDirection


class TTSRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)
    language: OutputLanguage = "en"
