"""Pydantic schemas for Lensy AI Chat, More-Info Handoff, Sessions, and RAG Documents."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, Optional
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.vision import TextDirection


class MoreInfoHandoffRequest(BaseModel):
    context_type: Literal["text", "object"]
    source_text: str = Field(..., min_length=1, max_length=8000)
    translated_text: Optional[str] = Field(default="", max_length=8000)
    detected_lang: Optional[str] = Field(default="unknown", max_length=32)
    session_id: Optional[UUID] = None


class ChatMessageOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    role: Literal["user", "assistant"]
    content: str
    attachment_meta: Optional[dict[str, Any]] = None
    created_at: datetime


class MoreInfoHandoffResponse(BaseModel):
    session_id: UUID
    user_message: ChatMessageOut
    assistant_message: ChatMessageOut
    direction: TextDirection
    sources: list[str] = Field(default_factory=list)


class DocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    filename: str
    file_type: str
    chunk_count: int
    created_at: datetime
    expires_at: Optional[datetime] = None


class DocumentListResponse(BaseModel):
    documents: list[DocumentOut]
    max_documents: int = 10


class ChatSessionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    title: str
    created_at: datetime
    updated_at: datetime
    expires_at: datetime


class ChatSessionListResponse(BaseModel):
    sessions: list[ChatSessionOut]


class ChatSessionMessagesResponse(BaseModel):
    session: ChatSessionOut
    messages: list[ChatMessageOut]
    direction: TextDirection


class ChatResponse(BaseModel):
    session_id: UUID
    reply: str
    direction: TextDirection
    sources: list[str] = Field(default_factory=list)
