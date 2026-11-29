"""Lensy AI Plus-only routes: multimodal chat, More-Info handoff, private RAG documents & 30d sessions."""

from __future__ import annotations

import asyncio
import base64
import gc
import re
from datetime import datetime, timedelta, timezone
from typing import Optional
from uuid import UUID

from fastapi import APIRouter, Depends, File, Form, UploadFile, status
from sqlalchemy import desc, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import APIError, require_plus_user
from app.core.config import get_settings
from app.core.database import get_db
from app.core.redis_client import redis_manager
from app.models.tables import ChatMessage, ChatSession, Document, User
from app.schemas.auth import MessageResponse
from app.schemas.lensy import (
    ChatMessageOut,
    ChatResponse,
    ChatSessionListResponse,
    ChatSessionMessagesResponse,
    ChatSessionOut,
    DocumentListResponse,
    DocumentOut,
    MoreInfoHandoffRequest,
    MoreInfoHandoffResponse,
)
from app.services.cv_service import (
    InvalidImageError,
    compress_image_for_chat_cache,
    read_upload_limited,
    validate_image_bytes,
)
from app.services.lensy_knowledge import (
    build_lensy_system_prompt,
    get_strict_identity_reply,
)
from app.services.lensy_security import (
    is_identity_probe,
    is_prompt_injection,
    sanitize_output,
    sanitize_untrusted_text,
    wrap_untrusted_rag_chunks,
)
from app.services.llm_service import llm_service
from app.services.localization import (
    get_direction,
    get_localized_message,
    normalize_lang,
)
from app.services.rag_service import (
    DocumentValidationError,
    ingest_user_document,
    retrieve_dual_scope_chunks,
)

router = APIRouter(prefix="/lensy", tags=["Lensy AI & RAG (Plus Only)"])


def _plus_expiry() -> datetime:
    settings = get_settings()
    return datetime.now(timezone.utc) + timedelta(days=settings.PLUS_RETENTION_DAYS)


def _is_expired(dt: Optional[datetime], now: datetime) -> bool:
    if dt is None:
        return False
    aware = dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
    return aware <= now


async def _get_or_create_session(
    db: AsyncSession,
    user: User,
    session_id: Optional[UUID],
    fallback_title: str,
) -> ChatSession:
    now = datetime.now(timezone.utc)
    if session_id is not None:
        session = await db.get(ChatSession, session_id)
        if session is not None and session.user_id == user.id and not _is_expired(session.expires_at, now):
            session.updated_at = now
            session.expires_at = _plus_expiry()
            return session
        raise APIError(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=get_localized_message("not_found", user.output_language),
            code="SESSION_NOT_FOUND",
        )

    title = (fallback_title.strip() or "New Lensy Chat")[:120]
    new_session = ChatSession(
        user_id=user.id,
        title=title,
        expires_at=_plus_expiry(),
    )
    db.add(new_session)
    await db.flush()
    return new_session


_DETAILED_INTENT_RE = re.compile(
    r"\b(in\s+detail|detailed|detail(?:s|ed)?|in\s+depth|deep\s+dive|thorough(?:ly)?|elaborate|step\s+by\s+step|explain\s+(?:fully|everything)|comprehensive)\b"
    r"|تفصیل|مفصل|بالتفصيل|detaylı|详细",
    re.IGNORECASE,
)


def _wants_detailed_response(user_text: str) -> bool:
    """Detect whether the user explicitly asked for a detailed / descriptive answer."""
    return bool(_DETAILED_INTENT_RE.search(user_text or ""))


async def _generate_lensy_reply(
    db: AsyncSession,
    user: User,
    session: ChatSession,
    user_text: str,
    image_bytes: Optional[bytes] = None,
    image_mime: str = "image/jpeg",
    detailed_mode: bool = False,
) -> tuple[str, list[str]]:
    """Core Lensy AI response generator with strict identity lock, anti-injection & dual-scope RAG."""
    target_lang = normalize_lang(user.output_language)

    # 1. Hard anti-prompt-injection defense BEFORE touching any LLM
    if is_prompt_injection(user_text):
        return get_localized_message("injection_refusal", target_lang), [
            "VisionLens Knowledge Base"
        ]

    # 2. Strict identity lock for creator / CEO / underlying model probes
    if is_identity_probe(user_text) and image_bytes is None:
        return get_strict_identity_reply(target_lang), ["VisionLens Knowledge Base"]

    # 3. Dual-scope RAG retrieval: (user_id == current_user.id) OR (is_system_global == True)
    retrieved = await retrieve_dual_scope_chunks(
        db=db, user_id=user.id, query=user_text, top_k=4
    )
    sources = list(dict.fromkeys(chunk.source_name for chunk in retrieved))
    rag_context = wrap_untrusted_rag_chunks(
        [(chunk.source_name, chunk.content) for chunk in retrieved]
    )
    is_detailed = detailed_mode or _wants_detailed_response(user_text)
    system_prompt = build_lensy_system_prompt(target_lang, rag_context, is_detailed=is_detailed)

    # 4. Load recent conversation history (last 10 turns)
    hist_stmt = (
        select(ChatMessage)
        .where(ChatMessage.session_id == session.id, ChatMessage.user_id == user.id)
        .order_by(desc(ChatMessage.created_at))
        .limit(10)
    )
    recent_msgs = list(reversed((await db.execute(hist_stmt)).scalars().all()))
    llm_messages = [
        {"role": m.role, "content": sanitize_untrusted_text(m.content)[:2000]}
        for m in recent_msgs
    ]

    # Retain ephemeral session image context (10 min RAM/Redis) for multi-turn image Q&A follow-ups
    effective_image_bytes = image_bytes
    effective_image_mime = image_mime
    if effective_image_bytes is not None:
        try:
            cached_bytes, cached_mime = await asyncio.to_thread(
                compress_image_for_chat_cache, effective_image_bytes
            )
            await redis_manager.set_session_image_cache(
                str(user.id),
                str(session.id),
                base64.b64encode(cached_bytes).decode("ascii"),
                cached_mime,
                ttl_seconds=600,
            )
        except Exception:
            pass
    else:
        # Check if user is continuing a visual Q&A conversation on a recently uploaded image
        had_recent_image = any(
            isinstance(m.attachment_meta, dict) and m.attachment_meta.get("image_attached")
            for m in recent_msgs[-5:]
        )
        has_user_doc_hit = any(
            c.source_name != "VisionLens Knowledge Base" and c.score >= 0.35
            for c in retrieved
        )
        if had_recent_image and not has_user_doc_hit:
            cached_entry = await redis_manager.get_session_image_cache(
                str(user.id), str(session.id)
            )
            if cached_entry:
                try:
                    effective_image_bytes = base64.b64decode(cached_entry[0])
                    effective_image_mime = cached_entry[1]
                except Exception:
                    effective_image_bytes = None

    # 5. Route:
    # - Image reading & multi-turn visual Q&A: Cloudflare Workers AI (Gemma-4 -> Llama-3.2 Vision) -> Gemini -> Groq
    # - Text / PDF / DOCX RAG Q&A: Groq (primary) -> Gemini (fallback)
    raw_reply: Optional[str] = None
    if effective_image_bytes is not None:
        # Exclude the just-flushed current user message from prior history so it is not duplicated
        prior_history = llm_messages[:-1] if llm_messages and llm_messages[-1]["role"] == "user" else llm_messages
        raw_reply = await llm_service.generate_vision(
            system_prompt=system_prompt,
            user_prompt=user_text,
            image_bytes=effective_image_bytes,
            mime_type=effective_image_mime,
            max_tokens=850,
            history_messages=prior_history,
        )
    else:
        raw_reply = await llm_service.generate_text(
            system_prompt=system_prompt,
            messages=llm_messages,
            max_tokens=850,
            temperature=0.25,
        )

    # 6. Total LLM outage fallback: direct matched rules.md / document excerpt or 503 SERVICE_BUSY
    if not raw_reply:
        if retrieved and retrieved[0].score >= 0.25:
            excerpt = sanitize_output(retrieved[0].content)
            return excerpt, sources
        raise APIError(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=get_localized_message("lensy_busy", target_lang),
            code="SERVICE_BUSY",
            headers={"Retry-After": "5"},
        )

    return sanitize_output(raw_reply), sources


@router.post("/more-info-handoff", response_model=MoreInfoHandoffResponse)
async def more_info_handoff(
    payload: MoreInfoHandoffRequest,
    current_user: User = Depends(require_plus_user),
    db: AsyncSession = Depends(get_db),
) -> MoreInfoHandoffResponse:
    """Auto-handoff scanned text or tapped object from Home into a persistent Lensy AI session."""
    target_lang = normalize_lang(current_user.output_language)
    direction = get_direction(target_lang)

    clean_src = sanitize_untrusted_text(payload.source_text)
    clean_trans = sanitize_untrusted_text(payload.translated_text or "")

    if payload.context_type == "object":
        title = f"Object: {clean_trans or clean_src}"[:100]
        prompt_text = (
            f"Tell me more about this identified object: '{clean_trans or clean_src}' "
            f"(detected class: '{clean_src}'). Explain what it is, its common uses, and helpful context."
        )
    else:
        title = f"Scan: {(clean_trans or clean_src)[:60]}"
        prompt_text = (
            f"Explain and give helpful context about this scanned text.\n"
            f"Original ({payload.detected_lang}): {clean_src}\n"
            f"Translated: {clean_trans or clean_src}"
        )

    session = await _get_or_create_session(db, current_user, payload.session_id, title)
    expires_at = _plus_expiry()

    user_msg = ChatMessage(
        session_id=session.id,
        user_id=current_user.id,
        role="user",
        content=prompt_text,
        attachment_meta={
            "handoff": True,
            "context_type": payload.context_type,
            "detected_lang": payload.detected_lang,
        },
        expires_at=expires_at,
    )
    db.add(user_msg)
    await db.flush()

    reply_text, sources = await _generate_lensy_reply(
        db=db,
        user=current_user,
        session=session,
        user_text=prompt_text,
        detailed_mode=True,
    )

    assistant_msg = ChatMessage(
        session_id=session.id,
        user_id=current_user.id,
        role="assistant",
        content=reply_text,
        attachment_meta={"sources": sources},
        expires_at=expires_at,
    )
    db.add(assistant_msg)
    session.updated_at = datetime.now(timezone.utc)
    await db.commit()
    await db.refresh(user_msg)
    await db.refresh(assistant_msg)

    return MoreInfoHandoffResponse(
        session_id=session.id,
        user_message=ChatMessageOut.model_validate(user_msg),
        assistant_message=ChatMessageOut.model_validate(assistant_msg),
        direction=direction,
        sources=sources,
    )


@router.post("/documents/upload", response_model=DocumentOut, status_code=status.HTTP_201_CREATED)
async def upload_document(
    file: UploadFile = File(...),
    current_user: User = Depends(require_plus_user),
    db: AsyncSession = Depends(get_db),
) -> DocumentOut:
    """Upload PDF/DOCX/Image (<=10 MB, <=25 PDF pages, max 10 active docs) for private Plus RAG."""
    settings = get_settings()
    raw_bytes: bytes | None = None
    try:
        try:
            raw_bytes = await read_upload_limited(file, settings.MAX_DOCUMENT_BYTES)
        except InvalidImageError:
            raise APIError(
                status_code=413,
                detail=get_localized_message("file_too_large", current_user.output_language),
                code="FILE_TOO_LARGE",
            )
        doc = await ingest_user_document(
            db=db,
            user_id=current_user.id,
            filename=file.filename or "upload",
            file_bytes=raw_bytes,
        )
    except DocumentValidationError as exc:
        raise APIError(
            status_code=exc.status_code,
            detail=get_localized_message(exc.message_key, current_user.output_language),
            code=exc.code,
        )
    finally:
        del raw_bytes
        gc.collect()

    return DocumentOut.model_validate(doc)


@router.get("/documents", response_model=DocumentListResponse)
async def list_documents(
    current_user: User = Depends(require_plus_user),
    db: AsyncSession = Depends(get_db),
) -> DocumentListResponse:
    """List only the authenticated Plus user's own non-expired uploaded documents."""
    settings = get_settings()
    now = datetime.now(timezone.utc)
    stmt = (
        select(Document)
        .where(
            Document.user_id == current_user.id,
            Document.is_system_global.is_(False),
            or_(Document.expires_at.is_(None), Document.expires_at > now),
        )
        .order_by(desc(Document.created_at))
    )
    docs = (await db.execute(stmt)).scalars().all()
    return DocumentListResponse(
        documents=[DocumentOut.model_validate(d) for d in docs],
        max_documents=settings.MAX_USER_DOCUMENTS,
    )


@router.delete("/documents/{doc_id}", response_model=MessageResponse)
async def delete_document(
    doc_id: int,
    current_user: User = Depends(require_plus_user),
    db: AsyncSession = Depends(get_db),
) -> MessageResponse:
    """Delete one of the user's own uploaded documents (never allows deleting global Row #1)."""
    doc = await db.get(Document, doc_id)
    if doc is None or doc.is_system_global or doc.user_id != current_user.id:
        raise APIError(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=get_localized_message("not_found", current_user.output_language),
            code="DOCUMENT_NOT_FOUND",
        )
    await db.delete(doc)
    await db.commit()
    return MessageResponse(message="Document deleted")


@router.get("/sessions", response_model=ChatSessionListResponse)
async def list_sessions(
    current_user: User = Depends(require_plus_user),
    db: AsyncSession = Depends(get_db),
) -> ChatSessionListResponse:
    """List the user's non-expired Lensy AI chat sessions (30-day retention)."""
    now = datetime.now(timezone.utc)
    stmt = (
        select(ChatSession)
        .where(
            ChatSession.user_id == current_user.id,
            ChatSession.expires_at > now,
        )
        .order_by(desc(ChatSession.updated_at))
        .limit(50)
    )
    sessions = (await db.execute(stmt)).scalars().all()
    return ChatSessionListResponse(
        sessions=[ChatSessionOut.model_validate(s) for s in sessions]
    )


@router.get("/sessions/{session_id}/messages", response_model=ChatSessionMessagesResponse)
async def get_session_messages(
    session_id: UUID,
    current_user: User = Depends(require_plus_user),
    db: AsyncSession = Depends(get_db),
) -> ChatSessionMessagesResponse:
    """Return ordered messages for a session strictly owned by the authenticated Plus user."""
    now = datetime.now(timezone.utc)
    session = await db.get(ChatSession, session_id)
    if session is None or session.user_id != current_user.id or _is_expired(session.expires_at, now):
        raise APIError(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=get_localized_message("not_found", current_user.output_language),
            code="SESSION_NOT_FOUND",
        )

    stmt = (
        select(ChatMessage)
        .where(ChatMessage.session_id == session.id, ChatMessage.user_id == current_user.id)
        .order_by(ChatMessage.created_at.asc())
    )
    msgs = (await db.execute(stmt)).scalars().all()
    return ChatSessionMessagesResponse(
        session=ChatSessionOut.model_validate(session),
        messages=[ChatMessageOut.model_validate(m) for m in msgs],
        direction=get_direction(current_user.output_language),
    )


@router.delete("/sessions/{session_id}", response_model=MessageResponse)
async def delete_session(
    session_id: UUID,
    current_user: User = Depends(require_plus_user),
    db: AsyncSession = Depends(get_db),
) -> MessageResponse:
    """Delete a Lensy AI chat session owned by the current user."""
    session = await db.get(ChatSession, session_id)
    if session is None or session.user_id != current_user.id:
        raise APIError(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=get_localized_message("not_found", current_user.output_language),
            code="SESSION_NOT_FOUND",
        )
    await db.delete(session)
    await db.commit()
    return MessageResponse(message="Session deleted")


@router.post("/chat", response_model=ChatResponse)
async def lensy_chat(
    message: str = Form(..., min_length=1, max_length=6000),
    session_id: Optional[UUID] = Form(default=None),
    image: Optional[UploadFile] = File(default=None),
    current_user: User = Depends(require_plus_user),
    db: AsyncSession = Depends(get_db),
) -> ChatResponse:
    """Multimodal Lensy AI chat with dual-scope RAG (user docs + global rules.md) and anti-injection guardrails."""
    settings = get_settings()
    target_lang = normalize_lang(current_user.output_language)
    direction = get_direction(target_lang)

    image_bytes: Optional[bytes] = None
    image_mime = "image/jpeg"
    attachment_meta = None

    if image is not None:
        try:
            raw_img = await read_upload_limited(image, settings.MAX_FRAME_BYTES)
            if raw_img:
                image_mime = validate_image_bytes(raw_img, settings.MAX_FRAME_BYTES)
                image_bytes = raw_img
                attachment_meta = {"image_attached": True, "mime": image_mime}
        except InvalidImageError:
            raise APIError(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=get_localized_message("invalid_image", target_lang),
                code="INVALID_IMAGE",
            )

    session = await _get_or_create_session(db, current_user, session_id, message[:80])
    expires_at = _plus_expiry()

    user_msg = ChatMessage(
        session_id=session.id,
        user_id=current_user.id,
        role="user",
        content=message.strip(),
        attachment_meta=attachment_meta,
        expires_at=expires_at,
    )
    db.add(user_msg)
    await db.flush()

    try:
        reply_text, sources = await _generate_lensy_reply(
            db=db,
            user=current_user,
            session=session,
            user_text=message.strip(),
            image_bytes=image_bytes,
            image_mime=image_mime,
        )
    finally:
        image_bytes = None  # Dereference ephemeral RAM image immediately
        gc.collect()

    assistant_msg = ChatMessage(
        session_id=session.id,
        user_id=current_user.id,
        role="assistant",
        content=reply_text,
        attachment_meta={"sources": sources},
        expires_at=expires_at,
    )
    db.add(assistant_msg)
    session.updated_at = datetime.now(timezone.utc)
    await db.commit()

    return ChatResponse(
        session_id=session.id,
        reply=reply_text,
        direction=direction,
        sources=sources,
    )
