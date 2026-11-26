"""Background retention cleanup worker purging expired 5-day (Lite) / 30-day (Plus) user records."""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone

from sqlalchemy import delete

from app.core.config import get_settings
from app.core.database import get_session_factory
from app.models.tables import (
    ChatMessage,
    ChatSession,
    Document,
    DocumentChunk,
    HistoryItem,
)

logger = logging.getLogger(__name__)


async def purge_expired_records() -> dict[str, int]:
    """Delete expired non-global records across all user tables. Never deletes rules.md (id=1)."""
    now = datetime.now(timezone.utc)
    factory = get_session_factory()
    deleted_counts: dict[str, int] = {}

    async with factory() as session:
        res_msgs = await session.execute(
            delete(ChatMessage).where(ChatMessage.expires_at < now)
        )
        res_sessions = await session.execute(
            delete(ChatSession).where(ChatSession.expires_at < now)
        )
        res_history = await session.execute(
            delete(HistoryItem).where(HistoryItem.expires_at < now)
        )
        res_chunks = await session.execute(
            delete(DocumentChunk).where(
                DocumentChunk.is_system_global.is_(False),
                DocumentChunk.expires_at.is_not(None),
                DocumentChunk.expires_at < now,
            )
        )
        res_docs = await session.execute(
            delete(Document).where(
                Document.is_system_global.is_(False),
                Document.expires_at.is_not(None),
                Document.expires_at < now,
            )
        )
        await session.commit()

        deleted_counts = {
            "chat_messages": int(res_msgs.rowcount or 0),
            "chat_sessions": int(res_sessions.rowcount or 0),
            "history_items": int(res_history.rowcount or 0),
            "document_chunks": int(res_chunks.rowcount or 0),
            "documents": int(res_docs.rowcount or 0),
        }

    total = sum(deleted_counts.values())
    if total > 0:
        logger.info("Retention worker purged %d expired rows: %s", total, deleted_counts)
    return deleted_counts


async def retention_worker_loop(stop_event: asyncio.Event) -> None:
    """Periodically sweep expired user records until shutdown."""
    settings = get_settings()
    interval = max(60, settings.RETENTION_SWEEP_INTERVAL_SECONDS)

    # Brief initial delay so startup DB traffic settles cleanly before first background sweep
    try:
        await asyncio.wait_for(stop_event.wait(), timeout=min(60, interval))
    except asyncio.TimeoutError:
        pass

    while not stop_event.is_set():
        try:
            await purge_expired_records()
        except Exception as exc:
            logger.warning("Retention sweep error: %s", type(exc).__name__)

        try:
            await asyncio.wait_for(stop_event.wait(), timeout=interval)
        except asyncio.TimeoutError:
            continue
