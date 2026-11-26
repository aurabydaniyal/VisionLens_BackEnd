"""Async SQLAlchemy engine, pgvector initialization, and Row #1 backend/rules.md seeder."""

from __future__ import annotations

import logging
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Optional

from sqlalchemy import delete, event, select, text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.core.config import get_settings
from app.core.security import sha256_bytes
from app.models.tables import Base, Document, DocumentChunk

logger = logging.getLogger(__name__)

_engine: Optional[AsyncEngine] = None
_session_factory: Optional[async_sessionmaker[AsyncSession]] = None


def get_engine() -> AsyncEngine:
    global _engine, _session_factory
    if _engine is None:
        settings = get_settings()
        db_url, connect_args = settings.get_normalized_database_config()
        engine_kwargs = {
            "echo": False,
            "future": True,
            "pool_pre_ping": False,
            "connect_args": connect_args,
        }
        if not db_url.startswith("sqlite"):
            engine_kwargs["pool_size"] = 3
            engine_kwargs["max_overflow"] = 5
            engine_kwargs["pool_recycle"] = 300
            engine_kwargs["pool_timeout"] = 30

        _engine = create_async_engine(db_url, **engine_kwargs)

        if db_url.startswith("sqlite"):
            @event.listens_for(_engine.sync_engine, "connect")
            def _enable_sqlite_fks(dbapi_conn, _connection_record):  # type: ignore[no-untyped-def]
                cursor = dbapi_conn.cursor()
                cursor.execute("PRAGMA foreign_keys=ON")
                cursor.close()

        _session_factory = async_sessionmaker(
            bind=_engine,
            class_=AsyncSession,
            expire_on_commit=False,
            autoflush=False,
        )
    return _engine


def get_session_factory() -> async_sessionmaker[AsyncSession]:
    if _session_factory is None:
        get_engine()
    assert _session_factory is not None
    return _session_factory


async def dispose_engine() -> None:
    global _engine, _session_factory
    if _engine is not None:
        await _engine.dispose()
        _engine = None
        _session_factory = None


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """FastAPI dependency yielding an async SQLAlchemy session."""
    factory = get_session_factory()
    async with factory() as session:
        try:
            yield session
        except Exception:
            await session.rollback()
            raise


async def init_db() -> None:
    """Auto-bootstrap pgvector extension, tables, and HNSW cosine index on startup."""
    engine = get_engine()
    is_pg = engine.dialect.name == "postgresql"

    async with engine.begin() as conn:
        if is_pg:
            await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector;"))
        await conn.run_sync(Base.metadata.create_all)
        if is_pg:
            await conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS ix_doc_chunks_embedding_hnsw "
                    "ON document_chunks USING hnsw (embedding vector_cosine_ops);"
                )
            )
    logger.info("Database schema initialized (dialect=%s).", engine.dialect.name)


async def seed_system_rules_document() -> None:
    """Read backend/rules.md, chunk (500 chars, 50 overlap), embed 768d, and upsert Row #1."""
    from app.services.rag_service import chunk_text, embed_texts_for_system_seed

    settings = get_settings()
    rules_path = Path(settings.RULES_MD_PATH)
    if not rules_path.exists():
        logger.warning("backend/rules.md not found at %s; skipping Row #1 seed.", rules_path)
        return

    raw_bytes = rules_path.read_bytes()
    content_hash = sha256_bytes(raw_bytes)
    text_content = raw_bytes.decode("utf-8", errors="replace").strip()
    if not text_content:
        return

    factory = get_session_factory()
    async with factory() as session:
        existing_doc = await session.get(Document, 1)
        if (
            existing_doc is not None
            and existing_doc.is_system_global
            and existing_doc.content_sha256 == content_hash
            and existing_doc.chunk_count > 0
        ):
            logger.info(
                "System rules.md Row #1 already up-to-date (sha256=%s, chunks=%d).",
                content_hash[:12],
                existing_doc.chunk_count,
            )
            return

        chunks = chunk_text(text_content, chunk_size=500, overlap=50)
        embeddings = await embed_texts_for_system_seed(chunks)

        if existing_doc is None:
            doc = Document(
                id=1,
                user_id=None,
                is_system_global=True,
                filename="rules.md",
                file_type="system_md",
                content_sha256=content_hash,
                chunk_count=len(chunks),
                expires_at=None,
            )
            session.add(doc)
            await session.flush()
        else:
            existing_doc.user_id = None
            existing_doc.is_system_global = True
            existing_doc.filename = "rules.md"
            existing_doc.file_type = "system_md"
            existing_doc.content_sha256 = content_hash
            existing_doc.chunk_count = len(chunks)
            existing_doc.expires_at = None
            await session.execute(
                delete(DocumentChunk).where(DocumentChunk.document_id == 1)
            )
            await session.flush()

        for idx, (chunk_str, vec) in enumerate(zip(chunks, embeddings)):
            session.add(
                DocumentChunk(
                    document_id=1,
                    user_id=None,
                    is_system_global=True,
                    chunk_index=idx,
                    content=chunk_str,
                    embedding=vec,
                    expires_at=None,
                )
            )

        await session.commit()

        # Keep PostgreSQL SERIAL sequence ahead of explicit id = 1
        engine = get_engine()
        if engine.dialect.name == "postgresql":
            async with engine.begin() as conn:
                await conn.execute(
                    text(
                        "SELECT setval("
                        "pg_get_serial_sequence('documents', 'id'), "
                        "GREATEST(1, COALESCE((SELECT MAX(id) FROM documents), 1)), true);"
                    )
                )

        # Verify Row #1 persisted cleanly
        row_check = await session.execute(
            select(Document.id, Document.chunk_count).where(Document.id == 1)
        )
        row = row_check.first()
        logger.info("Seeded backend/rules.md into Row #1 (doc=%s).", row)
