"""Document validation/ingestion (PDF/DOCX/Image), 500/50 chunking, 768d embeddings & dual-scope RAG."""

from __future__ import annotations

import asyncio
import hashlib
import io
import logging
import math
import zipfile
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Optional
from uuid import UUID

import httpx
from sqlalchemy import Float, bindparam, cast, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.security import sha256_bytes
from app.models.tables import Document, DocumentChunk
from app.services.cv_service import detect_image_mime, enhance_frame_for_ocr
from app.services.llm_service import llm_service
from app.services.ocr_service import extract_text_blocks

logger = logging.getLogger(__name__)

EMBEDDING_DIM = 768
ALLOWED_EXTENSIONS = {".pdf", ".docx", ".jpg", ".jpeg", ".png", ".webp"}


class DocumentValidationError(Exception):
    """Structured error carrying HTTP status code and localization key."""

    def __init__(self, status_code: int, code: str, message_key: str) -> None:
        super().__init__(code)
        self.status_code = status_code
        self.code = code
        self.message_key = message_key


@dataclass
class RetrievedChunk:
    content: str
    source_name: str
    score: float
    is_system_global: bool


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """Split text cleanly into overlapping chunks (default 500 chars, 50 char overlap)."""
    normalized = " ".join(text.split())
    if not normalized:
        return []
    if len(normalized) <= chunk_size:
        return [normalized]

    chunks: list[str] = []
    start = 0
    step = max(1, chunk_size - overlap)
    while start < len(normalized):
        end = min(len(normalized), start + chunk_size)
        if end < len(normalized):
            # Prefer breaking near whitespace within the last 80 chars
            space_idx = normalized.rfind(" ", start + chunk_size // 2, end)
            if space_idx != -1:
                end = space_idx
        segment = normalized[start:end].strip()
        if segment:
            chunks.append(segment)
        if end >= len(normalized):
            break
        start = max(start + 1, end - overlap)
    return chunks


def _deterministic_hash_embedding(text: str, dim: int = EMBEDDING_DIM) -> list[float]:
    """Deterministic unit-norm 768-dim fallback embedding ONLY for offline rules.md boot/testing."""
    vec = [0.0] * dim
    tokens = [tok.lower().strip(".,!?;:()[]{}\"'") for tok in text.split() if tok.strip()]
    if not tokens:
        vec[0] = 1.0
        return vec
    for tok in tokens:
        digest = hashlib.sha256(tok.encode("utf-8")).digest()
        idx1 = int.from_bytes(digest[0:2], "big") % dim
        idx2 = int.from_bytes(digest[2:4], "big") % dim
        sign1 = 1.0 if digest[4] % 2 == 0 else -1.0
        sign2 = 1.0 if digest[5] % 2 == 0 else -1.0
        vec[idx1] += sign1
        vec[idx2] += 0.5 * sign2
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [round(v / norm, 6) for v in vec]


def _normalize_vector_dim(vec: list[float], dim: int = EMBEDDING_DIM) -> list[float]:
    if len(vec) == dim:
        return [float(x) for x in vec]
    if len(vec) > dim:
        sliced = [float(x) for x in vec[:dim]]
    else:
        sliced = [float(x) for x in vec] + [0.0] * (dim - len(vec))
    norm = math.sqrt(sum(v * v for v in sliced)) or 1.0
    return [v / norm for v in sliced]


async def _embed_via_gemini(texts: list[str]) -> Optional[list[list[float]]]:
    """Primary embeddings: Gemini `gemini-embedding-001` with `output_dimensionality=768`."""
    settings = get_settings()
    api_key = (settings.GEMINI_API_KEY or "").strip()
    if not api_key or api_key.endswith("..."):
        return None

    def _sync_embed() -> Optional[list[list[float]]]:
        try:
            from google import genai
            from google.genai import types
        except ImportError:
            return None

        client = genai.Client(api_key=api_key)
        vectors: list[list[float]] = []
        # Batch cleanly in groups of 16
        for i in range(0, len(texts), 16):
            batch = texts[i : i + 16]
            resp = client.models.embed_content(
                model="gemini-embedding-001",
                contents=batch,
                config=types.EmbedContentConfig(output_dimensionality=EMBEDDING_DIM),
            )
            embeddings = getattr(resp, "embeddings", None) or []
            if len(embeddings) != len(batch):
                return None
            for emb in embeddings:
                vectors.append(_normalize_vector_dim(list(emb.values), EMBEDDING_DIM))
        return vectors

    try:
        return await asyncio.wait_for(asyncio.to_thread(_sync_embed), timeout=20.0)
    except Exception as exc:
        logger.warning("Gemini embedding failed: %s", type(exc).__name__)
        return None


async def _embed_via_huggingface(texts: list[str]) -> Optional[list[list[float]]]:
    """Fallback 1 embeddings: Hugging Face `BAAI/bge-base-en-v1.5` (768-dim)."""
    settings = get_settings()
    token = (settings.HF_TOKEN or "").strip()
    if not token or token.endswith("..."):
        return None

    url = "https://router.huggingface.co/hf-inference/models/BAAI/bge-base-en-v1.5/pipeline/feature-extraction"
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(
                url,
                headers={"Authorization": f"Bearer {token}"},
                json={"inputs": texts, "options": {"wait_for_model": True}},
            )
            if resp.status_code != 200:
                return None
            data = resp.json()
            if not isinstance(data, list) or len(data) != len(texts):
                return None
            vectors: list[list[float]] = []
            for item in data:
                if isinstance(item, list) and item and isinstance(item[0], list):
                    # Mean-pool token embeddings if returned as 2D
                    length = len(item)
                    dim = len(item[0])
                    pooled = [sum(tok[j] for tok in item) / length for j in range(dim)]
                    vectors.append(_normalize_vector_dim(pooled, EMBEDDING_DIM))
                elif isinstance(item, list):
                    vectors.append(_normalize_vector_dim([float(x) for x in item], EMBEDDING_DIM))
                else:
                    return None
            return vectors
    except Exception as exc:
        logger.warning("Hugging Face embedding fallback failed: %s", type(exc).__name__)
        return None


async def embed_texts(texts: list[str]) -> Optional[list[list[float]]]:
    """Generate 768-dim embeddings via Gemini -> Hugging Face. Returns None on total outage."""
    if not texts:
        return []
    vectors = await _embed_via_gemini(texts)
    if vectors:
        return vectors
    vectors = await _embed_via_huggingface(texts)
    if vectors:
        return vectors
    return None


async def embed_texts_for_system_seed(texts: list[str]) -> list[list[float]]:
    """Embed backend/rules.md chunks at boot; uses deterministic vector if offline so startup never crashes."""
    vectors = await embed_texts(texts)
    if vectors:
        return vectors
    logger.info("Using deterministic offline 768d embeddings for backend/rules.md Row #1 seed.")
    return [_deterministic_hash_embedding(t, EMBEDDING_DIM) for t in texts]


def _extract_pdf_text(data: bytes, max_pages: int) -> str:
    """Safely extract text from PDF bytes enforcing the 25-page ceiling."""
    if not data.startswith(b"%PDF-"):
        raise DocumentValidationError(400, "UNSUPPORTED_FILE_TYPE", "unsupported_file_type")

    from pypdf import PdfReader

    try:
        reader = PdfReader(io.BytesIO(data))
    except Exception as exc:
        raise DocumentValidationError(400, "UNSUPPORTED_FILE_TYPE", "unsupported_file_type") from exc

    if len(reader.pages) > max_pages:
        raise DocumentValidationError(422, "PAGE_LIMIT_EXCEEDED", "page_limit_exceeded")

    parts: list[str] = []
    for page in reader.pages:
        txt = (page.extract_text() or "").strip()
        if txt:
            parts.append(txt)
    return "\n\n".join(parts).strip()


def _extract_docx_text(data: bytes) -> str:
    """Safely extract text from DOCX bytes with zip-bomb and structure validation."""
    if not data.startswith(b"PK\x03\x04"):
        raise DocumentValidationError(400, "UNSUPPORTED_FILE_TYPE", "unsupported_file_type")

    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            names = set(zf.namelist())
            if "word/document.xml" not in names:
                raise DocumentValidationError(400, "UNSUPPORTED_FILE_TYPE", "unsupported_file_type")
            total_uncompressed = sum(info.file_size for info in zf.infolist())
            if total_uncompressed > 50 * 1024 * 1024:
                raise DocumentValidationError(413, "FILE_TOO_LARGE", "file_too_large")
    except DocumentValidationError:
        raise
    except Exception as exc:
        raise DocumentValidationError(400, "UNSUPPORTED_FILE_TYPE", "unsupported_file_type") from exc

    from docx import Document as DocxDocument

    doc = DocxDocument(io.BytesIO(data))
    lines = [p.text.strip() for p in doc.paragraphs if p.text and p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text and c.text.strip()]
            if cells:
                lines.append(" | ".join(cells))
    return "\n".join(lines).strip()


async def _extract_image_document_text(data: bytes) -> str:
    """Extract text and visual description from an uploaded image document in RAM."""
    mime = detect_image_mime(data)
    if not mime:
        raise DocumentValidationError(400, "UNSUPPORTED_FILE_TYPE", "unsupported_file_type")

    jpeg_bytes, w, h = enhance_frame_for_ocr(data)
    blocks = await extract_text_blocks(jpeg_bytes, w, h, allow_gemini_fallback=True)
    ocr_text = "\n".join(b.text for b in blocks).strip()

    caption = await llm_service.generate_vision(
        system_prompt="Describe the key visual contents and any text in this image concisely.",
        user_prompt="Summarize what is shown in this image for document search.",
        image_bytes=jpeg_bytes,
        mime_type="image/jpeg",
        max_tokens=250,
    )
    parts = [p for p in (ocr_text, caption) if p]
    return "\n\n".join(parts).strip() or "Uploaded image with minimal readable text."


async def ingest_user_document(
    db: AsyncSession,
    user_id: UUID,
    filename: str,
    file_bytes: bytes,
) -> Document:
    """Validate, parse, chunk (500/50), embed (768d), and store a Plus user's private document."""
    settings = get_settings()
    safe_name = (filename or "document").strip().split("/")[-1].split("\\")[-1][:255]
    ext = "." + safe_name.rsplit(".", 1)[-1].lower() if "." in safe_name else ""

    if ext not in ALLOWED_EXTENSIONS:
        raise DocumentValidationError(400, "UNSUPPORTED_FILE_TYPE", "unsupported_file_type")

    if len(file_bytes) == 0 or len(file_bytes) > settings.MAX_DOCUMENT_BYTES:
        raise DocumentValidationError(413, "FILE_TOO_LARGE", "file_too_large")

    # Enforce max 10 active non-expired documents per user
    now = datetime.now(timezone.utc)
    count_stmt = select(func.count(Document.id)).where(
        Document.user_id == user_id,
        Document.is_system_global.is_(False),
        or_(Document.expires_at.is_(None), Document.expires_at > now),
    )
    active_count = int((await db.execute(count_stmt)).scalar() or 0)
    if active_count >= settings.MAX_USER_DOCUMENTS:
        raise DocumentValidationError(429, "DOCUMENT_LIMIT_REACHED", "document_limit_reached")

    if ext == ".pdf":
        file_type = "pdf"
        extracted_text = await asyncio.to_thread(_extract_pdf_text, file_bytes, settings.MAX_PDF_PAGES)
    elif ext == ".docx":
        file_type = "docx"
        extracted_text = await asyncio.to_thread(_extract_docx_text, file_bytes)
    else:
        file_type = "image"
        extracted_text = await _extract_image_document_text(file_bytes)

    if not extracted_text:
        extracted_text = f"Uploaded file: {safe_name} (no extractable text detected)."

    chunks = chunk_text(extracted_text, chunk_size=500, overlap=50)
    embeddings = await embed_texts(chunks)
    if embeddings is None:
        raise DocumentValidationError(503, "EMBEDDING_UNAVAILABLE", "embedding_unavailable")

    expires_at = now + timedelta(days=settings.PLUS_RETENTION_DAYS)
    doc = Document(
        user_id=user_id,
        is_system_global=False,
        filename=safe_name,
        file_type=file_type,
        content_sha256=sha256_bytes(file_bytes),
        chunk_count=len(chunks),
        expires_at=expires_at,
    )
    db.add(doc)
    await db.flush()

    for idx, (chunk_str, vec) in enumerate(zip(chunks, embeddings)):
        db.add(
            DocumentChunk(
                document_id=doc.id,
                user_id=user_id,
                is_system_global=False,
                chunk_index=idx,
                content=chunk_str,
                embedding=vec,
                expires_at=expires_at,
            )
        )

    await db.commit()
    await db.refresh(doc)
    return doc


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1e-9
    nb = math.sqrt(sum(y * y for y in b)) or 1e-9
    return dot / (na * nb)


async def retrieve_dual_scope_chunks(
    db: AsyncSession,
    user_id: UUID,
    query: str,
    top_k: int = 4,
) -> list[RetrievedChunk]:
    """Search BOTH `(user_id == current_user.id)` AND `(is_system_global == True)`.

    Strictly isolates every user's private uploaded documents from all other users.
    Uses pgvector cosine distance on PostgreSQL, in-memory cosine ranking on SQLite,
    and falls back to SQL keyword `ILIKE` matching if embedding APIs are unavailable.
    """
    now = datetime.now(timezone.utc)
    scope_filter = or_(
        DocumentChunk.user_id == user_id,
        DocumentChunk.is_system_global.is_(True),
    )
    not_expired = or_(
        DocumentChunk.expires_at.is_(None),
        DocumentChunk.expires_at > now,
    )

    query_vecs = await embed_texts([query])
    dialect_name = db.bind.dialect.name if db.bind is not None else "sqlite"

    if query_vecs and dialect_name == "postgresql":
        from pgvector.sqlalchemy import Vector as PGVector

        qvec = query_vecs[0]
        qvec_literal = "[" + ",".join(f"{float(v):.6f}" for v in qvec) + "]"
        distance_expr = DocumentChunk.embedding.op("<=>", return_type=Float)(
            cast(bindparam("qvec"), PGVector(EMBEDDING_DIM))
        )
        stmt = (
            select(DocumentChunk, Document.filename, distance_expr.label("dist"))
            .join(Document, Document.id == DocumentChunk.document_id)
            .where(scope_filter, not_expired)
            .order_by(distance_expr.asc())
            .limit(top_k)
        )
        rows = (await db.execute(stmt, {"qvec": qvec_literal})).all()
        return [
            RetrievedChunk(
                content=chunk.content,
                source_name="VisionLens Knowledge Base" if chunk.is_system_global else filename,
                score=round(max(0.0, 1.0 - float(dist)), 4),
                is_system_global=chunk.is_system_global,
            )
            for chunk, filename, dist in rows
        ]

    # SQLite vector similarity OR keyword ILIKE fallback when embedding APIs are down
    stmt = (
        select(DocumentChunk, Document.filename)
        .join(Document, Document.id == DocumentChunk.document_id)
        .where(scope_filter, not_expired)
    )
    all_rows = (await db.execute(stmt)).all()
    if not all_rows:
        return []

    if query_vecs:
        qvec = query_vecs[0]
        scored = [
            (
                _cosine_similarity(qvec, chunk.embedding),
                chunk,
                filename,
            )
            for chunk, filename in all_rows
            if chunk.embedding
        ]
        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            RetrievedChunk(
                content=chunk.content,
                source_name="VisionLens Knowledge Base" if chunk.is_system_global else filename,
                score=round(score, 4),
                is_system_global=chunk.is_system_global,
            )
            for score, chunk, filename in scored[:top_k]
        ]

    # Keyword ILIKE / token overlap fallback (total embedding outage resilience)
    terms = [t.lower() for t in query.split() if len(t.strip()) >= 3][:8]
    if not terms:
        terms = [query.lower().strip()] if query.strip() else []

    scored_kw: list[tuple[int, DocumentChunk, str]] = []
    for chunk, filename in all_rows:
        low = chunk.content.lower()
        hits = sum(1 for term in terms if term in low)
        if hits > 0:
            scored_kw.append((hits, chunk, filename))

    scored_kw.sort(key=lambda item: (item[0], not item[1].is_system_global), reverse=True)
    if not scored_kw:
        # Always include top rules.md chunks as baseline public context
        global_rows = [(c, fn) for c, fn in all_rows if c.is_system_global][: min(2, top_k)]
        return [
            RetrievedChunk(
                content=c.content,
                source_name="VisionLens Knowledge Base",
                score=0.1,
                is_system_global=True,
            )
            for c, _ in global_rows
        ]

    return [
        RetrievedChunk(
            content=chunk.content,
            source_name="VisionLens Knowledge Base" if chunk.is_system_global else filename,
            score=round(min(1.0, hits / max(1, len(terms))), 4),
            is_system_global=chunk.is_system_global,
        )
        for hits, chunk, filename in scored_kw[:top_k]
    ]
