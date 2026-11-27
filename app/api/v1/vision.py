"""Vision routes: RAM-only frame OCR/translation/pagination, Tap-to-Identify (YOLOv8n + Plus Gemini), text actions & TTS."""

from __future__ import annotations

import asyncio
import gc
import json
import logging
import math
import re
from datetime import datetime, timedelta, timezone
from typing import Any

from fastapi import APIRouter, Depends, File, Form, UploadFile, status
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import APIError, enforce_lite_quota, get_current_user
from app.core.config import get_settings
from app.core.database import get_db
from app.core.redis_client import redis_manager
from app.core.security import sha256_bytes
from app.models.tables import HistoryItem, User
from app.schemas.vision import (
    FrameProcessResponse,
    LanguageAlternative,
    PaginationMeta,
    TapIdentifyResponse,
    TextActionRequest,
    TextActionResponse,
    TTSRequest,
    VisionTextItem,
)
from app.services.cv_service import (
    InvalidImageError,
    crop_around_tap,
    enhance_frame_for_ocr,
    read_upload_limited,
    validate_image_bytes,
    yolo_detector,
)
from app.services.lang_service import detect_language
from app.services.llm_service import llm_service
from app.services.localization import (
    get_direction,
    get_language_name,
    get_localized_message,
    normalize_lang,
)
from app.services.ocr_service import extract_text_blocks
from app.services.translate_service import (
    localize_object_label_and_categories,
    translate_text,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/vision", tags=["Vision & Voice"])

EDGE_TTS_VOICES: dict[str, str] = {
    "en": "en-US-JennyNeural",
    "ur": "ur-PK-UzmaNeural",
    "ar": "ar-SA-ZariyahNeural",
    "tr": "tr-TR-EmelNeural",
    "zh": "zh-CN-XiaoxiaoNeural",
}


def _paginate_items(
    all_items: list[dict[str, Any]], page: int, page_size: int
) -> tuple[list[dict[str, Any]], PaginationMeta]:
    safe_size = max(1, min(page_size, 10))
    total_items = len(all_items)
    total_pages = max(1, math.ceil(total_items / safe_size)) if total_items > 0 else 1
    safe_page = max(1, min(page, total_pages))
    start = (safe_page - 1) * safe_size
    end = start + safe_size
    return all_items[start:end], PaginationMeta(
        page=safe_page,
        page_size=safe_size,
        total_items=total_items,
        total_pages=total_pages,
    )


async def _maybe_save_history(
    db: AsyncSession,
    user: User,
    item_type: str,
    source_text: str,
    translated_text: str,
    detected_lang: str,
    metadata_json: dict[str, Any] | None = None,
) -> None:
    settings = get_settings()
    retention_days = (
        settings.PLUS_RETENTION_DAYS
        if user.plan_tier == "plus"
        else settings.LITE_RETENTION_DAYS
    )
    expires_at = datetime.now(timezone.utc) + timedelta(days=retention_days)
    db.add(
        HistoryItem(
            user_id=user.id,
            item_type=item_type,
            source_text=source_text,
            translated_text=translated_text,
            detected_lang=detected_lang,
            target_lang=user.output_language,
            metadata_json=metadata_json,
            expires_at=expires_at,
        )
    )
    await db.commit()


@router.post("/process-frame", response_model=FrameProcessResponse)
async def process_frame(
    file: UploadFile = File(...),
    page: int = Form(default=1),
    page_size: int = Form(default=3),
    save_to_history: bool = Form(default=False),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> FrameProcessResponse:
    """Process an ephemeral RAM camera frame: validate -> 90s cache -> OpenCV -> OCR -> Lang -> Translate -> Paginate."""
    settings = get_settings()
    target_lang = normalize_lang(current_user.output_language)
    direction = get_direction(target_lang)

    # Stream-read raw bytes strictly into volatile RAM with hard 4 MB guard (never written to disk)
    raw_bytes: bytes | None = None
    enhanced_bytes: bytes | None = None
    try:
        try:
            raw_bytes = await read_upload_limited(file, settings.MAX_FRAME_BYTES)
            validate_image_bytes(raw_bytes, settings.MAX_FRAME_BYTES)
        except InvalidImageError:
            raise APIError(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=get_localized_message("invalid_image", target_lang),
                code="INVALID_IMAGE",
            )

        # Enforce & bill 10-second active Lite quota bucket (Plus is unmetered)
        quota = await enforce_lite_quota(current_user)

        frame_hash = sha256_bytes(raw_bytes + f":{target_lang}".encode("utf-8"))
        cached = await redis_manager.get_vision_cache(str(current_user.id), frame_hash)
        if cached:
            raw_bytes = None
            all_items = cached.get("items") or []
            sliced, pagination = _paginate_items(all_items, page, page_size)
            return FrameProcessResponse(
                cache_hit=True,
                output_language=target_lang,  # type: ignore[arg-type]
                direction=direction,
                is_long_text=bool(cached.get("is_long_text", False)),
                full_source_text=str(cached.get("full_source_text", "")),
                full_translated_text=str(cached.get("full_translated_text", "")),
                notice=cached.get("notice"),
                pagination=pagination,
                items=[VisionTextItem(**it) for it in sliced],
                actions_available=cached.get("actions_available") or [],
                quota=quota,
            )

        # Adaptive OpenCV RAM preprocessing (resized to max 960px, JPEG quality 75)
        enhanced_bytes, img_w, img_h = await asyncio.to_thread(enhance_frame_for_ocr, raw_bytes)
        raw_bytes = None  # Immediately release original raw bytes

        blocks = await extract_text_blocks(
            enhanced_bytes,
            img_w,
            img_h,
            allow_gemini_fallback=(current_user.plan_tier == "plus"),
        )
        enhanced_bytes = None  # Immediately release enhanced JPEG bytes

        if not blocks:
            notice = get_localized_message("text_unclear", target_lang)
            empty_payload = {
                "is_long_text": False,
                "full_source_text": "",
                "full_translated_text": "",
                "notice": notice,
                "items": [],
                "actions_available": [],
            }
            await redis_manager.set_vision_cache(str(current_user.id), frame_hash, empty_payload)
            return FrameProcessResponse(
                cache_hit=False,
                output_language=target_lang,  # type: ignore[arg-type]
                direction=direction,
                is_long_text=False,
                full_source_text="",
                full_translated_text="",
                notice=notice,
                pagination=PaginationMeta(page=1, page_size=max(1, min(page_size, 10)), total_items=0, total_pages=1),
                items=[],
                actions_available=[],
                quota=quota,
            )

        processed_items: list[dict[str, Any]] = []
        any_translation_unavailable = False

        for idx, block in enumerate(blocks, start=1):
            lang_res = await detect_language(block.text)
            if lang_res.lang == "unknown":
                translated_str = block.text
            else:
                translated_str, unavailable = await translate_text(
                    block.text, target_lang=target_lang, source_lang=lang_res.lang
                )
                if unavailable:
                    any_translation_unavailable = True

            processed_items.append(
                {
                    "id": f"blk_{idx}",
                    "bbox": block.bbox,
                    "source_text": block.text,
                    "detected_lang": lang_res.lang,
                    "detected_lang_name": lang_res.lang_name,
                    "confidence": round(lang_res.confidence, 3),
                    "alternatives": [
                        LanguageAlternative(lang=str(a["lang"]), score=float(a["score"])).model_dump()
                        for a in lang_res.alternatives
                    ],
                    "translated_text": translated_str,
                    "direction": direction,
                }
            )

        full_source = "\n".join(it["source_text"] for it in processed_items)
        full_translated = "\n".join(it["translated_text"] for it in processed_items)
        is_long_text = len(full_source) > 220 or len(processed_items) > 3
        actions_available = ["translate_full", "summarize", "more_info"]
        notice = (
            get_localized_message("translation_unavailable", target_lang)
            if any_translation_unavailable
            else None
        )

        cache_payload = {
            "is_long_text": is_long_text,
            "full_source_text": full_source,
            "full_translated_text": full_translated,
            "notice": notice,
            "items": processed_items,
            "actions_available": actions_available,
        }
        await redis_manager.set_vision_cache(str(current_user.id), frame_hash, cache_payload)

        if save_to_history and full_source:
            primary_lang = processed_items[0]["detected_lang"]
            await _maybe_save_history(
                db=db,
                user=current_user,
                item_type="ocr_translation",
                source_text=full_source,
                translated_text=full_translated,
                detected_lang=primary_lang,
                metadata_json={"item_count": len(processed_items)},
            )

        sliced, pagination = _paginate_items(processed_items, page, page_size)
        return FrameProcessResponse(
            cache_hit=False,
            output_language=target_lang,  # type: ignore[arg-type]
            direction=direction,
            is_long_text=is_long_text,
            full_source_text=full_source,
            full_translated_text=full_translated,
            notice=notice,
            pagination=pagination,
            items=[VisionTextItem(**it) for it in sliced],
            actions_available=actions_available,
            quota=quota,
        )
    finally:
        del raw_bytes, enhanced_bytes
        gc.collect()


async def _vision_tap_fallback(
    image_bytes: bytes, tap_x: float, tap_y: float, target_lang: str
) -> dict[str, Any] | None:
    """Plus-only silent RAM crop -> multimodal vision fallback (Cloudflare Workers AI -> Gemini)."""
    crop_bytes = await asyncio.to_thread(crop_around_tap, image_bytes, tap_x, tap_y)
    lang_name = get_language_name(target_lang)
    prompt = (
        f"Identify the primary object at the center of this cropped image. "
        f'Return ONLY valid JSON: {{"identified": true|false, "label": "<name strictly in {lang_name}>", '
        f'"raw_class": "<short english noun>", "categories": ["<1-2 short category tags strictly in {lang_name}>"], '
        f'"confidence": 0.0-1.0}}. If you cannot identify the object clearly, set "identified": false.'
    )
    raw = await llm_service.generate_vision(
        system_prompt="You are a precise object identification engine. Never guess or hallucinate. Output strict JSON only.",
        user_prompt=prompt,
        image_bytes=crop_bytes,
        mime_type="image/jpeg",
        max_tokens=220,
    )
    del crop_bytes
    if not raw:
        return None
    try:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        parsed = json.loads(match.group(0) if match else raw)
        if not parsed.get("identified") or float(parsed.get("confidence", 0.0)) < 0.45:
            return None
        label = str(parsed.get("label") or "").strip()
        if not label:
            return None
        raw_class = str(parsed.get("raw_class") or label).strip().lower()
        categories = [str(c).strip() for c in (parsed.get("categories") or []) if str(c).strip()][:3]
        return {
            "label": label,
            "raw_class": raw_class,
            "categories": categories,
            "confidence": round(min(0.99, max(0.45, float(parsed.get("confidence", 0.8)))), 3),
        }
    except Exception:
        return None


@router.post("/tap-identify", response_model=TapIdentifyResponse)
@router.post("/identify", response_model=TapIdentifyResponse, include_in_schema=True)
async def tap_identify(
    file: UploadFile = File(...),
    tap_x: float = Form(default=0.5, ge=0.0, le=1.0),
    tap_y: float = Form(default=0.5, ge=0.0, le=1.0),
    current_user: User = Depends(get_current_user),
) -> TapIdentifyResponse:
    """Tap-to-Identify using YOLO26 ONNX (full-frame + zoomed small-object pass) + Plus vision fallback."""
    settings = get_settings()
    target_lang = normalize_lang(current_user.output_language)
    direction = get_direction(target_lang)

    raw_bytes: bytes | None = None
    try:
        try:
            raw_bytes = await read_upload_limited(file, settings.MAX_FRAME_BYTES)
            validate_image_bytes(raw_bytes, settings.MAX_FRAME_BYTES)
        except InvalidImageError:
            raise APIError(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=get_localized_message("invalid_image", target_lang),
                code="INVALID_IMAGE",
            )

        quota = await enforce_lite_quota(current_user)

        detection = await asyncio.to_thread(yolo_detector.detect_at_tap, raw_bytes, tap_x, tap_y)
        if detection is not None:
            raw_bytes = None
            label, categories = await localize_object_label_and_categories(
                detection.raw_class, detection.categories, target_lang
            )
            return TapIdentifyResponse(
                status="identified",
                source_engine="vision_core",
                label=label,
                raw_class=detection.raw_class,
                categories=categories,
                confidence=detection.confidence,
                bbox=detection.bbox,
                direction=direction,
                more_info_available=(current_user.plan_tier == "plus"),
                upgrade_required=False,
                quota=quota,
            )

        # Primary detector missed -> Plus tier tries silent visual fallback
        if current_user.plan_tier == "plus":
            ai_hit = await _vision_tap_fallback(raw_bytes, tap_x, tap_y, target_lang)
            raw_bytes = None
            if ai_hit:
                box_w, box_h = 0.28, 0.28
                bx = round(max(0.0, min(1.0 - box_w, tap_x - box_w / 2)), 4)
                by = round(max(0.0, min(1.0 - box_h, tap_y - box_h / 2)), 4)
                return TapIdentifyResponse(
                    status="identified",
                    source_engine="vision_ai",
                    label=ai_hit["label"],
                    raw_class=ai_hit["raw_class"],
                    categories=ai_hit["categories"],
                    confidence=ai_hit["confidence"],
                    bbox=[bx, by, box_w, box_h],
                    direction=direction,
                    more_info_available=True,
                    upgrade_required=False,
                    quota=quota,
                )

            return TapIdentifyResponse(
                status="uncertain",
                source_engine="vision_ai",
                message=get_localized_message("object_uncertain_plus", target_lang),
                direction=direction,
                more_info_available=False,
                upgrade_required=False,
                quota=quota,
            )

        raw_bytes = None
        return TapIdentifyResponse(
            status="uncertain",
            source_engine="vision_core",
            message=get_localized_message("object_uncertain_lite", target_lang),
            direction=direction,
            more_info_available=False,
            upgrade_required=True,
            quota=quota,
        )
    finally:
        del raw_bytes
        gc.collect()


@router.post("/text-action", response_model=TextActionResponse)
async def text_action(
    payload: TextActionRequest,
    current_user: User = Depends(get_current_user),
) -> TextActionResponse:
    """Execute full-text translation or concise summarization strictly in user's active output language."""
    target_lang = normalize_lang(current_user.output_language)
    direction = get_direction(target_lang)
    lang_name = get_language_name(target_lang)

    if payload.action == "translate_full":
        lang_res = await detect_language(payload.text)
        translated, unavailable = await translate_text(
            payload.text, target_lang=target_lang, source_lang=lang_res.lang
        )
        result_text = (
            translated
            if not unavailable
            else f"{payload.text}\n\n({get_localized_message('translation_unavailable', target_lang)})"
        )
        return TextActionResponse(
            action="translate_full",
            result_text=result_text,
            output_language=target_lang,  # type: ignore[arg-type]
            direction=direction,
        )

    # Summarize action
    summary = await llm_service.generate_text(
        system_prompt=(
            f"Summarize the following scanned text clearly and accurately in 2-4 concise bullet points "
            f"strictly in {lang_name} ({target_lang}). Do not add facts not present in the source text."
        ),
        messages=[{"role": "user", "content": payload.text[:8000]}],
        max_tokens=400,
        temperature=0.2,
    )
    if not summary:
        # Graceful fallback without 500: truncate & translate first sentences
        snippet = payload.text.strip()[:320]
        translated_snippet, _ = await translate_text(snippet, target_lang=target_lang)
        summary = translated_snippet

    return TextActionResponse(
        action="summarize",
        result_text=summary,
        output_language=target_lang,  # type: ignore[arg-type]
        direction=direction,
    )


@router.post("/tts")
async def synthesize_tts(
    payload: TTSRequest,
    current_user: User = Depends(get_current_user),
) -> StreamingResponse:
    """Server-side `edge-tts` MP3 fallback when browser `speechSynthesis` lacks a locale voice."""
    lang = normalize_lang(payload.language)
    if current_user.plan_tier == "lite" and lang != "en":
        raise APIError(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=get_localized_message("plus_required", current_user.output_language),
            code="PLUS_REQUIRED",
            upgrade_required=True,
        )

    voice = EDGE_TTS_VOICES.get(lang, EDGE_TTS_VOICES["en"])
    try:
        import edge_tts

        async def _synthesize_bytes() -> bytes:
            communicate = edge_tts.Communicate(text=payload.text.strip(), voice=voice)
            audio_chunks: list[bytes] = []
            async for chunk in communicate.stream():
                if chunk.get("type") == "audio" and chunk.get("data"):
                    audio_chunks.append(chunk["data"])
            return b"".join(audio_chunks)

        audio_bytes = await asyncio.wait_for(_synthesize_bytes(), timeout=12.0)
        if not audio_bytes:
            raise RuntimeError("Empty TTS stream")
    except Exception as exc:
        logger.warning("edge-tts failed: %s", type(exc).__name__)
        raise APIError(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=get_localized_message("tts_unavailable", current_user.output_language),
            code="TTS_UNAVAILABLE",
        )

    return StreamingResponse(
        iter([audio_bytes]),
        media_type="audio/mpeg",
        headers={"Cache-Control": "no-store"},
    )
