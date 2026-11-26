"""3-Tier OCR Cascade: OCR.space API (3.5s) -> Local RapidOCR ONNX -> Gemini 2.5 Flash (Plus)."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import dataclass
from typing import Optional

import httpx

from app.core.config import get_settings
from app.services.llm_service import llm_service

logger = logging.getLogger(__name__)


@dataclass
class OCRBlock:
    text: str
    bbox: list[float]  # normalized [x, y, w, h] in [0.0, 1.0]
    confidence: float = 0.9


_rapid_ocr_engine = None
_rapid_ocr_attempted = False


def _get_rapid_ocr():
    global _rapid_ocr_engine, _rapid_ocr_attempted
    if _rapid_ocr_attempted:
        return _rapid_ocr_engine
    _rapid_ocr_attempted = True
    try:
        from rapidocr_onnxruntime import RapidOCR  # type: ignore[import-untyped]

        _rapid_ocr_engine = RapidOCR()
        logger.info("Initialized local RapidOCR ONNX fallback engine.")
    except Exception as exc:
        logger.info("RapidOCR ONNX unavailable (%s).", type(exc).__name__)
        _rapid_ocr_engine = None
    return _rapid_ocr_engine


async def _ocr_via_ocrspace(
    jpeg_bytes: bytes, img_w: int, img_h: int
) -> Optional[list[OCRBlock]]:
    """Primary Tier 1: OCR.space API with strict 3.5s timeout and line overlay boxes."""
    settings = get_settings()
    api_key = (settings.OCR_SPACE_API_KEY or "").strip()
    if not api_key or api_key.endswith("..."):
        return None

    try:
        async with httpx.AsyncClient(timeout=3.5) as client:
            resp = await client.post(
                "https://api.ocr.space/parse/image",
                headers={"apikey": api_key},
                data={
                    "language": "auto",
                    "isOverlayRequired": "true",
                    "OCREngine": "2",
                    "scale": "true",
                },
                files={"file": ("frame.jpg", jpeg_bytes, "image/jpeg")},
            )
            if resp.status_code != 200:
                return None
            payload = resp.json()
            if payload.get("IsErroredOnProcessing"):
                return None

            blocks: list[OCRBlock] = []
            for parsed in payload.get("ParsedResults") or []:
                overlay = parsed.get("TextOverlay") or {}
                lines = overlay.get("Lines") or []
                if lines:
                    for line in lines:
                        line_text = (line.get("LineText") or "").strip()
                        if not line_text:
                            continue
                        words = line.get("Words") or []
                        if words and img_w > 0 and img_h > 0:
                            min_x = min(float(w.get("Left", 0)) for w in words)
                            min_y = min(float(w.get("Top", 0)) for w in words)
                            max_x = max(
                                float(w.get("Left", 0)) + float(w.get("Width", 0)) for w in words
                            )
                            max_y = max(
                                float(w.get("Top", 0)) + float(w.get("Height", 0)) for w in words
                            )
                            bbox = [
                                round(max(0.0, min(1.0, min_x / img_w)), 4),
                                round(max(0.0, min(1.0, min_y / img_h)), 4),
                                round(max(0.02, min(1.0, (max_x - min_x) / img_w)), 4),
                                round(max(0.02, min(1.0, (max_y - min_y) / img_h)), 4),
                            ]
                        else:
                            bbox = [0.08, 0.12, 0.84, 0.12]
                        blocks.append(OCRBlock(text=line_text, bbox=bbox, confidence=0.92))
                else:
                    raw_text = (parsed.get("ParsedText") or "").strip()
                    if raw_text:
                        for idx, line_str in enumerate(
                            [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
                        ):
                            y_pos = min(0.85, 0.1 + idx * 0.12)
                            blocks.append(
                                OCRBlock(text=line_str, bbox=[0.08, round(y_pos, 4), 0.84, 0.1], confidence=0.88)
                            )
            return blocks
    except Exception as exc:
        logger.debug("OCR.space failed: %s", type(exc).__name__)
        return None


async def _ocr_via_rapidocr(
    jpeg_bytes: bytes, img_w: int, img_h: int
) -> Optional[list[OCRBlock]]:
    """Fallback Tier 2: Local RapidOCR (onnxruntime CPU)."""
    engine = _get_rapid_ocr()
    if engine is None:
        return None

    def _run_sync() -> list[OCRBlock]:
        result, _ = engine(jpeg_bytes)
        if not result:
            return []
        blocks: list[OCRBlock] = []
        for entry in result:
            poly, text, conf = entry[0], str(entry[1]).strip(), float(entry[2])
            if not text:
                continue
            xs = [float(pt[0]) for pt in poly]
            ys = [float(pt[1]) for pt in poly]
            min_x, max_x = min(xs), max(xs)
            min_y, max_y = min(ys), max(ys)
            bbox = [
                round(max(0.0, min(1.0, min_x / max(1, img_w))), 4),
                round(max(0.0, min(1.0, min_y / max(1, img_h))), 4),
                round(max(0.02, min(1.0, (max_x - min_x) / max(1, img_w))), 4),
                round(max(0.02, min(1.0, (max_y - min_y) / max(1, img_h))), 4),
            ]
            blocks.append(OCRBlock(text=text, bbox=bbox, confidence=round(conf, 3)))
        return blocks

    try:
        return await asyncio.wait_for(asyncio.to_thread(_run_sync), timeout=8.0)
    except Exception as exc:
        logger.warning("RapidOCR failed: %s", type(exc).__name__)
        return None


async def _ocr_via_gemini(jpeg_bytes: bytes) -> Optional[list[OCRBlock]]:
    """Fallback Tier 3 (Plus users only): Gemini 2.5 Flash structured text extraction."""
    prompt = (
        "Extract every readable text block from this image. "
        'Return ONLY valid JSON: {"blocks": [{"text": "...", "bbox": [x, y, w, h]}]} '
        "where bbox values are normalized floats between 0.0 and 1.0. "
        'If there is no readable text, return {"blocks": []}.'
    )
    raw = await llm_service.generate_vision(
        system_prompt="You are an accurate OCR extractor. Output strict JSON only.",
        user_prompt=prompt,
        image_bytes=jpeg_bytes,
        mime_type="image/jpeg",
        max_tokens=700,
    )
    if not raw:
        return None

    try:
        json_match = re.search(r"\{.*\}", raw, re.DOTALL)
        parsed = json.loads(json_match.group(0) if json_match else raw)
        blocks: list[OCRBlock] = []
        for idx, item in enumerate(parsed.get("blocks") or []):
            text = str(item.get("text") or "").strip()
            if not text:
                continue
            bbox = item.get("bbox")
            if isinstance(bbox, list) and len(bbox) == 4:
                norm_bbox = [round(max(0.0, min(1.0, float(v))), 4) for v in bbox]
            else:
                norm_bbox = [0.08, round(min(0.85, 0.1 + idx * 0.12), 4), 0.84, 0.1]
            blocks.append(OCRBlock(text=text, bbox=norm_bbox, confidence=0.9))
        return blocks
    except Exception as exc:
        logger.debug("Gemini OCR parse failed: %s", type(exc).__name__)
        return None


async def extract_text_blocks(
    jpeg_bytes: bytes,
    img_w: int,
    img_h: int,
    allow_gemini_fallback: bool = False,
) -> list[OCRBlock]:
    """Run 3-tier OCR cascade with zero-crash graceful degradation."""
    blocks = await _ocr_via_ocrspace(jpeg_bytes, img_w, img_h)
    if blocks:
        return blocks

    blocks = await _ocr_via_rapidocr(jpeg_bytes, img_w, img_h)
    if blocks:
        return blocks

    if allow_gemini_fallback:
        blocks = await _ocr_via_gemini(jpeg_bytes)
        if blocks:
            return blocks

    return []
