"""Smart length-based translation router with Redis cache, MyMemory, Lara (no_trace=True), deep-translator, Groq & Gemini."""

from __future__ import annotations

import asyncio
import logging
from typing import Optional

from app.core.config import get_settings
from app.core.http_client import get_http_client
from app.core.redis_client import redis_manager
from app.core.security import sha256_bytes
from app.services.llm_service import llm_service
from app.services.localization import (
    get_language_name,
    localize_category,
    normalize_lang,
)

logger = logging.getLogger(__name__)

# Fast offline baseline translations for the most common COCO objects so localized
# Tap-to-Identify never falls back to raw English even when external APIs are offline.
COMMON_OBJECT_TRANSLATIONS: dict[str, dict[str, str]] = {
    "person": {"ur": "انسان", "ar": "شخص", "tr": "Kişi", "zh": "人"},
    "cat": {"ur": "بلی", "ar": "قطة", "tr": "Kedi", "zh": "猫"},
    "dog": {"ur": "کتا", "ar": "كلب", "tr": "Köpek", "zh": "狗"},
    "car": {"ur": "کار", "ar": "سيارة", "tr": "Araba", "zh": "汽车"},
    "bicycle": {"ur": "سائیکل", "ar": "دراجة هوائية", "tr": "Bisiklet", "zh": "自行车"},
    "motorcycle": {"ur": "موٹر سائیکل", "ar": "دراجة نارية", "tr": "Motosiklet", "zh": "摩托车"},
    "bus": {"ur": "بس", "ar": "حافلة", "tr": "Otobüs", "zh": "公共汽车"},
    "bottle": {"ur": "بوتل", "ar": "زجاجة", "tr": "Şişe", "zh": "瓶子"},
    "cup": {"ur": "کپ", "ar": "كوب", "tr": "Fincan", "zh": "杯子"},
    "chair": {"ur": "کرسی", "ar": "كرسي", "tr": "Sandalye", "zh": "椅子"},
    "laptop": {"ur": "لیپ ٹاپ", "ar": "حاسوب محمول", "tr": "Dizüstü Bilgisayar", "zh": "笔记本电脑"},
    "cell phone": {"ur": "موبائل فون", "ar": "هاتف محمول", "tr": "Cep Telefonu", "zh": "手机"},
    "book": {"ur": "کتاب", "ar": "كتاب", "tr": "Kitap", "zh": "书"},
    "clock": {"ur": "گھڑی", "ar": "ساعة", "tr": "Saat", "zh": "时钟"},
    "backpack": {"ur": "بیگ", "ar": "حقيبة ظهر", "tr": "Sırt Çantası", "zh": "背包"},
    "keyboard": {"ur": "کی بورڈ", "ar": "لوحة مفاتيح", "tr": "Klavye", "zh": "键盘"},
    "mouse": {"ur": "ماؤس", "ar": "فأرة", "tr": "Fare", "zh": "鼠标"},
    "tv": {"ur": "ٹی وی", "ar": "تلفاز", "tr": "Televizyon", "zh": "电视"},
    "apple": {"ur": "سیب", "ar": "تفاحة", "tr": "Elma", "zh": "苹果"},
    "banana": {"ur": "کیلا", "ar": "موزة", "tr": "Muz", "zh": "香蕉"},
    "dining table": {"ur": "میز", "ar": "طاولة طعام", "tr": "Yemek Masası", "zh": "餐桌"},
    "couch": {"ur": "صوفہ", "ar": "أريكة", "tr": "Kanepe", "zh": "沙发"},
    "bed": {"ur": "بستر", "ar": "سرير", "tr": "Yatak", "zh": "床"},
    "potted plant": {"ur": "گملے والا پودا", "ar": "نبات أصيص", "tr": "Saksı Bitkisi", "zh": "盆栽"},
    "umbrella": {"ur": "چھتری", "ar": "مظلة", "tr": "Şemsiye", "zh": "雨伞"},
}

LARA_LANG_MAP = {
    "en": "en-US",
    "ur": "ur-PK",
    "ar": "ar-SA",
    "tr": "tr-TR",
    "zh": "zh-CN",
}

MYMEMORY_LANG_MAP = {
    "en": "en",
    "ur": "ur",
    "ar": "ar",
    "tr": "tr",
    "zh": "zh-CN",
}


async def _translate_mymemory(text: str, source_lang: str, target_lang: str) -> Optional[str]:
    settings = get_settings()
    src = source_lang if source_lang and source_lang != "unknown" else "en"
    src_code = MYMEMORY_LANG_MAP.get(src, src)
    tgt_code = MYMEMORY_LANG_MAP.get(target_lang, target_lang)
    if src_code == tgt_code:
        return text

    params = {"q": text[:490], "langpair": f"{src_code}|{tgt_code}"}
    if settings.MYMEMORY_EMAIL and "@" in settings.MYMEMORY_EMAIL:
        params["de"] = settings.MYMEMORY_EMAIL

    try:
        client = get_http_client()
        resp = await client.get(
            "https://api.mymemory.translated.net/get",
            params=params,
            timeout=3.5,
        )
        if resp.status_code != 200:
            return None
        data = resp.json()
        translated = (data.get("responseData", {}).get("translatedText") or "").strip()
        status = int(data.get("responseStatus", 200))
        if status == 200 and translated and "MYMEMORY WARNING" not in translated.upper():
            return translated
    except Exception as exc:
        logger.debug("MyMemory translation failed: %s", type(exc).__name__)
    return None


async def _translate_lara(text: str, source_lang: str, target_lang: str) -> Optional[str]:
    """Translate medium strings via Lara Translate SDK with strict `no_trace=True`."""
    settings = get_settings()
    key_id = (settings.LARA_ACCESS_KEY_ID or "").strip()
    key_secret = (settings.LARA_ACCESS_KEY_SECRET or "").strip()
    if not key_id or not key_secret or key_id.endswith("..."):
        return None

    def _sync_lara() -> Optional[str]:
        try:
            from lara_sdk import AccessKey, Translator  # type: ignore[import-untyped]
            auth = AccessKey(id=key_id, secret=key_secret)
        except ImportError:
            try:
                from lara_sdk import Credentials, Translator  # type: ignore[import-untyped]
                auth = Credentials(access_key_id=key_id, access_key_secret=key_secret)
            except ImportError:
                return None

        translator = Translator(auth)
        src_locale = LARA_LANG_MAP.get(source_lang) if source_lang != "unknown" else None
        tgt_locale = LARA_LANG_MAP.get(target_lang, "en-US")
        res = translator.translate(
            text,
            source=src_locale,
            target=tgt_locale,
            no_trace=True,
        )
        translated = getattr(res, "translation", None)
        return str(translated).strip() if translated else None

    try:
        return await asyncio.wait_for(asyncio.to_thread(_sync_lara), timeout=12.0)
    except Exception as exc:
        logger.debug("Lara translation failed: %s", type(exc).__name__)
        return None


def _split_into_chunks(text: str, max_len: int) -> list[str]:
    """Split long text on paragraph/sentence boundaries without cutting words mid-token."""
    if len(text) <= max_len:
        return [text]
    chunks: list[str] = []
    current: list[str] = []
    cur_len = 0
    for para in text.splitlines():
        piece = para.strip()
        if not piece:
            continue
        if len(piece) > max_len:
            if current:
                chunks.append("\n".join(current))
                current, cur_len = [], 0
            words = piece.split()
            line_buf: list[str] = []
            line_len = 0
            for w in words:
                if line_len + len(w) + 1 > max_len and line_buf:
                    chunks.append(" ".join(line_buf))
                    line_buf, line_len = [w], len(w)
                else:
                    line_buf.append(w)
                    line_len += len(w) + 1
            if line_buf:
                chunks.append(" ".join(line_buf))
        elif cur_len + len(piece) + 1 > max_len and current:
            chunks.append("\n".join(current))
            current, cur_len = [piece], len(piece)
        else:
            current.append(piece)
            cur_len += len(piece) + 1
    if current:
        chunks.append("\n".join(current))
    return chunks or [text[:max_len]]


async def _translate_deep_translator(text: str, source_lang: str, target_lang: str) -> Optional[str]:
    """Fallback translation via deep-translator (Google Web), chunked cleanly for long texts."""
    tgt = "zh-CN" if target_lang == "zh" else target_lang
    src = "auto" if not source_lang or source_lang == "unknown" else source_lang

    def _sync_dt() -> Optional[str]:
        try:
            from deep_translator import GoogleTranslator  # type: ignore[import-untyped]
        except ImportError:
            return None
        translator = GoogleTranslator(source=src, target=tgt)
        parts: list[str] = []
        for chunk in _split_into_chunks(text[:8000], 1500):
            res = translator.translate(chunk)
            if not res:
                return None
            parts.append(str(res).strip())
        return "\n".join(parts).strip() if parts else None

    try:
        return await asyncio.wait_for(asyncio.to_thread(_sync_dt), timeout=10.0)
    except Exception as exc:
        logger.debug("deep-translator fallback failed: %s", type(exc).__name__)
        return None


async def _translate_llm(text: str, target_lang: str) -> Optional[str]:
    """Translate long or fallback text via Groq -> Gemini (chunked cleanly for very long texts)."""
    target_name = get_language_name(target_lang)
    chunks = _split_into_chunks(text[:9000], 2200)
    translated_parts: list[str] = []
    for chunk in chunks:
        reply = await llm_service.generate_text(
            system_prompt=(
                f"You are a precise translator. Translate the user's text faithfully into {target_name} ({target_lang}). "
                "Preserve paragraph breaks. Output ONLY the translated text with no quotes, explanations, or commentary."
            ),
            messages=[{"role": "user", "content": chunk}],
            max_tokens=2048,
            temperature=0.1,
        )
        if not reply:
            return None
        translated_parts.append(reply.strip())
    return "\n".join(translated_parts).strip() if translated_parts else None


async def translate_text(
    text: str,
    target_lang: str,
    source_lang: str = "unknown",
) -> tuple[str, bool]:
    """Translate text into `target_lang` using the length-based failover router.

    Returns `(translated_text, is_unavailable)`.
    - Short (`<= 120` chars): MyMemory -> deep-translator -> Groq/Gemini
    - Medium (`121-500` chars): Lara (`no_trace=True`) -> deep-translator -> Groq/Gemini
    - Long (`> 500` chars): Groq/Gemini -> deep-translator
    - Total outage: returns `(original_text, True)` without raising 500.
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return "", False

    tgt = normalize_lang(target_lang)
    src = (source_lang or "unknown").strip().lower()
    if src == tgt:
        return cleaned, False

    text_hash = sha256_bytes(f"{src}:{cleaned}".encode("utf-8"))
    cached = await redis_manager.get_translation_cache(tgt, text_hash)
    if cached:
        return cached, False

    length = len(cleaned)
    translated: Optional[str] = None

    if length <= 120:
        translated = await _translate_mymemory(cleaned, src, tgt)
        if not translated:
            translated = await _translate_deep_translator(cleaned, src, tgt)
        if not translated:
            translated = await _translate_llm(cleaned, tgt)
    elif length <= 500:
        translated = await _translate_lara(cleaned, src, tgt)
        if not translated:
            translated = await _translate_deep_translator(cleaned, src, tgt)
        if not translated:
            translated = await _translate_llm(cleaned, tgt)
    else:
        translated = await _translate_llm(cleaned, tgt)
        if not translated:
            translated = await _translate_deep_translator(cleaned, src, tgt)
        if not translated:
            # Final chunked MyMemory resilience fallback for very long texts
            mm_parts: list[str] = []
            for chunk in _split_into_chunks(cleaned[:2400], 450):
                mm_out = await _translate_mymemory(chunk, src, tgt)
                if not mm_out:
                    mm_parts = []
                    break
                mm_parts.append(mm_out)
            if mm_parts:
                translated = "\n".join(mm_parts)

    if translated:
        await redis_manager.set_translation_cache(tgt, text_hash, translated)
        return translated, False

    return cleaned, True


async def localize_object_label_and_categories(
    raw_class: str,
    raw_categories: list[str],
    target_lang: str,
) -> tuple[str, list[str]]:
    """Enforce Section 9: translate YOLO object label & categories into user's active output language."""
    tgt = normalize_lang(target_lang)
    cls_key = raw_class.strip().lower()

    if tgt == "en":
        localized_label = raw_class.strip().title()
    else:
        preset = COMMON_OBJECT_TRANSLATIONS.get(cls_key, {}).get(tgt)
        if preset:
            localized_label = preset
        else:
            translated, unavailable = await translate_text(raw_class, target_lang=tgt, source_lang="en")
            localized_label = translated if not unavailable else raw_class.strip().title()

    localized_cats: list[str] = []
    for cat in raw_categories:
        cat_clean = cat.strip().lower()
        localized = localize_category(cat_clean, tgt)
        if tgt != "en" and localized.lower() == cat_clean:
            translated_cat, _ = await translate_text(cat, target_lang=tgt, source_lang="en")
            localized = translated_cat
        localized_cats.append(localized)

    return localized_label, localized_cats
