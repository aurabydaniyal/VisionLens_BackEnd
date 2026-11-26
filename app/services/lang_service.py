"""Unicode Script Guard (<1ms) + lingua-py confidence ranking + LLM fallback language detector."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Optional

from app.services.llm_service import llm_service
from app.services.localization import get_language_name

logger = logging.getLogger(__name__)

# Urdu-specific characters not used in standard Arabic orthography
URDU_UNIQUE_CHARS = set("ٹڈڑئےںہھپچژگ")
TURKISH_UNIQUE_CHARS = set("ğĞşŞıİ")
ARABIC_RANGE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]")
CJK_RANGE = re.compile(r"[\u4E00-\u9FFF]")
HIRAGANA_KATAKANA = re.compile(r"[\u3040-\u30FF]")
HANGUL_RANGE = re.compile(r"[\uAC00-\uD7AF]")
DEVANAGARI_RANGE = re.compile(r"[\u0900-\u097F]")
CYRILLIC_RANGE = re.compile(r"[\u0400-\u04FF]")
LATIN_RANGE = re.compile(r"[A-Za-z]")


@dataclass
class LanguageDetectionResult:
    lang: str
    lang_name: str
    confidence: float
    alternatives: list[dict[str, float | str]] = field(default_factory=list)


_lingua_detector = None
_lingua_initialized = False


def _get_lingua_detector():
    """Lazy-load a RAM-optimized lingua-py detector (5 output + 12 global languages, low-accuracy mode)."""
    global _lingua_detector, _lingua_initialized
    if _lingua_initialized:
        return _lingua_detector
    _lingua_initialized = True
    try:
        from lingua import Language, LanguageDetectorBuilder

        # Strictly 5 output languages + 12 most common global sign/document languages
        languages = [
            Language.ENGLISH,
            Language.URDU,
            Language.ARABIC,
            Language.TURKISH,
            Language.CHINESE,
            Language.FRENCH,
            Language.SPANISH,
            Language.GERMAN,
            Language.HINDI,
            Language.PERSIAN,
            Language.RUSSIAN,
            Language.JAPANESE,
            Language.KOREAN,
            Language.PORTUGUESE,
            Language.ITALIAN,
            Language.DUTCH,
            Language.BENGALI,
        ]
        _lingua_detector = (
            LanguageDetectorBuilder.from_languages(*languages)
            .with_low_accuracy_mode()
            .build()
        )
    except Exception:
        _lingua_detector = None
    return _lingua_detector


def _unicode_script_guard(text: str) -> Optional[LanguageDetectionResult]:
    """Deterministic sub-millisecond Unicode script classifier."""
    cleaned = text.strip()
    if not cleaned:
        return None

    arabic_hits = len(ARABIC_RANGE.findall(cleaned))
    cjk_hits = len(CJK_RANGE.findall(cleaned))
    jp_hits = len(HIRAGANA_KATAKANA.findall(cleaned))
    ko_hits = len(HANGUL_RANGE.findall(cleaned))
    hi_hits = len(DEVANAGARI_RANGE.findall(cleaned))
    ru_hits = len(CYRILLIC_RANGE.findall(cleaned))
    latin_hits = len(LATIN_RANGE.findall(cleaned))

    total_letters = arabic_hits + cjk_hits + jp_hits + ko_hits + hi_hits + ru_hits + latin_hits
    if total_letters == 0:
        return None

    if jp_hits >= 2:
        return LanguageDetectionResult("ja", "Japanese", 0.96, [{"lang": "ja", "score": 0.96}])

    if ko_hits >= 2 and ko_hits / total_letters >= 0.35:
        return LanguageDetectionResult("ko", "Korean", 0.97, [{"lang": "ko", "score": 0.97}])

    if cjk_hits >= 2 and cjk_hits / total_letters >= 0.4:
        return LanguageDetectionResult("zh", "Chinese", 0.97, [{"lang": "zh", "score": 0.97}])

    if hi_hits >= 2 and hi_hits / total_letters >= 0.4:
        return LanguageDetectionResult("hi", "Hindi", 0.96, [{"lang": "hi", "score": 0.96}])

    if ru_hits >= 2 and ru_hits / total_letters >= 0.4:
        return LanguageDetectionResult("ru", "Russian", 0.96, [{"lang": "ru", "score": 0.96}])

    if arabic_hits >= 2 and arabic_hits / total_letters >= 0.4:
        urdu_markers = sum(1 for ch in cleaned if ch in URDU_UNIQUE_CHARS)
        if urdu_markers >= 1:
            return LanguageDetectionResult(
                "ur",
                "Urdu",
                0.96,
                [{"lang": "ur", "score": 0.96}, {"lang": "ar", "score": 0.04}],
            )
        return LanguageDetectionResult(
            "ar",
            "Arabic",
            0.91,
            [{"lang": "ar", "score": 0.91}, {"lang": "ur", "score": 0.09}],
        )

    if latin_hits >= 2 and any(ch in TURKISH_UNIQUE_CHARS for ch in cleaned):
        return LanguageDetectionResult(
            "tr",
            "Turkish",
            0.93,
            [{"lang": "tr", "score": 0.93}, {"lang": "en", "score": 0.07}],
        )

    return None


_langdetect_ready = False
_langdetect_attempted = False


ENGLISH_COMMON_WORDS = {
    "the", "and", "to", "of", "in", "for", "is", "on", "with", "at", "by", "from",
    "welcome", "exit", "open", "closed", "real", "time", "assistant", "station",
    "gate", "floor", "warning", "caution", "please", "thank", "you", "this", "that",
}


def _ensure_langdetect() -> bool:
    """Lazy-init lightweight pure-Python langdetect (~1 MB) with deterministic seed."""
    global _langdetect_ready, _langdetect_attempted
    if _langdetect_attempted:
        return _langdetect_ready
    _langdetect_attempted = True
    try:
        from langdetect import DetectorFactory  # type: ignore[import-untyped]

        DetectorFactory.seed = 0
        _langdetect_ready = True
    except Exception:
        _langdetect_ready = False
    return _langdetect_ready


def detect_language_sync(text: str) -> LanguageDetectionResult:
    """Fast local language detection (<5ms) via Unicode Script Guard + lingua/langdetect."""
    cleaned = (text or "").strip()
    if len(cleaned) < 2:
        return LanguageDetectionResult("unknown", "Unknown", 0.0, [])

    script_hit = _unicode_script_guard(cleaned)
    if script_hit is not None and script_hit.lang not in {"ar"}:
        return script_hit

    # Prefer lingua if installed locally; otherwise use lightweight langdetect (~1 MB on Vercel)
    detector = _get_lingua_detector()
    if detector is not None:
        try:
            values = detector.compute_language_confidence_values(cleaned)
            if values:
                top_items = values[:3]
                alts = [
                    {
                        "lang": item.language.iso_code_639_1.name.lower(),
                        "score": round(float(item.value), 3),
                    }
                    for item in top_items
                ]
                best_lang = str(alts[0]["lang"])
                best_score = float(alts[0]["score"])
                if script_hit is not None and script_hit.lang == "ar" and best_lang not in {"ar", "ur", "fa"}:
                    return script_hit
                if best_score >= 0.25:
                    return LanguageDetectionResult(
                        lang=best_lang,
                        lang_name=get_language_name(best_lang),
                        confidence=best_score,
                        alternatives=alts,
                    )
        except Exception as exc:
            logger.debug("lingua-py detection fallback: %s", type(exc).__name__)

    if _ensure_langdetect():
        try:
            from langdetect import detect_langs  # type: ignore[import-untyped]

            probs = detect_langs(cleaned)
            if probs:
                alts = [
                    {
                        "lang": p.lang.split("-")[0].lower(),
                        "score": round(float(p.prob), 3),
                    }
                    for p in probs[:3]
                ]
                best_lang = str(alts[0]["lang"])
                best_score = float(alts[0]["score"])
                if script_hit is not None and script_hit.lang == "ar" and best_lang not in {"ar", "ur", "fa"}:
                    return script_hit
                # Guard short English UI/sign strings with brand words from Latin-script false positives
                words = set(re.findall(r"[a-z]+", cleaned.lower()))
                en_hits = len(words & ENGLISH_COMMON_WORDS)
                if best_lang != "en" and en_hits >= 2 and not any(ord(c) > 127 for c in cleaned):
                    best_lang = "en"
                    best_score = max(best_score, 0.85)
                    alts = [{"lang": "en", "score": best_score}, *alts[:2]]
                if best_score >= 0.3:
                    return LanguageDetectionResult(
                        lang=best_lang,
                        lang_name=get_language_name(best_lang),
                        confidence=best_score,
                        alternatives=alts,
                    )
        except Exception as exc:
            logger.debug("langdetect fallback: %s", type(exc).__name__)

    if script_hit is not None:
        return script_hit

    # Lightweight ASCII/English heuristic fallback
    if LATIN_RANGE.search(cleaned):
        return LanguageDetectionResult("en", "English", 0.72, [{"lang": "en", "score": 0.72}])

    return LanguageDetectionResult("unknown", "Unknown", 0.0, [])


async def detect_language(text: str) -> LanguageDetectionResult:
    """Detect language locally, falling back to Groq/Gemini only if uncertain."""
    local = detect_language_sync(text)
    if local.lang != "unknown" and local.confidence >= 0.55:
        return local

    cleaned = (text or "").strip()
    if len(cleaned) < 3:
        return local

    # Fallback 1 & 2: Groq -> Gemini fast ISO-639-1 classifier
    reply = await llm_service.generate_text(
        system_prompt=(
            "You are a language identification classifier. "
            "Reply ONLY with the lowercase 2-letter ISO-639-1 language code (e.g. en, ur, ar, tr, zh, fr, es, de) "
            "or 'unknown'."
        ),
        messages=[{"role": "user", "content": cleaned[:400]}],
        max_tokens=64,
        temperature=0.0,
    )
    if reply:
        code = re.sub(r"[^a-z]", "", reply.lower())[:2]
        if len(code) == 2:
            return LanguageDetectionResult(
                lang=code,
                lang_name=get_language_name(code),
                confidence=0.82,
                alternatives=[{"lang": code, "score": 0.82}],
            )

    return local
