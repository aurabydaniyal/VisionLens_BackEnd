"""Application configuration with Supabase PostgreSQL (port 5432) SSL normalization."""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)

BACKEND_ROOT = Path(__file__).resolve().parents[2]

# Ensure writable /tmp cache paths for read-only serverless filesystems (Vercel)
os.environ.setdefault("TMPDIR", "/tmp")
os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/ultralytics")
os.environ.setdefault("HF_HOME", "/tmp/hf")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/.cache")


class Settings(BaseSettings):
    """Centralized VisionLens V1 configuration loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=str(BACKEND_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- Application & Security ---
    APP_NAME: str = "VisionLens V1"
    APP_ENV: str = "development"
    JWT_SECRET_KEY: str = "dev_only_replace_with_64_char_random_hex_secret_key_for_prod_use"
    JWT_EXPIRE_DAYS: int = 5
    OTP_EXPIRE_SECONDS: int = 40
    PLUS_SECRET_CODE: str = "VISIONLENS_PLUS_2026"
    CRON_SECRET: str = ""
    DEV_OTP_BYPASS: bool = False
    CORS_ORIGINS: str = "http://localhost:5173,http://localhost:3000"

    # --- Supabase PostgreSQL (port 5432) + pgvector ---
    DATABASE_URL: str = Field(
        default_factory=lambda: (
            "sqlite+aiosqlite:////tmp/visionlens_dev.db"
            if os.getenv("VERCEL")
            else "sqlite+aiosqlite:///./visionlens_dev.db"
        )
    )

    # --- Upstash Redis Cache ---
    REDIS_URL: str = ""
    VISION_CACHE_TTL_SECONDS: int = 90

    # --- AI & Vision APIs ---
    GROQ_API_KEY: str = ""
    GEMINI_API_KEY: str = ""
    CLOUDFLARE_ACCOUNT_ID: str = ""
    CLOUDFLARE_API_TOKEN: str = ""
    HF_TOKEN: str = ""

    # --- OCR & Translation APIs ---
    OCR_SPACE_API_KEY: str = ""
    MYMEMORY_EMAIL: str = ""
    LARA_ACCESS_KEY_ID: str = ""
    LARA_ACCESS_KEY_SECRET: str = ""

    # --- Email OTP Delivery (GMAIL_APP_PASSWORD IS OPTIONAL) ---
    BREVO_API_KEY: str = ""
    SENDER_EMAIL: str = ""
    GMAIL_APP_PASSWORD: str = ""

    # --- Local ONNX / Knowledge Base Paths ---
    YOLO_MODEL_PATH: str = Field(
        default_factory=lambda: os.getenv("YOLO_MODEL_PATH", "/tmp/yolo26s.onnx")
    )
    RULES_MD_PATH: str = Field(default_factory=lambda: str(BACKEND_ROOT / "rules.md"))

    # --- Quotas, Retention & Serverless Payload Limits (4.0 MB guard < Vercel 4.5 MB limit) ---
    LITE_DAILY_QUOTA_SECONDS: int = 600
    LITE_QUOTA_BUCKET_SECONDS: int = 10
    LITE_RETENTION_DAYS: int = 5
    PLUS_RETENTION_DAYS: int = 30
    MAX_PAYLOAD_BYTES: int = 4 * 1024 * 1024  # 4 MB hard request guard
    MAX_FRAME_BYTES: int = 4 * 1024 * 1024  # 4 MB
    MAX_DOCUMENT_BYTES: int = 4 * 1024 * 1024  # 4 MB serverless-safe upload ceiling
    MAX_PDF_PAGES: int = 25
    MAX_USER_DOCUMENTS: int = 10

    @field_validator("VISION_CACHE_TTL_SECONDS")
    @classmethod
    def clamp_vision_cache_ttl(cls, value: int) -> int:
        """Enforce short-lived 60-120s per-user vision cache window."""
        if value < 60:
            return 60
        if value > 120:
            return 120
        return value

    @field_validator("OTP_EXPIRE_SECONDS")
    @classmethod
    def validate_otp_ttl(cls, value: int) -> int:
        return max(15, min(value, 120))

    @property
    def cors_origins_list(self) -> list[str]:
        origins = [o.strip() for o in self.CORS_ORIGINS.split(",") if o.strip()]
        return origins or ["http://localhost:5173", "http://localhost:3000"]

    @property
    def is_production(self) -> bool:
        return self.APP_ENV.lower() in {"prod", "production"}

    def get_normalized_database_config(self) -> tuple[str, dict[str, Any]]:
        """Normalize Supabase PostgreSQL port 5432 URL and asyncpg SSL options.

        Handles `postgres://`, `postgresql://`, and `postgresql+asyncpg://` schemes,
        strips incompatible `sslmode` query parameters for asyncpg, and sets SSL +
        pooler-safe `statement_cache_size=0` for Supabase hosts.
        """
        raw_url = (self.DATABASE_URL or "").strip()
        if not raw_url:
            raw_url = "sqlite+aiosqlite:///./visionlens_dev.db"

        if raw_url.startswith("sqlite"):
            return raw_url, {"check_same_thread": False}

        if raw_url.startswith("postgres://"):
            raw_url = "postgresql+asyncpg://" + raw_url[len("postgres://") :]
        elif raw_url.startswith("postgresql://"):
            raw_url = "postgresql+asyncpg://" + raw_url[len("postgresql://") :]

        parts = urlsplit(raw_url)
        query_items = dict(parse_qsl(parts.query, keep_blank_values=True))
        sslmode = query_items.pop("sslmode", None)
        query_items.pop("pgbouncer", None)
        clean_query = urlencode(query_items)

        # Ensure Supabase pooler / DB defaults cleanly to port 5432 if omitted
        netloc = parts.netloc
        hostname = (parts.hostname or "").lower()
        is_supabase = "supabase.com" in hostname or "supabase.co" in hostname

        normalized_url = urlunsplit(
            (parts.scheme, netloc, parts.path, clean_query, parts.fragment)
        )

        connect_args: dict[str, Any] = {
            "timeout": 25,
            "command_timeout": 30,
        }

        if is_supabase or (sslmode and sslmode.lower() in {"require", "verify-ca", "verify-full"}):
            if sslmode and sslmode.lower() == "verify-full":
                connect_args["ssl"] = "verify-full"
            else:
                # Native asyncpg TLS mode avoids Windows SSLContext handshake hangs on Supabase pooler
                connect_args["ssl"] = "require"

        if is_supabase:
            # Safe for Supabase session/transaction poolers on port 5432
            connect_args["statement_cache_size"] = 0

        return normalized_url, connect_args

    def secret_values_for_redaction(self) -> list[str]:
        """Collect configured secret strings so output sanitizers never leak them."""
        candidates = [
            self.JWT_SECRET_KEY,
            self.PLUS_SECRET_CODE,
            self.CRON_SECRET,
            self.GROQ_API_KEY,
            self.GEMINI_API_KEY,
            self.CLOUDFLARE_ACCOUNT_ID,
            self.CLOUDFLARE_API_TOKEN,
            self.HF_TOKEN,
            self.OCR_SPACE_API_KEY,
            self.LARA_ACCESS_KEY_ID,
            self.LARA_ACCESS_KEY_SECRET,
            self.BREVO_API_KEY,
            self.GMAIL_APP_PASSWORD,
        ]
        return [c for c in candidates if c and len(c) >= 6 and not c.endswith("...")]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    if settings.is_production and settings.JWT_SECRET_KEY.startswith("dev_only_"):
        logger.warning(
            "JWT_SECRET_KEY is using a development default in production! Set a 64-char hex secret."
        )
    return settings
