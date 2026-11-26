"""Cryptographic utilities: 5-day JWT + token_version, SHA-256 40s OTP, constant-time checks."""

from __future__ import annotations

import hashlib
import hmac
import secrets
from datetime import datetime, timedelta, timezone
from typing import Any
from uuid import uuid4

from jose import JWTError, jwt

from app.core.config import get_settings

JWT_ALGORITHM = "HS256"
JWT_ISSUER = "visionlens-v1"


class InvalidTokenError(Exception):
    """Raised when a bearer JWT is missing, expired, malformed, or revoked."""


def normalize_email(email: str) -> str:
    """Canonical lowercase email representation for 1-email = 1-account enforcement."""
    return email.strip().lower()


def generate_otp() -> str:
    """Generate a cryptographically secure 6-digit numeric OTP."""
    return f"{secrets.randbelow(1_000_000):06d}"


def hash_otp(email: str, otp: str) -> str:
    """Derive a keyed HMAC-SHA256 digest of an OTP scoped to a specific email."""
    settings = get_settings()
    canonical = f"{normalize_email(email)}:{otp.strip()}".encode("utf-8")
    key = settings.JWT_SECRET_KEY.encode("utf-8")
    return hmac.new(key, canonical, hashlib.sha256).hexdigest()


def verify_otp_hash(email: str, otp: str, expected_hash: str) -> bool:
    """Constant-time verification of a 6-digit OTP against its stored digest."""
    if not otp or not expected_hash:
        return False
    computed = hash_otp(email, otp)
    return hmac.compare_digest(computed, expected_hash)


def verify_plus_secret_code(candidate: str) -> bool:
    """Constant-time verification of the server-side Plus passkey."""
    settings = get_settings()
    expected = (settings.PLUS_SECRET_CODE or "").strip()
    if not expected or not candidate:
        return False
    return hmac.compare_digest(candidate.strip().encode("utf-8"), expected.encode("utf-8"))


def create_access_token(user_id: str, token_version: int) -> str:
    """Create a signed 5-day JWT embedding token_version for instant logout revocation."""
    settings = get_settings()
    now = datetime.now(timezone.utc)
    expires = now + timedelta(days=settings.JWT_EXPIRE_DAYS)
    payload: dict[str, Any] = {
        "sub": str(user_id),
        "ver": int(token_version),
        "iss": JWT_ISSUER,
        "iat": int(now.timestamp()),
        "exp": int(expires.timestamp()),
        "jti": str(uuid4()),
    }
    return jwt.encode(payload, settings.JWT_SECRET_KEY, algorithm=JWT_ALGORITHM)


def decode_access_token(token: str) -> dict[str, Any]:
    """Verify JWT signature, issuer, expiration, and required claims."""
    settings = get_settings()
    try:
        payload = jwt.decode(
            token,
            settings.JWT_SECRET_KEY,
            algorithms=[JWT_ALGORITHM],
            issuer=JWT_ISSUER,
        )
    except JWTError as exc:
        raise InvalidTokenError("Invalid or expired authentication token.") from exc

    if not payload.get("sub") or "ver" not in payload:
        raise InvalidTokenError("Malformed authentication token claims.")
    return payload


def sha256_bytes(data: bytes) -> str:
    """Fast SHA-256 hex digest for frames, cache keys, and document deduplication."""
    return hashlib.sha256(data).hexdigest()
