"""Email OTP delivery: Brevo API (3.5s) -> optional Gmail SMTP fallback -> DEV_OTP_BYPASS."""

from __future__ import annotations

import asyncio
import logging
import smtplib
from email.message import EmailMessage
from typing import Optional

from app.core.config import get_settings
from app.core.http_client import get_http_client

logger = logging.getLogger(__name__)


class EmailDeliveryUnavailableError(Exception):
    """Raised when every configured email OTP provider fails."""


def _build_otp_html(otp: str, expires_seconds: int) -> str:
    return f"""
    <div style="font-family:Inter,Arial,sans-serif;background:#09090b;color:#f4f4f5;padding:32px;border-radius:16px;max-width:480px;margin:auto;">
      <h2 style="margin:0 0 8px;color:#ffffff;">VisionLens V1</h2>
      <p style="color:#a1a1aa;margin:0 0 24px;font-size:14px;">See the World. Understand Everything.</p>
      <p style="font-size:15px;margin:0 0 16px;">Use this one-time verification code to sign in:</p>
      <div style="font-size:32px;font-weight:700;letter-spacing:8px;text-align:center;background:#18181b;border:1px solid #27272a;padding:18px;border-radius:12px;color:#10b981;">
        {otp}
      </div>
      <p style="color:#a1a1aa;font-size:13px;margin:20px 0 0;">
        This code expires in <strong>{expires_seconds} seconds</strong>. Never share this code with anyone.
      </p>
    </div>
    """


async def _send_via_brevo(recipient_email: str, otp: str, expires_seconds: int) -> bool:
    """Primary OTP delivery strictly via Brevo HTTPS REST API (port 443 — Render Free-tier safe)."""
    settings = get_settings()
    api_key = (settings.BREVO_API_KEY or "").strip()
    sender = (settings.SENDER_EMAIL or "").strip()
    if not api_key or api_key.endswith("...") or not sender:
        return False

    payload = {
        "sender": {"name": settings.APP_NAME, "email": sender},
        "to": [{"email": recipient_email}],
        "subject": f"Your {settings.APP_NAME} Sign-In Code: {otp}",
        "htmlContent": _build_otp_html(otp, expires_seconds),
        "textContent": (
            f"Your {settings.APP_NAME} verification code is {otp}. "
            f"It expires in {expires_seconds} seconds."
        ),
    }

    try:
        client = get_http_client()
        resp = await client.post(
            "https://api.brevo.com/v3/smtp/email",
            json=payload,
            headers={
                "api-key": api_key,
                "accept": "application/json",
                "content-type": "application/json",
            },
            timeout=3.5,
        )
        if 200 <= resp.status_code < 300:
            return True
        logger.warning("Brevo HTTPS OTP send failed with HTTP %s.", resp.status_code)
        return False
    except Exception as exc:
        logger.warning("Brevo HTTPS OTP send error: %s", type(exc).__name__)
        return False


def _send_via_gmail_sync(
    sender_email: str,
    gmail_app_password: str,
    recipient_email: str,
    otp: str,
    expires_seconds: int,
    app_name: str,
) -> bool:
    msg = EmailMessage()
    msg["Subject"] = f"Your {app_name} Sign-In Code: {otp}"
    msg["From"] = f"{app_name} <{sender_email}>"
    msg["To"] = recipient_email
    msg.set_content(
        f"Your {app_name} verification code is {otp}. It expires in {expires_seconds} seconds."
    )
    msg.add_alternative(_build_otp_html(otp, expires_seconds), subtype="html")

    with smtplib.SMTP("smtp.gmail.com", 587, timeout=3.0) as server:
        server.starttls()
        server.login(sender_email, gmail_app_password)
        server.send_message(msg)
    return True


async def _send_via_gmail(recipient_email: str, otp: str, expires_seconds: int) -> bool:
    """Optional SMTP fallback; safely warns and returns False when outbound port 587 is blocked (Render Free)."""
    settings = get_settings()
    gmail_password = (settings.GMAIL_APP_PASSWORD or "").strip()
    sender = (settings.SENDER_EMAIL or "").strip()
    if not gmail_password or not sender:
        return False

    try:
        return await asyncio.wait_for(
            asyncio.to_thread(
                _send_via_gmail_sync,
                sender,
                gmail_password,
                recipient_email,
                otp,
                expires_seconds,
                settings.APP_NAME,
            ),
            timeout=3.5,
        )
    except (OSError, TimeoutError, asyncio.TimeoutError, smtplib.SMTPException) as exc:
        logger.warning(
            "Optional Gmail SMTP port 587 unreachable or blocked (%s); Brevo HTTPS API is required on Render Free tier.",
            type(exc).__name__,
        )
        return False
    except Exception as exc:
        logger.warning("Gmail SMTP fallback failed: %s", type(exc).__name__)
        return False


async def send_otp_email(recipient_email: str, otp: str) -> Optional[str]:
    """Deliver a 6-digit OTP via Brevo -> optional Gmail SMTP -> DEV_OTP_BYPASS.

    Returns `dev_otp` if `DEV_OTP_BYPASS=true`, else `None`.
    Raises `EmailDeliveryUnavailableError` if all delivery paths fail.
    """
    settings = get_settings()
    expires = settings.OTP_EXPIRE_SECONDS

    if await _send_via_brevo(recipient_email, otp, expires):
        return otp if settings.DEV_OTP_BYPASS else None

    if await _send_via_gmail(recipient_email, otp, expires):
        return otp if settings.DEV_OTP_BYPASS else None

    if settings.DEV_OTP_BYPASS:
        logger.info("DEV_OTP_BYPASS active; skipping external SMTP for %s.", recipient_email)
        return otp

    raise EmailDeliveryUnavailableError("All email OTP providers failed.")
