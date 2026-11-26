"""Internal Vercel Cron endpoints (daily 5-day Lite / 30-day Plus expired record cleanup)."""

from __future__ import annotations

import hmac
from typing import Any, Optional

from fastapi import APIRouter, Header, status

from app.api.deps import APIError
from app.core.config import get_settings
from app.services.retention_worker import purge_expired_records

router = APIRouter(prefix="/internal", tags=["Internal Cron"])


def _verify_cron_auth(
    authorization: Optional[str],
    x_admin_secret: Optional[str],
) -> None:
    """Verify Vercel Cron `Authorization: Bearer <CRON_SECRET>` or admin fallback header."""
    settings = get_settings()
    cron_secret = (settings.CRON_SECRET or "").strip()

    if cron_secret:
        token = ""
        if authorization and authorization.lower().startswith("bearer "):
            token = authorization.split(" ", 1)[1].strip()
        if token and hmac.compare_digest(token.encode("utf-8"), cron_secret.encode("utf-8")):
            return
        raise APIError(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Unauthorized cron invocation.",
            code="UNAUTHORIZED_CRON",
        )

    # Fallback if CRON_SECRET is unset: require X-Admin-Secret matching PLUS_SECRET_CODE
    fallback_secret = (settings.PLUS_SECRET_CODE or "").strip()
    candidate = (x_admin_secret or "").strip()
    if (
        not candidate
        and authorization
        and authorization.lower().startswith("bearer ")
    ):
        candidate = authorization.split(" ", 1)[1].strip()

    if (
        fallback_secret
        and candidate
        and hmac.compare_digest(candidate.encode("utf-8"), fallback_secret.encode("utf-8"))
    ):
        return

    raise APIError(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Unauthorized cron invocation. Configure CRON_SECRET or pass X-Admin-Secret.",
        code="UNAUTHORIZED_CRON",
    )


@router.get("/cleanup")
@router.post("/cleanup")
async def run_daily_retention_cleanup(
    authorization: Optional[str] = Header(default=None),
    x_admin_secret: Optional[str] = Header(default=None, alias="X-Admin-Secret"),
) -> dict[str, Any]:
    """Triggered daily by Vercel Cron (`0 0 * * *`) to purge expired Lite (5d) & Plus (30d) rows."""
    _verify_cron_auth(authorization, x_admin_secret)
    purged = await purge_expired_records()
    return {
        "status": "ok",
        "purged": purged,
        "total_purged": sum(purged.values()),
    }
