"""VisionLens V1 FastAPI Application Entrypoint."""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.deps import APIError
from app.api.v1 import auth, internal, lensy, user, vision
from app.core.config import get_settings
from app.core.database import dispose_engine, init_db, seed_system_rules_document
from app.core.http_client import close_http_client, init_http_client
from app.core.redis_client import redis_manager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("visionlens")

_db_bootstrapped = False


async def _bootstrap_db_serverless() -> None:
    """Fast serverless DB check: skips redundant DDL on Vercel when Row #1 already exists (~150ms)."""
    global _db_bootstrapped
    if _db_bootstrapped:
        return
    import os
    from sqlalchemy import text
    from app.core.database import get_session_factory

    if os.getenv("VERCEL"):
        try:
            async def _fast_check() -> bool:
                async with get_session_factory()() as sess:
                    row = (await sess.execute(text("SELECT 1 FROM documents WHERE id = 1"))).scalar()
                    return row == 1

            if await asyncio.wait_for(_fast_check(), timeout=3.5):
                _db_bootstrapped = True
                logger.info("Serverless fast-path DB check passed (Row #1 present).")
                return
        except TimeoutError:
            # Never stall a Vercel cold start for 25s on a transient DB pooler handshake spike
            logger.warning("Serverless fast-path DB check timed out; deferring bootstrap for fast cold start.")
            return
        except Exception:
            # Fresh DB (table missing) -> fall through to one-time bootstrap below
            pass

    for attempt in range(1, 3):
        try:
            await asyncio.wait_for(init_db(), timeout=10.0)
            await asyncio.wait_for(seed_system_rules_document(), timeout=12.0)
            _db_bootstrapped = True
            return
        except Exception as exc:
            logger.warning(
                "Serverless DB bootstrap attempt %d/2 failed (%s).",
                attempt,
                type(exc).__name__,
            )
            if attempt < 2:
                await asyncio.sleep(0.5)
    logger.error("DB bootstrap deferred; container staying live for /health.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Serverless-safe lifespan: fast startup, zero background loops, sub-500ms SIGTERM shutdown."""
    app.state.http_client = init_http_client()
    await _bootstrap_db_serverless()
    await redis_manager.connect()
    logger.info("VisionLens V1 serverless startup complete (zero eager ML models loaded).")

    try:
        yield
    finally:
        # Finish teardown strictly under Vercel's 500ms SIGTERM budget
        async def _teardown() -> None:
            await asyncio.gather(
                redis_manager.close(),
                close_http_client(),
                dispose_engine(),
                return_exceptions=True,
            )

        try:
            await asyncio.wait_for(_teardown(), timeout=0.35)
        except asyncio.TimeoutError:
            pass
        logger.info("VisionLens V1 serverless shutdown complete.")


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.APP_NAME,
        description="VisionLens V1 — See the World. Understand Everything.",
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "Accept"],
    )

    @app.middleware("http")
    async def payload_and_security_headers_middleware(request: Request, call_next: Any):
        # Enforce strict 4.0 MB payload guard before Vercel's 4.5 MB edge cutoff
        content_len = request.headers.get("content-length")
        if content_len:
            try:
                if int(content_len) > settings.MAX_PAYLOAD_BYTES:
                    return JSONResponse(
                        status_code=413,
                        content={
                            "detail": "Request payload exceeds the 4 MB serverless upload limit.",
                            "code": "PAYLOAD_TOO_LARGE",
                            "upgrade_required": False,
                        },
                    )
            except ValueError:
                pass

        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        return response

    @app.exception_handler(APIError)
    async def api_error_handler(_request: Request, exc: APIError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "detail": exc.detail,
                "code": exc.code,
                "upgrade_required": exc.upgrade_required,
            },
            headers=exc.headers,
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        first = exc.errors()[0] if exc.errors() else {}
        loc = ".".join(str(x) for x in first.get("loc", []))
        msg = first.get("msg", "Invalid request payload.")
        return JSONResponse(
            status_code=422,
            content={
                "detail": f"{loc}: {msg}" if loc else msg,
                "code": "VALIDATION_ERROR",
                "upgrade_required": False,
            },
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled application error: %s", type(exc).__name__)
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "detail": "Service temporarily unavailable. Please try again shortly.",
                "code": "SERVICE_UNAVAILABLE",
                "upgrade_required": False,
            },
        )

    # Mount /api/v1 routers (including Vercel Cron /api/v1/internal/cleanup)
    app.include_router(auth.router, prefix="/api/v1")
    app.include_router(user.router, prefix="/api/v1")
    app.include_router(vision.router, prefix="/api/v1")
    app.include_router(lensy.router, prefix="/api/v1")
    app.include_router(internal.router, prefix="/api/v1")

    @app.get("/", tags=["Health"])
    async def root() -> dict[str, Any]:
        return {
            "status": "ok",
            "app": settings.APP_NAME,
            "version": "1.0.0",
            "health": "/health",
            "docs": "/docs",
        }

    @app.get("/health", tags=["Health"])
    async def health_check() -> dict[str, Any]:
        return {
            "status": "ok",
            "app": settings.APP_NAME,
            "version": "1.0.0",
            "ephemeral_ram_vision": True,
        }

    return app


app = create_app()
