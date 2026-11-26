"""Shared async HTTP client singleton managed via FastAPI lifespan (`app.state.http_client`)."""

from __future__ import annotations

from typing import Optional

import httpx

_shared_client: Optional[httpx.AsyncClient] = None


def init_http_client() -> httpx.AsyncClient:
    """Create a single lean, connection-pooled httpx.AsyncClient for the process."""
    global _shared_client
    if _shared_client is None or _shared_client.is_closed:
        _shared_client = httpx.AsyncClient(
            timeout=httpx.Timeout(connect=4.0, read=12.0, write=8.0, pool=4.0),
            limits=httpx.Limits(max_connections=20, max_keepalive_connections=8, keepalive_expiry=30.0),
            follow_redirects=True,
        )
    return _shared_client


def get_http_client() -> httpx.AsyncClient:
    """Return the shared httpx.AsyncClient, lazily initializing if called outside lifespan."""
    return init_http_client()


async def close_http_client() -> None:
    """Gracefully close the shared httpx.AsyncClient during FastAPI shutdown."""
    global _shared_client
    if _shared_client is not None and not _shared_client.is_closed:
        await _shared_client.aclose()
    _shared_client = None
