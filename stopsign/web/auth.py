"""Authentication and debug-mode gating for admin and diagnostic web routes."""

import hmac
import os

from fastapi import HTTPException
from fastapi import Request

_TRUTHY = {"true"}


def is_debug_enabled() -> bool:
    """Return True only when STOPSIGN_ENABLE_DEBUG is explicitly set to 'true'."""
    return os.getenv("STOPSIGN_ENABLE_DEBUG", "").strip().lower() in _TRUTHY


def _extract_bearer_token(request: Request) -> str:
    auth_header = request.headers.get("authorization", "")
    scheme, _, token = auth_header.partition(" ")
    if scheme.lower() != "bearer":
        return ""
    return token.strip()


def require_debug_admin(request: Request) -> None:
    """Gate debug routes behind STOPSIGN_ENABLE_DEBUG=true and STOPSIGN_ADMIN_TOKEN bearer auth."""
    if not is_debug_enabled():
        raise HTTPException(status_code=404, detail="Not Found")

    expected_token = os.getenv("STOPSIGN_ADMIN_TOKEN", "").strip()
    if not expected_token:
        raise HTTPException(status_code=403, detail="Debug access disabled")

    presented_token = _extract_bearer_token(request)
    if not presented_token or not hmac.compare_digest(
        presented_token.encode("utf-8"),
        expected_token.encode("utf-8"),
    ):
        raise HTTPException(
            status_code=401,
            detail="Unauthorized",
            headers={"WWW-Authenticate": "Bearer"},
        )
