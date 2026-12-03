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
    """Gate debug routes behind STOPSIGN_ENABLE_DEBUG=true and the admin token (bearer header or sign-in cookie)."""
    if not is_debug_enabled():
        raise HTTPException(status_code=404, detail="Not Found")

    expected_token = os.getenv("STOPSIGN_ADMIN_TOKEN", "").strip()
    if not expected_token:
        raise HTTPException(status_code=403, detail="Debug access disabled")

    if _has_valid_session_cookie(request, expected_token):
        return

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


# Browser sign-in for the debug pages. A page visit cannot send an Authorization
# header, so /debug/login trades the admin token for an HttpOnly cookie. The
# cookie holds an HMAC of the token, not the token itself, and changing
# STOPSIGN_ADMIN_TOKEN invalidates every issued cookie.
DEBUG_SESSION_COOKIE = "stopsign_debug_session"
DEBUG_SESSION_MAX_AGE = 30 * 24 * 3600


def debug_session_value(token: str) -> str:
    return hmac.new(token.encode("utf-8"), b"stopsign-debug-session-v1", "sha256").hexdigest()


def token_matches(presented: str) -> bool:
    expected = os.getenv("STOPSIGN_ADMIN_TOKEN", "").strip()
    if not expected or not presented:
        return False
    return hmac.compare_digest(presented.encode("utf-8"), expected.encode("utf-8"))


def _has_valid_session_cookie(request: Request, expected_token: str) -> bool:
    cookie = request.cookies.get(DEBUG_SESSION_COOKIE, "")
    if not cookie:
        return False
    return hmac.compare_digest(cookie.encode("utf-8"), debug_session_value(expected_token).encode("utf-8"))


def is_https_request(request: Request) -> bool:
    """True when the browser reached us over https, including through the Cloudflare tunnel."""
    forwarded = request.headers.get("x-forwarded-proto", "").split(",")[0].strip().lower()
    cf_visitor = request.headers.get("cf-visitor", "").replace(" ", "").lower()
    return forwarded == "https" or '"scheme":"https"' in cf_visitor or request.url.scheme == "https"
