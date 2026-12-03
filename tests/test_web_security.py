import asyncio
import importlib
from pathlib import Path
from unittest.mock import MagicMock

import yaml

from stopsign import settings
from stopsign.web import app as web_app
from stopsign.web.services.seo import PAGE_METADATA


def _asgi_request(app, method: str, path: str, headers: dict[str, str] | None = None) -> tuple[int, str]:
    raw_headers = [(k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in (headers or {}).items()]
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method.upper(),
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": raw_headers,
        "client": ("127.0.0.1", 12345),
        "server": ("testserver", 80),
    }
    sent: list[dict] = []

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        sent.append(message)

    async def call():
        await app(scope, receive, send)

    asyncio.run(call())
    start_msg = next(msg for msg in sent if msg["type"] == "http.response.start")
    body = b"".join(msg.get("body", b"") for msg in sent if msg["type"] == "http.response.body").decode(
        "utf-8", "replace"
    )
    return start_msg["status"], body


def _make_isolated_app(monkeypatch):
    monkeypatch.setattr(web_app, "setup_web_server_telemetry", lambda _app: MagicMock())
    tracer = MagicMock()
    monkeypatch.setattr(web_app, "get_tracer", lambda _name: tracer)
    return web_app.create_app()


def test_docs_and_debug_routes_disabled_by_default(monkeypatch):
    monkeypatch.delenv("STOPSIGN_ENABLE_DEBUG", raising=False)
    monkeypatch.delenv("STOPSIGN_ADMIN_TOKEN", raising=False)
    app = _make_isolated_app(monkeypatch)

    for path in ("/docs", "/redoc", "/openapi.json"):
        status, _ = _asgi_request(app, "GET", path)
        assert status == 404

    for method, path in (
        ("GET", "/debug"),
        ("GET", "/debug-perf"),
        ("GET", "/debug-performance"),
        ("GET", "/check-stream"),
        ("GET", "/api/coordinate-info"),
        ("POST", "/api/toggle-debug-zones"),
        ("POST", "/debug/harness/log"),
    ):
        status, _ = _asgi_request(app, method, path)
        assert status == 404


def test_debug_routes_and_docs_require_flag_and_admin_bearer_token(monkeypatch):
    monkeypatch.setenv("STOPSIGN_ENABLE_DEBUG", "true")
    monkeypatch.delenv("STOPSIGN_ADMIN_TOKEN", raising=False)
    app = _make_isolated_app(monkeypatch)

    # With debug on, docs exist but fail closed without a token
    for path in ("/docs", "/redoc", "/openapi.json"):
        status, _ = _asgi_request(app, "GET", path)
        assert status == 403

    # Fail closed with 403 if STOPSIGN_ADMIN_TOKEN is unset
    for method, path in (
        ("GET", "/debug"),
        ("GET", "/debug-perf"),
        ("GET", "/debug-performance"),
        ("GET", "/check-stream"),
        ("GET", "/api/coordinate-info"),
    ):
        status, _ = _asgi_request(app, method, path)
        assert status == 403

    monkeypatch.setenv("STOPSIGN_ADMIN_TOKEN", "top-secret-token")

    # Browser pages without a session go to the sign-in form
    for path in ("/debug", "/debug-perf"):
        status_no_auth, _ = _asgi_request(app, "GET", path)
        assert status_no_auth == 303

    # Missing or invalid bearer tokens return 401
    for method, path in (
        ("GET", "/docs"),
        ("GET", "/openapi.json"),
        ("GET", "/debug-performance"),
        ("GET", "/check-stream"),
        ("GET", "/api/coordinate-info"),
        ("POST", "/debug/harness/log"),
    ):
        status_no_auth, _ = _asgi_request(app, method, path)
        assert status_no_auth == 401
        status_bad, _ = _asgi_request(app, method, path, headers={"Authorization": "Bearer wrong"})
        assert status_bad == 401

    # Valid bearer token passes auth gate on every gated endpoint
    valid_headers = {"Authorization": "Bearer top-secret-token"}
    for method, path in (
        ("GET", "/debug"),
        ("GET", "/debug-perf"),
        ("GET", "/debug-performance"),
        ("GET", "/check-stream"),
        ("GET", "/api/coordinate-info"),
        ("GET", "/docs"),
        ("GET", "/redoc"),
        ("GET", "/openapi.json"),
    ):
        status_ok, _ = _asgi_request(app, method, path, headers=valid_headers)
        assert status_ok == 200


def test_debug_excluded_from_seo_metadata_and_sitemap():
    assert "debug" not in PAGE_METADATA
    sitemap = Path("static/sitemap.xml").read_text(encoding="utf-8")
    assert "/debug" not in sitemap


def test_api_html_error_responses_do_not_leak_exception_text(monkeypatch):
    monkeypatch.delenv("STOPSIGN_ENABLE_DEBUG", raising=False)
    app = _make_isolated_app(monkeypatch)

    class ExplodingDB:
        def get_recent_vehicle_passes(self, **_kwargs):
            raise RuntimeError("postgresql://dbuser:supersecret@internal-host/stopsign")

        def get_extreme_passes(self, *_args):
            raise RuntimeError("postgresql://dbuser:supersecret@internal-host/stopsign")

    app.state.db = ExplodingDB()

    for path in ("/api/recent-vehicle-passes", "/api/worst-passes", "/api/best-passes"):
        status, body = _asgi_request(app, "GET", path)
        assert status == 200
        assert "supersecret" not in body
        assert "postgresql://" not in body
        assert "internal-host" not in body


def test_archive_minio_access_key_has_no_root_default(monkeypatch):
    monkeypatch.delenv("BREMEN_MINIO_ACCESS_KEY", raising=False)
    try:
        reloaded = importlib.reload(settings)
        assert reloaded.BREMEN_MINIO_ACCESS_KEY == ""
        assert reloaded.BREMEN_MINIO_ACCESS_KEY != "root"
    finally:
        importlib.reload(settings)


def test_production_compose_security_opt_and_bind_host():
    compose = yaml.safe_load(Path("docker/production/docker-compose.yml").read_text(encoding="utf-8"))
    for service_name in ("rtsp_to_redis", "video_analyzer", "ffmpeg_service", "web_server"):
        svc = compose["services"][service_name]
        assert "no-new-privileges:true" in svc.get("security_opt", [])

    web_ports = compose["services"]["web_server"]["ports"]
    assert "${WEB_SERVER_BIND_HOST:-0.0.0.0}:${WEB_SERVER_PORT}:8000" in web_ports


def _asgi_full(app, method, path, headers=None, body=b"", query=b""):
    raw_headers = [(k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in (headers or {}).items()]
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": query,
        "headers": raw_headers,
        "client": ("127.0.0.1", 12345),
        "server": ("testserver", 80),
    }
    sent: list[dict] = []

    async def receive():
        return {"type": "http.request", "body": body, "more_body": False}

    async def send(message):
        sent.append(message)

    asyncio.run(app(scope, receive, send))
    start = next(m for m in sent if m["type"] == "http.response.start")
    resp_headers = [(k.decode(), v.decode()) for k, v in start["headers"]]
    return start["status"], resp_headers


def test_debug_browser_sign_in_sets_session_cookie(monkeypatch):
    monkeypatch.setenv("STOPSIGN_ENABLE_DEBUG", "true")
    monkeypatch.setenv("STOPSIGN_ADMIN_TOKEN", "top-secret-token")
    app = _make_isolated_app(monkeypatch)
    form = {"Content-Type": "application/x-www-form-urlencoded"}

    status, _ = _asgi_full(app, "GET", "/debug/login")
    assert status == 200

    status, _ = _asgi_full(app, "POST", "/debug/login", form, b"token=wrong&next=/debug")
    assert status == 401

    # An off-site next is ignored
    status, headers = _asgi_full(
        app,
        "POST",
        "/debug/login",
        {**form, "X-Forwarded-Proto": "https"},
        b"token=top-secret-token&next=//evil.example",
    )
    assert status == 303
    assert dict(headers)["location"] == "/debug"
    cookie = next(v for k, v in headers if k == "set-cookie")
    assert "HttpOnly" in cookie and "Secure" in cookie and "SameSite=strict" in cookie
    assert "top-secret-token" not in cookie
    session = cookie.split(";", 1)[0]

    # The cookie opens the page and the zone APIs the page script calls
    for method, path in (("GET", "/debug"), ("GET", "/debug-perf"), ("GET", "/api/coordinate-info")):
        status, _ = _asgi_full(app, method, path, {"Cookie": session})
        assert status == 200, path

    # A forged or stale cookie does not
    status, _ = _asgi_full(app, "GET", "/api/coordinate-info", {"Cookie": "stopsign_debug_session=forged"})
    assert status == 401

    # Rotating the token invalidates issued cookies
    monkeypatch.setenv("STOPSIGN_ADMIN_TOKEN", "rotated-token")
    status, _ = _asgi_full(app, "GET", "/api/coordinate-info", {"Cookie": session})
    assert status == 401


def test_debug_sign_in_hidden_when_debug_disabled(monkeypatch):
    monkeypatch.delenv("STOPSIGN_ENABLE_DEBUG", raising=False)
    monkeypatch.setenv("STOPSIGN_ADMIN_TOKEN", "top-secret-token")
    app = _make_isolated_app(monkeypatch)
    for method in ("GET", "POST"):
        status, _ = _asgi_full(app, method, "/debug/login")
        assert status == 404
