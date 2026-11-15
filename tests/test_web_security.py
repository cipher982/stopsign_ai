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

    # Docs become available only when STOPSIGN_ENABLE_DEBUG=true
    for path in ("/docs", "/redoc", "/openapi.json"):
        status, _ = _asgi_request(app, "GET", path)
        assert status == 200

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

    # Missing or invalid bearer tokens return 401
    for method, path in (
        ("GET", "/debug"),
        ("GET", "/debug-perf"),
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
