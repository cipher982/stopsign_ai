import pytest
from fastapi.testclient import TestClient

from stopsign.web.app import app
from stopsign.web.routes import health


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setattr(health, "_check_database", lambda db, query: None)
    monkeypatch.setattr(app.state, "db", object(), raising=False)
    return TestClient(app)


def test_readyz_route_supports_get_and_head(client: TestClient):
    assert client.get("/readyz").status_code == 200
    assert client.head("/readyz").status_code == 200
    assert client.post("/readyz").status_code == 405


def test_readyz_returns_monitor_payload(client: TestClient):
    response = client.get("/readyz")
    payload = response.json()

    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    assert payload["schema_version"] == 2
    assert payload["ready"] is True
    assert payload["status"] == "healthy"
