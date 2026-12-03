from fastapi.testclient import TestClient
from ai_hub.api import app


def test_security_headers_on_success_and_controlled_errors(monkeypatch):
    monkeypatch.delenv("AI_HUB_API_KEYS_JSON", raising=False)
    monkeypatch.setenv("AI_HUB_API_KEY", "test-header-key-at-least-32-characters")
    client = TestClient(app)
    for response, status in [(client.get("/health"), 200), (client.get("/models"), 401),
                             (client.get("/missing-route"), 404)]:
        assert response.status_code == status
        assert response.headers["cache-control"] == "no-store"
        assert response.headers["x-content-type-options"] == "nosniff"
        assert response.headers["referrer-policy"] == "no-referrer"
