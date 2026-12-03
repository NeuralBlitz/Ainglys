import json
import logging

from fastapi.testclient import TestClient
from ai_hub.api import app
from ai_hub.api_principals import token_sha256
from ai_hub.request_quota import principal_request_quotas


def test_authorization_events_are_structured_and_do_not_contain_credentials(monkeypatch, caplog):
    token = "test-audit-reader-key-at-least-32-characters"
    monkeypatch.setenv("AI_HUB_API_KEYS_JSON", json.dumps([
        dict(id="reader", sha256=token_sha256(token), scopes=["read"])
    ]))
    monkeypatch.delenv("AI_HUB_QUOTA_DB", raising=False)
    monkeypatch.setenv("AI_HUB_REQUESTS_PER_MINUTE", "1")
    monkeypatch.setenv("AI_HUB_TRAININGS_PER_MINUTE", "1")
    principal_request_quotas.reset()
    caplog.set_level(logging.INFO, logger="ai_hub.authorization")
    try:
        client = TestClient(app, headers={"X-API-Key": token})
        assert TestClient(app).get("/models").status_code == 401
        assert client.post("/train", json={}).status_code == 403
        assert client.get("/models").status_code == 200
        assert client.get("/models").status_code == 429
        events = [r for r in caplog.records if r.name == "ai_hub.authorization"]
        assert [(r.auth_decision, r.auth_reason) for r in events] == [
            ("denied", "invalid_credential"), ("denied", "insufficient_scope"),
            ("allowed", "admitted"), ("denied", "quota_exceeded"),
        ]
        assert events[0].auth_client_id is None
        assert all(r.auth_client_id == "reader" for r in events[1:])
        assert all(token not in repr(r.__dict__) for r in events)
        assert all(token_sha256(token) not in repr(r.__dict__) for r in events)
    finally:
        principal_request_quotas.reset()
