import json
import pytest
from fastapi.testclient import TestClient
from ai_hub.api import app
from ai_hub.api_principals import token_sha256
from ai_hub.request_quota import request_quota, principal_request_quotas

KEY = "test-ambiguous-header-key-at-least-32-characters"


@pytest.fixture
def api(monkeypatch, tmp_path):
    monkeypatch.setenv("AI_HUB_API_KEYS_JSON", json.dumps([
        dict(id="client", sha256=token_sha256(KEY), scopes=["read", "train"])
    ]))
    monkeypatch.setenv("AI_HUB_JOB_DB", str(tmp_path / "jobs.sqlite3"))
    monkeypatch.delenv("AI_HUB_QUOTA_DB", raising=False)
    monkeypatch.setenv("AI_HUB_REQUESTS_PER_MINUTE", "10")
    monkeypatch.setenv("AI_HUB_TRAININGS_PER_MINUTE", "10")
    request_quota.reset()
    principal_request_quotas.reset()
    yield TestClient(app)
    request_quota.reset()
    principal_request_quotas.reset()


@pytest.mark.parametrize("second", [KEY, "invalid"])
def test_repeated_api_key_is_rejected(api, second):
    response = api.get("/models", headers=[("X-API-Key", KEY), ("x-api-key", second)])
    assert response.status_code == 401
    assert api.get("/models", headers={"X-API-Key": KEY}).status_code == 200


def test_repeated_idempotency_header_never_admits_job(api):
    response = api.post("/jobs", json={}, headers=[
        ("X-API-Key", KEY), ("Idempotency-Key", "first"), ("Idempotency-Key", "second")
    ])
    assert response.status_code == 422
    assert api.get("/jobs", headers={"X-API-Key": KEY}).json()["count"] == 0
