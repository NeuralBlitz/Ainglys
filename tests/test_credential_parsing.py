"""Regression tests for fail-closed credential parsing and comparison."""
import json

import pytest
from fastapi.testclient import TestClient

from ai_hub.api import app
from ai_hub.api_principals import authenticate, token_sha256
from ai_hub.request_quota import request_quota, principal_request_quotas

KEY = "test-strict-credential-key-with-32-plus-characters"


@pytest.fixture
def credentials(monkeypatch):
    monkeypatch.setenv("AI_HUB_API_KEY", KEY)
    monkeypatch.delenv("AI_HUB_API_KEYS_JSON", raising=False)
    request_quota.reset()
    principal_request_quotas.reset()
    yield monkeypatch
    request_quota.reset()
    principal_request_quotas.reset()


@pytest.mark.parametrize("field,value", [
    ("id", '"other-client"'),
    ("sha256", '"' + "0" * 64 + '"'),
    ("scopes", '["train"]'),
])
def test_duplicate_credential_fields_fail_closed(credentials, field, value):
    row = json.dumps(dict(id="reader", sha256=token_sha256(KEY), scopes=["read"]))
    raw = "[" + row[:-1] + "," + json.dumps(field) + ":" + value + "}]"
    credentials.setenv("AI_HUB_API_KEYS_JSON", raw)
    assert TestClient(app, headers={"X-API-Key": KEY}).get("/models").status_code == 503


@pytest.mark.parametrize("raw", ["[" * 2000 + "]" * 2000, "[" + "9" * 5000 + "]", "\udcff"])
def test_malformed_registry_returns_503(credentials, raw):
    credentials.setenv("AI_HUB_API_KEYS_JSON", raw)
    assert TestClient(app, headers={"X-API-Key": KEY}).get("/models").status_code == 503


def test_non_ascii_legacy_header_is_rejected_without_server_error(credentials):
    response = TestClient(app).get("/models", headers=[(b"X-API-Key", b"x" * 40 + b"\xff")])
    assert response.status_code == 401
    assert TestClient(app, headers={"X-API-Key": KEY}).get("/models").status_code == 200


@pytest.mark.parametrize("bad", [None, "", "x" * 1025, "x" * 40 + "\ud800"])
def test_invalid_presented_credentials_return_none(credentials, bad):
    assert authenticate(bad) is None
    credentials.setenv("AI_HUB_API_KEYS_JSON", json.dumps([
        dict(id="reader", sha256=token_sha256(KEY), scopes=["read"])
    ]))
    assert authenticate(bad) is None
    assert authenticate(KEY).client_id == "reader"
