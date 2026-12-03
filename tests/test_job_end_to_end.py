"""Cross-subsystem regression: HTTP admission -> CPU execution -> result retrieval."""
import json
import math

from fastapi.testclient import TestClient

from ai_hub.api import app
from ai_hub.api_principals import token_sha256
from ai_hub.job_dispatch import dispatch_once
from ai_hub.job_ledger import JobLedger
from ai_hub.request_quota import principal_request_quotas


def test_scoped_job_round_trip(tmp_path, monkeypatch):
    alice = "test-round-trip-alice-token-at-least-32-characters"
    bob = "test-round-trip-bob-token-at-least-32-characters"
    monkeypatch.setenv("AI_HUB_API_KEYS_JSON", json.dumps([
        {"id": "alice", "sha256": token_sha256(alice), "scopes": ["read", "train"]},
        {"id": "bob", "sha256": token_sha256(bob), "scopes": ["read"]},
    ]))
    path = str(tmp_path / "jobs.sqlite3")
    monkeypatch.setenv("AI_HUB_JOB_DB", path)
    monkeypatch.delenv("AI_HUB_QUOTA_DB", raising=False)
    monkeypatch.setenv("AI_HUB_REQUESTS_PER_MINUTE", "30")
    monkeypatch.setenv("AI_HUB_TRAININGS_PER_MINUTE", "10")
    principal_request_quotas.reset()
    try:
        with TestClient(app, headers={"X-API-Key": alice}) as client, TestClient(
            app, headers={"X-API-Key": bob}
        ) as other:
            spec = {"input_dim": 2, "hidden_dim": 4, "output_dim": 2, "epochs": 1}
            headers = {"Idempotency-Key": "round-trip-1"}
            admitted = client.post("/jobs", json=spec, headers=headers)
            assert admitted.status_code == 200
            job = admitted.json()
            assert job["state"] == "queued"
            result_url = "/jobs/" + job["id"] + "/result"
            assert client.get(result_url).status_code == 404
            assert dispatch_once(JobLedger(path), "test-worker", 90) == "completed"
            assert client.get("/jobs/" + job["id"]).json()["state"] == "succeeded"
            response = client.get(result_url)
            assert response.status_code == 200
            result = response.json()["result"]
            assert set(result) == {"final_loss", "epochs"}
            assert result["epochs"] == 1
            assert math.isfinite(result["final_loss"]) and result["final_loss"] >= 0
            assert other.get(result_url).status_code == 404
            retried = client.post("/jobs", json=spec, headers=headers)
            assert retried.json()["id"] == job["id"]
            assert retried.json()["state"] == "succeeded"
            assert dispatch_once(JobLedger(path), "test-worker", 90) == "idle"
            assert client.get(result_url).json()["result"] == result
    finally:
        principal_request_quotas.reset()
