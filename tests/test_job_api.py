"""Opt-in scoped job admission API; no execution worker is started."""
import json

import pytest
from fastapi.testclient import TestClient

from ai_hub.api import app
from ai_hub.api_principals import token_sha256
from ai_hub.job_ledger import JobLedger
from ai_hub.request_quota import request_quota, principal_request_quotas

ALICE = "test-job-alice-token-with-at-least-32-characters"
BOB = "test-job-bob-token-with-at-least-32-characters"
READER = "test-job-reader-token-with-at-least-32-characters"
TRAINER = "test-job-trainer-token-with-at-least-32-characters"
LEGACY = "test-job-legacy-token-with-at-least-32-characters"


@pytest.fixture
def env(monkeypatch, tmp_path):
    monkeypatch.setenv("AI_HUB_API_KEY", LEGACY)
    monkeypatch.setenv("AI_HUB_API_KEYS_JSON", json.dumps([
        dict(id=owner, sha256=token_sha256(token), scopes=scopes)
        for owner, token, scopes in [
            ("alice", ALICE, ["read", "train"]),
            ("bob", BOB, ["read", "train"]),
            ("reader", READER, ["read"]),
            ("trainer", TRAINER, ["train"]),
        ]
    ]))
    path = str(tmp_path / "jobs.sqlite3")
    monkeypatch.setenv("AI_HUB_JOB_DB", path)
    monkeypatch.delenv("AI_HUB_QUOTA_DB", raising=False)
    monkeypatch.setenv("AI_HUB_REQUESTS_PER_MINUTE", "100")
    monkeypatch.setenv("AI_HUB_TRAININGS_PER_MINUTE", "50")
    request_quota.reset()
    principal_request_quotas.reset()
    yield monkeypatch, path
    request_quota.reset()
    principal_request_quotas.reset()


def client(token):
    return TestClient(app, headers={"X-API-Key": token})


def submit(api, key="request-1", spec=None):
    return api.post("/jobs", json={} if spec is None else spec,
                    headers={"Idempotency-Key": key})


def test_admission_is_idempotent_and_does_not_start_execution(env):
    api = client(ALICE)
    first = submit(api)
    assert first.status_code == 200
    job = first.json()
    assert set(job) == {"id", "state", "cancel_requested"}
    assert job["state"] == "queued"
    assert submit(api).json() == job
    assert api.get("/jobs/" + job["id"]).json() == job
    assert submit(api, spec={"epochs": 2}).status_code == 409


def test_jobs_are_isolated_by_authenticated_owner(env):
    a, b = client(ALICE), client(BOB)
    first, second = submit(a).json(), submit(b).json()
    assert first["id"] != second["id"]
    assert a.get("/jobs").json() == {"jobs": [first], "count": 1}
    assert b.get("/jobs").json() == {"jobs": [second], "count": 1}
    assert b.get("/jobs/" + first["id"]).status_code == 404
    assert b.post("/jobs/" + first["id"] + "/cancel").status_code == 404
    assert a.get("/jobs/" + first["id"]).json()["state"] == "queued"


def test_scopes_and_legacy_are_enforced(env):
    assert TestClient(app).get("/jobs").status_code == 401
    assert client(READER).get("/jobs").status_code == 200
    assert submit(client(READER)).status_code == 403
    job = submit(client(TRAINER)).json()
    assert client(TRAINER).get("/jobs/" + job["id"]).status_code == 403
    assert client(READER).post("/jobs/" + job["id"] + "/cancel").status_code == 403
    monkeypatch, _ = env
    monkeypatch.delenv("AI_HUB_API_KEYS_JSON")
    assert client(LEGACY).get("/jobs").status_code == 403
    assert submit(client(LEGACY)).status_code == 403


def test_owner_can_cancel_queued_job_repeatedly(env):
    api = client(ALICE)
    job_id = submit(api).json()["id"]
    url = "/jobs/" + job_id + "/cancel"
    assert api.post(url).status_code == 200
    assert api.post(url).status_code == 200
    assert api.get("/jobs/" + job_id).json()["state"] == "cancelled"


def test_running_cancellation_is_a_request_not_execution_stop(env):
    _, path = env
    api = client(ALICE)
    job_id = submit(api).json()["id"]
    ledger = JobLedger(path)
    claim = ledger.claim("trusted-test-worker")
    assert claim.job.id == job_id
    assert api.post("/jobs/" + job_id + "/cancel").status_code == 200
    state = api.get("/jobs/" + job_id).json()
    assert state["state"] == "running" and state["cancel_requested"]
    assert not ledger.renew(job_id, claim.token)
    assert ledger.finish(job_id, claim.token, "cancelled")
    assert api.get("/jobs/" + job_id).json()["state"] == "cancelled"


def test_terminal_success_cannot_be_cancelled(env):
    _, path = env
    api = client(ALICE)
    job_id = submit(api).json()["id"]
    ledger = JobLedger(path)
    claim = ledger.claim("trusted-test-worker")
    assert ledger.finish(job_id, claim.token, "succeeded")
    assert api.post("/jobs/" + job_id + "/cancel").status_code == 409


def test_pagination_is_bounded(env):
    api = client(ALICE)
    ids = {submit(api, key=f"request-{i}").json()["id"] for i in range(3)}
    first = api.get("/jobs?limit=2&offset=0").json()
    second = api.get("/jobs?limit=2&offset=2").json()
    assert first["count"] == 2 and second["count"] == 1
    assert {job["id"] for job in first["jobs"] + second["jobs"]} == ids
    assert api.get("/jobs?limit=101").status_code == 422
    assert api.get("/jobs?offset=-1").status_code == 422


@pytest.mark.parametrize("spec", [
    {"epochs": 0}, {"input_dim": 513}, {"learning_rate": -1},
    {"owner": "bob"}, {"kind": "shell"},
])
def test_invalid_or_unrecognized_spec_fields_are_rejected(env, spec):
    assert submit(client(ALICE), spec=spec).status_code == 422


def test_required_idempotency_key(env):
    api = client(ALICE)
    assert api.post("/jobs", json={}).status_code == 422
    assert submit(api, key="invalid key").status_code == 422


def test_capacity_and_idempotent_retry(env, monkeypatch):
    import ai_hub.job_ledger as module
    monkeypatch.setattr(module, "MAX_OWNER_JOBS", 1)
    api = client(ALICE)
    original = submit(api).json()
    assert submit(api, key="another").status_code == 429
    assert submit(api).json() == original


def test_cancellation_does_not_consume_training_budget(env):
    monkeypatch, _ = env
    monkeypatch.setenv("AI_HUB_TRAININGS_PER_MINUTE", "1")
    api = client(ALICE)
    job = submit(api).json()
    assert submit(api, key="another").status_code == 429
    assert api.post("/jobs/" + job["id"] + "/cancel").status_code == 200


def test_disabled_and_invalid_store_fail_closed(env, tmp_path):
    monkeypatch, _ = env
    api = client(ALICE)
    monkeypatch.delenv("AI_HUB_JOB_DB")
    assert submit(api).status_code == 503
    monkeypatch.setenv("AI_HUB_JOB_DB", "relative.sqlite3")
    assert api.get("/jobs").status_code == 503
    monkeypatch.setenv("AI_HUB_JOB_DB", str(tmp_path / "missing" / "jobs.sqlite3"))
    assert submit(api).status_code == 503
    broken = tmp_path / "broken.sqlite3"
    broken.write_bytes(b"not sqlite")
    monkeypatch.setenv("AI_HUB_JOB_DB", str(broken))
    assert api.get("/jobs").status_code == 503
