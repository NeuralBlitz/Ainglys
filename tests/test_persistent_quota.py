"""Durability, concurrency and API regression tests for SQLite quota admission."""
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import sqlite3

import pytest
from fastapi.testclient import TestClient

from ai_hub.api import app
from ai_hub.api_principals import token_sha256
from ai_hub.persistent_quota import PersistentRequestQuota, QuotaStoreError, MAX_ACTIVE_IDENTITIES
from ai_hub.request_quota import request_quota, principal_request_quotas


def consume(args):
    path, training = args
    # Each spawned worker creates a separate connection and quota instance.
    return PersistentRequestQuota(path, clock=lambda: 100.0).check(
        "scoped:reader", training=training, request_limit=100, training_limit=37
    )


@pytest.mark.parametrize("training,expected", [(True, 37), (False, 100)])
def test_independent_processes_share_atomic_budget(tmp_path, training, expected):
    path = str(tmp_path / "quota.sqlite3")
    with ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context("spawn")) as pool:
        results = list(pool.map(consume, [(path, training)] * 256))
    assert results.count(None) == expected
    assert results.count(60) == 256 - expected
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT COUNT(*) FROM quota_events").fetchone()[0] == expected


def test_mixed_training_and_general_budget(tmp_path):
    quota = PersistentRequestQuota(str(tmp_path / "quota.sqlite3"), lambda: 100.0)
    limits = dict(request_limit=5, training_limit=2)
    assert quota.check("scoped:a", training=True, **limits) is None
    assert quota.check("scoped:a", training=True, **limits) is None
    assert quota.check("scoped:a", training=True, **limits) == 60
    for _ in range(3):
        assert quota.check("scoped:a", training=False, **limits) is None
    assert quota.check("scoped:a", training=False, **limits) == 60
    assert quota.check("scoped:b", training=True, **limits) is None


def test_restart_expiry_and_lowered_limits(tmp_path):
    path = str(tmp_path / "quota.sqlite3")
    limits = dict(training=False, request_limit=3, training_limit=1)
    for t in (100.0, 110.0, 120.0):
        assert PersistentRequestQuota(path, lambda: t).check("scoped:a", **limits) is None
    assert PersistentRequestQuota(path, lambda: 130.0).check(
        "scoped:a", training=False, request_limit=1, training_limit=1
    ) == 50
    assert PersistentRequestQuota(path, lambda: 180.0).check(
        "scoped:a", training=False, request_limit=1, training_limit=1
    ) is None


def test_clock_rollback_fails_closed(tmp_path):
    path = str(tmp_path / "quota.sqlite3")
    limits = dict(training=False, request_limit=1, training_limit=1)
    assert PersistentRequestQuota(path, lambda: 100.0).check("legacy", **limits) is None
    with pytest.raises(QuotaStoreError):
        PersistentRequestQuota(path, lambda: 99.0).check("legacy", **limits)
    assert PersistentRequestQuota(path, lambda: 101.0).check("legacy", **limits) == 59


def test_capacity_bounds_active_identities(tmp_path):
    quota = PersistentRequestQuota(str(tmp_path / "quota.sqlite3"), lambda: 100.0)
    limits = dict(training=False, request_limit=1, training_limit=1)
    for i in range(MAX_ACTIVE_IDENTITIES):
        assert quota.check(f"scoped:{i}", **limits) is None
    assert quota.check("scoped:overflow", **limits) == 60
    assert quota.check("scoped:0", **limits) == 60


def test_only_identity_digests_are_stored(tmp_path):
    path = str(tmp_path / "quota.sqlite3")
    PersistentRequestQuota(path).check("scoped:private-client", training=True,
                                       request_limit=2, training_limit=1)
    with sqlite3.connect(path) as db:
        identity, training = db.execute("SELECT identity, training FROM quota_events").fetchone()
    assert isinstance(identity, bytes) and len(identity) == 32
    assert b"private-client" not in identity and training == 1


KEY = "test-persistent-quota-key-with-32-plus-characters"


@pytest.fixture
def quota_env(monkeypatch, tmp_path):
    monkeypatch.setenv("AI_HUB_API_KEY", KEY)
    monkeypatch.delenv("AI_HUB_API_KEYS_JSON", raising=False)
    monkeypatch.setenv("AI_HUB_QUOTA_DB", str(tmp_path / "quota.sqlite3"))
    monkeypatch.setenv("AI_HUB_REQUESTS_PER_MINUTE", "1")
    monkeypatch.setenv("AI_HUB_TRAININGS_PER_MINUTE", "1")
    request_quota.reset()
    principal_request_quotas.reset()
    yield monkeypatch
    request_quota.reset()
    principal_request_quotas.reset()


def test_api_persistent_quota_survives_memory_reset(quota_env):
    api = TestClient(app, headers={"X-API-Key": KEY})
    assert api.get("/models").status_code == 200
    request_quota.reset()
    assert api.get("/models").status_code == 429
    assert api.get("/health").status_code == 200


def test_api_scoped_rotation_preserves_persistent_budget(quota_env):
    def registry(key):
        return json.dumps([dict(id="reader", sha256=token_sha256(key), scopes=["read"])])
    quota_env.setenv("AI_HUB_API_KEYS_JSON", registry(KEY))
    assert TestClient(app, headers={"X-API-Key": KEY}).get("/models").status_code == 200
    rotated = KEY + "-rotated"
    quota_env.setenv("AI_HUB_API_KEYS_JSON", registry(rotated))
    assert TestClient(app, headers={"X-API-Key": KEY}).get("/models").status_code == 401
    assert TestClient(app, headers={"X-API-Key": rotated}).get("/models").status_code == 429


@pytest.mark.parametrize("bad", ["", ":memory:", "relative.sqlite3"])
def test_invalid_store_config_does_not_fall_back(quota_env, bad):
    quota_env.setenv("AI_HUB_QUOTA_DB", bad)
    assert TestClient(app, headers={"X-API-Key": KEY}).get("/models").status_code == 503


def test_unavailable_store_does_not_fall_back(quota_env, tmp_path):
    quota_env.setenv("AI_HUB_QUOTA_DB", str(tmp_path / "missing" / "quota.sqlite3"))
    assert TestClient(app, headers={"X-API-Key": KEY}).get("/models").status_code == 503


def test_corrupt_store_does_not_fall_back(quota_env, tmp_path):
    path = tmp_path / "corrupt.sqlite3"
    path.write_bytes(b"not a sqlite database")
    quota_env.setenv("AI_HUB_QUOTA_DB", str(path))
    assert TestClient(app, headers={"X-API-Key": KEY}).get("/models").status_code == 503


def test_locked_store_does_not_fall_back(quota_env, tmp_path, monkeypatch):
    import ai_hub.persistent_quota as backend

    monkeypatch.setattr(backend, "BUSY_TIMEOUT_SECONDS", 0.01)
    path = tmp_path / "quota.sqlite3"
    with sqlite3.connect(path, isolation_level=None) as holder:
        holder.execute("BEGIN IMMEDIATE")
        try:
            response = TestClient(app, headers={"X-API-Key": KEY}).get("/models")
            assert response.status_code == 503
        finally:
            holder.rollback()
    assert TestClient(app, headers={"X-API-Key": KEY}).get("/models").status_code == 200
