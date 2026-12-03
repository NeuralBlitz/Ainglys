"""Durable ledger lifecycle and transactional claim tests."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import sqlite3

import pytest

from ai_hub.job_ledger import JobLedger, JobCapacityError, JobStoreError, JobConflictError


class Clock:
    now = 100.0

    def __call__(self):
        return self.now


@pytest.fixture
def ledger(tmp_path):
    return JobLedger(str(tmp_path / "jobs.sqlite3"), Clock())


def worker_claim(args):
    path, i = args
    claim = JobLedger(path, lambda: 100.0).claim(f"worker-{i}")
    return claim.job.id if claim else None


def test_claim_is_single_winner_across_processes(ledger):
    job = ledger.submit("owner", {"kind": "train"})
    with ProcessPoolExecutor(max_workers=3, mp_context=multiprocessing.get_context("spawn")) as pool:
        results = list(pool.map(worker_claim, [(ledger.path, i) for i in range(12)]))
    assert results.count(job.id) == 1
    assert results.count(None) == 11
    assert ledger.get("owner", job.id).state == "running"


def test_lifecycle_survives_new_ledger_instance(ledger):
    job = ledger.submit("owner", {"kind": "train"})
    reopened = JobLedger(ledger.path, ledger.clock)
    assert reopened.get("owner", job.id) == job
    claim = reopened.claim("worker", 10)
    assert claim.job.state == "running"
    assert reopened.renew(job.id, claim.token, 30)
    assert reopened.finish(job.id, claim.token, "succeeded")
    assert not reopened.finish(job.id, claim.token, "failed")
    assert ledger.get("owner", job.id).state == "succeeded"


def test_owner_isolation_and_queued_cancellation(ledger):
    job = ledger.submit("alice", {})
    assert ledger.get("bob", job.id) is None
    assert not ledger.cancel("bob", job.id)
    assert ledger.cancel("alice", job.id)
    assert ledger.get("alice", job.id).state == "cancelled"
    assert ledger.claim("worker") is None


def test_running_cancellation_is_cooperative(ledger):
    job = ledger.submit("alice", {})
    claim = ledger.claim("worker")
    assert not ledger.finish(job.id, claim.token, "cancelled")
    assert ledger.cancel("alice", job.id)
    current = ledger.get("alice", job.id)
    assert current.state == "running" and current.cancel_requested
    assert not ledger.renew(job.id, claim.token)
    assert ledger.finish(job.id, claim.token, "cancelled")
    assert ledger.get("alice", job.id).state == "cancelled"


def test_expiry_prevents_stale_completion_and_replay(ledger):
    job = ledger.submit("owner", {})
    claim = ledger.claim("worker", 10)
    ledger.clock.now += 10
    assert not ledger.finish(job.id, claim.token, "succeeded")
    assert not ledger.renew(job.id, claim.token)
    assert ledger.get("owner", job.id).state == "failed"
    assert ledger.claim("other-worker") is None


def test_wrong_claim_token_cannot_mutate_job(ledger):
    job = ledger.submit("owner", {})
    claim = ledger.claim("worker")
    assert not ledger.renew(job.id, "0" * 64)
    assert not ledger.finish(job.id, "0" * 64, "failed")
    with sqlite3.connect(ledger.path) as db:
        stored = db.execute("SELECT token_hash FROM jobs WHERE id=?", (job.id,)).fetchone()[0]
    assert stored != claim.token
    assert claim.token not in repr(claim)
    assert ledger.finish(job.id, claim.token, "succeeded")


def test_capacity_and_terminal_pruning(ledger, monkeypatch):
    import ai_hub.job_ledger as module
    monkeypatch.setattr(module, "MAX_OWNER_JOBS", 1)
    monkeypatch.setattr(module, "MAX_ACTIVE_JOBS", 2)
    monkeypatch.setattr(module, "MAX_RECORDS", 3)
    first = ledger.submit("a", {})
    with pytest.raises(JobCapacityError):
        ledger.submit("a", {})
    second = ledger.submit("b", {})
    with pytest.raises(JobCapacityError):
        ledger.submit("c", {})
    assert ledger.cancel("a", first.id)
    third = ledger.submit("c", {})
    assert ledger.cancel("c", third.id)
    with pytest.raises(JobCapacityError):
        ledger.submit("d", {})
    ledger.clock.now += 3600
    assert ledger.prune_terminal(3600) == 2
    assert ledger.get("b", second.id).state == "queued"
    assert ledger.submit("d", {}).state == "queued"


@pytest.mark.parametrize("spec", [[], {"bad": float("nan")}, {"oversize": "x" * 65536}])
def test_invalid_payloads_rejected(ledger, spec):
    with pytest.raises(ValueError):
        ledger.submit("owner", spec)


def test_clock_rollback_fails_closed(ledger):
    job = ledger.submit("owner", {})
    ledger.clock.now -= 1
    with pytest.raises(JobStoreError):
        ledger.claim("worker")
    ledger.clock.now += 1
    assert ledger.get("owner", job.id).state == "queued"


def test_corrupt_database_fails_closed(tmp_path):
    path = tmp_path / "broken.sqlite3"
    path.write_bytes(b"not sqlite")
    with pytest.raises(JobStoreError):
        JobLedger(str(path)).submit("owner", {})


def submit_retry(path):
    return JobLedger(path, lambda: 100.0).submit(
        "owner", {"kind": "train", "seed": 42}, request_key="request-1"
    ).id


def test_concurrent_submissions_are_deduplicated(ledger):
    with ProcessPoolExecutor(max_workers=3, mp_context=multiprocessing.get_context("spawn")) as pool:
        results = list(pool.map(submit_retry, [ledger.path] * 12))
    assert len(set(results)) == 1
    with sqlite3.connect(ledger.path) as db:
        assert db.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == 1
        assert db.execute("SELECT COUNT(*) FROM job_submissions").fetchone()[0] == 1


def test_identical_retry_returns_existing_job_even_at_capacity(ledger, monkeypatch):
    import ai_hub.job_ledger as module
    monkeypatch.setattr(module, "MAX_OWNER_JOBS", 1)
    first = ledger.submit("alice", {"kind": "train", "seed": 1}, request_key="retry")
    reopened = JobLedger(ledger.path, ledger.clock)
    assert reopened.submit("alice", {"seed": 1, "kind": "train"}, request_key="retry") == first
    with pytest.raises(JobCapacityError):
        reopened.submit("alice", {}, request_key="another")
    claim = reopened.claim("worker")
    assert reopened.finish(first.id, claim.token, "succeeded")
    assert reopened.submit("alice", first.spec, request_key="retry").state == "succeeded"


def test_conflicting_retry_does_not_overwrite_spec(ledger):
    first = ledger.submit("alice", {"seed": 1}, request_key="same")
    with pytest.raises(JobConflictError):
        ledger.submit("alice", {"seed": 2}, request_key="same")
    assert ledger.get("alice", first.id).spec == {"seed": 1}


def test_request_key_namespace_is_owner_scoped(ledger):
    first = ledger.submit("alice", {}, request_key="same")
    second = ledger.submit("bob", {}, request_key="same")
    assert first.id != second.id
    assert ledger.get("alice", second.id) is None


def test_terminal_pruning_releases_idempotency_key(ledger):
    first = ledger.submit("owner", {}, request_key="reuse")
    assert ledger.cancel("owner", first.id)
    ledger.clock.now += 3600
    assert ledger.prune_terminal(3600) == 1
    with sqlite3.connect(ledger.path) as db:
        assert db.execute("SELECT COUNT(*) FROM job_submissions").fetchone()[0] == 0
    assert ledger.submit("owner", {}, request_key="reuse").id != first.id


@pytest.mark.parametrize("key", ["", "bad key", "x" * 65, 123])
def test_invalid_request_keys_rejected(ledger, key):
    with pytest.raises(ValueError):
        ledger.submit("owner", {}, request_key=key)


def test_existing_schema_upgrades_without_losing_jobs(ledger):
    original = ledger.submit("owner", {"kind": "train"})
    with sqlite3.connect(ledger.path) as db:
        db.execute("DROP TABLE job_submissions")
    reopened = JobLedger(ledger.path, ledger.clock)
    assert reopened.get("owner", original.id) == original
    newer = reopened.submit("owner", {"kind": "train"}, request_key="new")
    assert newer.id != original.id
