"""Durable ledger lifecycle and transactional claim tests."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import sqlite3

import pytest

from ai_hub.job_ledger import JobLedger, JobCapacityError, JobStoreError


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
