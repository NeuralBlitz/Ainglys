import pytest
import sqlite3
from ai_hub.job_ledger import JobLedger


@pytest.fixture
def active(tmp_path):
    now = [100.0]
    store = JobLedger(str(tmp_path / "jobs.db"), lambda: now[0])
    job = store.submit("alice", {})
    return store, job, store.claim("worker"), now


def test_result_publication_is_fenced_and_owner_scoped(active):
    store, job, claim, _ = active
    assert not store.finish(job.id, "0"*64, "succeeded", result={"loss":1.0})
    assert store.get_result("alice", job.id) is None
    assert store.finish(job.id, claim.token, "succeeded", result={"loss":0.1})
    assert not store.finish(job.id, claim.token, "succeeded", result={"loss":0.2})
    reopened = JobLedger(store.path, store.clock)
    assert reopened.get_result("alice", job.id) == {"loss":0.1}
    assert reopened.get_result("bob", job.id) is None


@pytest.mark.parametrize("outcome,result", [
    ("failed", {"loss":1}), ("cancelled", {}), ("succeeded", []),
    ("succeeded", {"loss":float("nan")}), ("succeeded", {"x":"x"*65536}),
])
def test_invalid_results_leave_claim_running(active, outcome, result):
    store, job, claim, _ = active
    with pytest.raises(ValueError):
        store.finish(job.id, claim.token, outcome, result=result)
    assert store.get("alice", job.id).state == "running"
    assert store.get_result("alice", job.id) is None


def test_pruning_deletes_result_metadata(active):
    store, job, claim, now = active
    assert store.finish(job.id, claim.token, "succeeded", result={"loss":1})
    now[0] += 3600
    assert store.prune_terminal(3600) == 1
    with sqlite3.connect(store.path) as db:
        assert db.execute("SELECT COUNT(*) FROM job_results").fetchone()[0] == 0
