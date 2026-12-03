"""Ledger-level resource claims; no assertion of physical process isolation."""
from ai_hub.job_ledger import JobLedger


def test_claim_skips_saturated_owner_and_worker(tmp_path):
    store = JobLedger(str(tmp_path / "jobs.db"), lambda: 100.0)
    a = store.submit("alice", {})
    b = store.submit("alice", {})
    c = store.submit("bob", {})
    first = store.claim("worker-1")
    assert first.job.id in {a.id, b.id, c.id}
    assert store.claim("worker-1") is None
    second = store.claim("worker-2")
    assert first.job.owner != second.job.owner
    assert store.claim("worker-3") is None
    alice = first if first.job.owner == "alice" else second
    assert store.finish(alice.job.id, alice.token, "succeeded")
    assert store.claim("worker-3").job.owner == "alice"


def test_global_running_claim_bound(tmp_path):
    store = JobLedger(str(tmp_path / "jobs.db"), lambda: 100.0)
    for i in range(6):
        store.submit(f"owner-{i}", {})
    claims = [store.claim(f"worker-{i}") for i in range(4)]
    assert all(claims)
    assert store.claim("overflow") is None
    assert store.finish(claims[0].job.id, claims[0].token, "failed")
    assert store.claim("overflow") is not None
