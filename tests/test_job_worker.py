"""Tests for the trusted worker primitive; no automatic worker service."""
import sys
import threading
import time

import pytest

from ai_hub.job_ledger import JobLedger
from ai_hub import job_worker


@pytest.fixture
def ledger(tmp_path):
    return JobLedger(str(tmp_path / "jobs.sqlite3"))


def claim_job(ledger):
    job = ledger.submit("owner", {"kind": "synthetic_train", "input_dim": 2,
                                 "hidden_dim": 4, "output_dim": 2, "epochs": 1})
    return job, ledger.claim("worker")


def test_worker_executes_small_synthetic_task(ledger):
    job, claim = claim_job(ledger)
    assert job_worker.run_claim(ledger, claim, timeout_seconds=90)
    assert ledger.get("owner", job.id).state == "succeeded"
    result = ledger.get_result("owner", job.id)
    assert result["epochs"] == 1
    assert 0 <= result["final_loss"] < float("inf")
    assert JobLedger(ledger.path).get_result("owner", job.id) == result
    assert ledger.get_result("other-owner", job.id) is None


def test_worker_kills_timed_out_child(ledger, monkeypatch):
    monkeypatch.setattr(job_worker, "_task_command",
                        lambda: [sys.executable, "-c", "import time; time.sleep(30)"])
    job, claim = claim_job(ledger)
    start = time.monotonic()
    assert job_worker.run_claim(ledger, claim, timeout_seconds=1)
    assert time.monotonic() - start < 15
    assert ledger.get("owner", job.id).state == "failed"


def test_worker_acknowledges_cancellation(ledger, monkeypatch):
    monkeypatch.setattr(job_worker, "_task_command",
                        lambda: [sys.executable, "-c", "import time; time.sleep(30)"])
    job, claim = claim_job(ledger)
    def cancel():
        time.sleep(0.3)
        ledger.cancel("owner", job.id)
    thread = threading.Thread(target=cancel)
    thread.start()
    try:
        assert job_worker.run_claim(ledger, claim, timeout_seconds=10)
    finally:
        thread.join()
    assert ledger.get("owner", job.id).state == "cancelled"


def test_worker_does_not_inherit_api_credentials(monkeypatch, tmp_path):
    for name in ("AI_HUB_API_KEY", "AI_HUB_API_KEYS_JSON", "JWT_SECRET_KEY", "PYTHONPATH"):
        monkeypatch.setenv(name, "do-not-inherit")
    env = job_worker._child_environment(str(tmp_path))
    assert all(name not in env for name in
               ("AI_HUB_API_KEY", "AI_HUB_API_KEYS_JSON", "JWT_SECRET_KEY", "PYTHONPATH"))
    assert env["CUDA_VISIBLE_DEVICES"] == ""


def test_worker_rejects_unsupported_kind(ledger):
    ledger.submit("owner", {"kind": "unrecognized"})
    claim = ledger.claim("worker")
    with pytest.raises(ValueError):
        job_worker.run_claim(ledger, claim)
