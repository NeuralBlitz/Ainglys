import sys
import pytest
from ai_hub import job_worker
from ai_hub.job_ledger import JobLedger

@pytest.mark.parametrize("output,success", [
    ('{"final_loss":0.25,"epochs":1}', True),
    ('{"final_loss":NaN,"epochs":1}', False),
    ('{"final_loss":0.25,"epochs":true}', False),
    ('{"final_loss":0.25,"epochs":1,"extra":1}', False),
    ('{"final_loss":0.25,"epochs":1,"epochs":1}', False),
    ('{"final_loss":-0.25,"epochs":1}', False),
    ('{"final_loss":0.25,"epochs":2}', False),
    ("x"*4097, False),
])
def test_worker_result_is_validated_and_committed(tmp_path, monkeypatch, output, success):
    ledger = JobLedger(str(tmp_path/"jobs.db"))
    job = ledger.submit("owner", {"kind":"synthetic_train","epochs":1})
    claim = ledger.claim("worker")
    monkeypatch.setattr(job_worker, "_task_command",
                        lambda: [sys.executable, "-c", "print("+repr(output)+")"])
    assert job_worker.run_claim(ledger, claim, timeout_seconds=10)
    assert ledger.get("owner",job.id).state == ("succeeded" if success else "failed")
    assert ledger.get_result("owner",job.id) == ({"final_loss":0.25,"epochs":1} if success else None)
