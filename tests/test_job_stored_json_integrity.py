import sqlite3
import pytest
from ai_hub.job_ledger import JobLedger,JobStoreError

@pytest.mark.parametrize("payload",['{"a":1,"a":2}','{"a":NaN}','[]','not JSON'])
def test_corrupted_stored_spec_fails_closed(tmp_path,payload):
    ledger=JobLedger(str(tmp_path/"jobs.db"))
    job=ledger.submit("owner",{})
    with sqlite3.connect(ledger.path) as db:
        db.execute("UPDATE jobs SET spec=? WHERE id=?",(payload,job.id))
    with pytest.raises(JobStoreError):
        ledger.get("owner",job.id)
    with pytest.raises(JobStoreError):
        ledger.claim("worker")
    with sqlite3.connect(ledger.path) as db:
        assert db.execute("SELECT state FROM jobs").fetchone()[0]=="queued"

def test_corrupted_stored_result_fails_closed(tmp_path):
    ledger=JobLedger(str(tmp_path/"jobs.db"))
    job=ledger.submit("owner",{})
    claim=ledger.claim("worker")
    ledger.finish(job.id,claim.token,"succeeded",result={"loss":.1})
    with sqlite3.connect(ledger.path) as db:
        db.execute("UPDATE job_results SET payload='{} trailing'")
    with pytest.raises(JobStoreError):
        ledger.get_result("owner",job.id)
