import pytest
from ai_hub.job_ledger import JobLedger
from ai_hub import job_dispatch

def test_dispatch_claims_at_most_one_job(tmp_path,monkeypatch):
    store=JobLedger(str(tmp_path/"jobs.db"))
    a=store.submit("a",{"kind":"synthetic_train"})
    b=store.submit("b",{"kind":"synthetic_train"})
    def finish(ledger,claim,**kwargs):
        return ledger.finish(claim.job.id,claim.token,"succeeded")
    monkeypatch.setattr(job_dispatch,"run_claim",finish)
    assert job_dispatch.dispatch_once(store,"worker")=="completed"
    assert {store.get("a",a.id).state,store.get("b",b.id).state}=={"queued","succeeded"}
    assert job_dispatch.dispatch_once(store,"worker")=="completed"
    assert job_dispatch.dispatch_once(store,"worker")=="idle"

def test_invalid_timeout_does_not_claim(tmp_path):
    store=JobLedger(str(tmp_path/"jobs.db"))
    job=store.submit("a",{})
    with pytest.raises(ValueError):
        job_dispatch.dispatch_once(store,"worker",0)
    assert store.get("a",job.id).state=="queued"
