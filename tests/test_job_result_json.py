import pytest
from ai_hub.job_ledger import JobLedger

@pytest.mark.parametrize("payload", [{1: "value"}, {"tuple":(1,2)}, {"bad":"\ud800"}])
def test_noncanonical_result_does_not_consume_claim(tmp_path,payload):
    store=JobLedger(str(tmp_path/"jobs.db"))
    job=store.submit("owner",{})
    claim=store.claim("worker")
    with pytest.raises(ValueError):
        store.finish(job.id,claim.token,"succeeded",result=payload)
    assert store.get("owner",job.id).state=="running"
    assert store.finish(job.id,claim.token,"succeeded",result={"loss":0.1})
