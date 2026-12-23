import pytest
from ai_hub.job_ledger import JobLedger

@pytest.mark.parametrize("token", ["G"*64, "\ud800"*64, "0"*63, None])
def test_invalid_claim_token_rejected_before_mutation(tmp_path,token):
    ledger=JobLedger(str(tmp_path/"jobs.db"))
    job=ledger.submit("owner",{})
    claim=ledger.claim("worker")
    with pytest.raises(ValueError):
        ledger.renew(job.id,token)
    with pytest.raises(ValueError):
        ledger.finish(job.id,token,"failed")
    assert ledger.finish(job.id,claim.token,"succeeded")
