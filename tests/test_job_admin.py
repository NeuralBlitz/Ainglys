from ai_hub.job_ledger import JobLedger
from ai_hub.job_admin import inventory

def test_inventory_reconciles_expiry_without_exposing_specs(tmp_path):
    now=[100.]
    ledger=JobLedger(str(tmp_path/"jobs.db"),lambda:now[0])
    ledger.submit("owner",{"private":"not in output"})
    ledger.submit("other",{})
    ledger.claim("worker",5)
    now[0]+=5
    result=inventory(ledger)
    assert result=={"counts":{"queued":1,"running":0,"succeeded":0,"failed":1,"cancelled":0},"total":2}
