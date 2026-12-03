import json
import pytest
from fastapi.testclient import TestClient
from ai_hub.api import app
from ai_hub.api_principals import token_sha256
from ai_hub.job_ledger import JobLedger
from ai_hub.request_quota import principal_request_quotas

@pytest.fixture
def clients(monkeypatch,tmp_path):
    tokens=["test-result-alice-token-at-least-32-characters","test-result-bob-token-at-least-32-characters","test-result-trainer-token-at-least-32-characters"]
    monkeypatch.setenv("AI_HUB_API_KEYS_JSON",json.dumps([dict(id=i,sha256=token_sha256(t),scopes=s) for i,t,s in zip(["alice","bob","trainer"],tokens,[["read","train"],["read"],["train"]])]))
    path=str(tmp_path/"jobs.db")
    monkeypatch.setenv("AI_HUB_JOB_DB",path)
    monkeypatch.delenv("AI_HUB_QUOTA_DB",raising=False)
    monkeypatch.setenv("AI_HUB_REQUESTS_PER_MINUTE","20")
    monkeypatch.setenv("AI_HUB_TRAININGS_PER_MINUTE","10")
    principal_request_quotas.reset()
    yield [TestClient(app,headers={"X-API-Key":t}) for t in tokens],JobLedger(path)
    principal_request_quotas.reset()

def test_owned_result_requires_success_and_read_scope(clients):
    (alice,bob,trainer),ledger=clients
    job=alice.post("/jobs",json={},headers={"Idempotency-Key":"job-1"}).json()
    url="/jobs/"+job["id"]+"/result"
    assert alice.get(url).status_code==404
    claim=ledger.claim("worker")
    assert ledger.finish(job["id"],claim.token,"succeeded",result={"final_loss":0.5})
    assert alice.get(url).json()=={"id":job["id"],"result":{"final_loss":0.5}}
    assert bob.get(url).status_code==404
    assert trainer.get(url).status_code==403
    assert TestClient(app).get(url).status_code==401
