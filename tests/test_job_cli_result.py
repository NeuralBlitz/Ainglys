from click.testing import CliRunner
from ai_hub import job_cli

def test_result_cli_validates_id_and_uses_owned_result_endpoint(monkeypatch):
    calls=[]
    monkeypatch.setattr(job_cli,"_request",lambda *a,**kw:calls.append(a))
    runner=CliRunner()
    assert runner.invoke(job_cli.jobs,["result","../model"]).exit_code!=0
    assert not calls
    assert runner.invoke(job_cli.jobs,["result","a"*32]).exit_code==0
    assert calls==[("GET","/jobs/"+"a"*32+"/result")]
