from click.testing import CliRunner
import pytest
from ai_hub.cli import cli
import ai_hub.job_cli as module


@pytest.fixture
def calls(monkeypatch):
    monkeypatch.setenv("AI_HUB_API_KEY", "test-job-cli-token-at-least-32-characters")
    monkeypatch.setenv("AI_HUB_API_URL", "http://localhost:8000")
    captured = []
    class Response:
        status_code = 200
        def json(self):
            return {"state":"queued"}
    class Session:
        trust_env = True
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def request(self, method, url, **kwargs):
            captured.append((method, url, kwargs, self.trust_env))
            return Response()
    monkeypatch.setattr(module.requests, "Session", Session)
    return captured


def test_submit_requires_stable_key_and_bounded_parameters(calls):
    runner = CliRunner()
    result = runner.invoke(cli, ["jobs","submit","--request-key","retry-1","--epochs","2"])
    assert result.exit_code == 0, result.output
    method, url, kwargs, trust_env = calls[0]
    assert method == "POST" and url.endswith("/jobs")
    assert kwargs["headers"]["Idempotency-Key"] == "retry-1"
    assert kwargs["json"]["epochs"] == 2
    assert kwargs["allow_redirects"] is False and not trust_env
    assert runner.invoke(cli, ["jobs","submit"]).exit_code != 0


@pytest.mark.parametrize("url", ["http://remote.example","https://a:b@example.com","https://example.com?x=1"])
def test_unsafe_remote_urls_rejected(calls, monkeypatch, url):
    monkeypatch.setenv("AI_HUB_API_URL", url)
    assert CliRunner().invoke(cli, ["jobs","list"]).exit_code != 0
    assert not calls


def test_status_and_cancel_validate_job_ids(calls):
    runner = CliRunner()
    assert runner.invoke(cli, ["jobs","status","../models"]).exit_code != 0
    assert not calls
    assert runner.invoke(cli, ["jobs","cancel","a"*32]).exit_code == 0
    assert calls[0][1].endswith("/jobs/"+"a"*32+"/cancel")
