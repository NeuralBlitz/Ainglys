from types import SimpleNamespace
import requests
import pytest
from ai_hub.dashboard_transport import DashboardSession

def test_redirects_proxies_and_foreign_origins_are_blocked(monkeypatch):
    calls=[]
    def send(self,method,url,**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(status_code=302)
    monkeypatch.setattr(requests.Session,"request",send)
    with DashboardSession("https://example.test","test-only-token") as session:
        assert not session.trust_env
        with pytest.raises(ValueError):
            session.get("https://other.test/models")
        assert calls==[]
        with pytest.raises(requests.HTTPError,match="redirect refused"):
            session.get("https://example.test/models",allow_redirects=True)
        assert calls[0]["allow_redirects"] is False
        assert calls[0]["timeout"]==(5,180)

def test_remote_plain_http_rejected_before_session_use():
    with pytest.raises(ValueError):
        DashboardSession("http://example.test","test-only-token")
