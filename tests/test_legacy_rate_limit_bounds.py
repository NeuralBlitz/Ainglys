from concurrent.futures import ThreadPoolExecutor
import pytest
from ai_hub import security

def test_concurrent_legacy_limiter_has_exact_admission_count(monkeypatch):
    monkeypatch.setattr(security,"rate_limit_db",{})
    with ThreadPoolExecutor(max_workers=8) as pool:
        results=list(pool.map(lambda _:security.check_rate_limit("client",5,60),range(30)))
    assert sum(results)==5
    assert "client" not in security.rate_limit_db

def test_capacity_is_bounded_without_evicting_active_identity(monkeypatch):
    monkeypatch.setattr(security,"rate_limit_db",{})
    monkeypatch.setattr(security,"MAX_RATE_LIMIT_IDENTITIES",1)
    now=[100.]
    monkeypatch.setattr(security.time,"monotonic",lambda:now[0])
    assert security.check_rate_limit("a",1,10)
    assert not security.check_rate_limit("b",1,10)
    assert not security.check_rate_limit("a",1,10)
    now[0]=110.
    assert security.check_rate_limit("b",1,10)
