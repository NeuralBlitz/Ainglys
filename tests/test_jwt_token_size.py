import pytest
from fastapi import HTTPException
from ai_hub import security

@pytest.mark.parametrize("token",[None,"","x"*16385])
def test_invalid_jwt_rejected_before_decoding(monkeypatch,token):
    def forbidden(*args,**kwargs):
        raise AssertionError("oversized input reached decoder")
    monkeypatch.setattr(security.jwt,"decode",forbidden)
    with pytest.raises(HTTPException) as exc:
        security.verify_token(token)
    assert exc.value.status_code==401

def test_issued_token_obeys_same_size_bound(monkeypatch):
    monkeypatch.setenv("JWT_SECRET_KEY","test-signing-key-at-least-32-characters")
    with pytest.raises(ValueError,match="size"):
        security.create_access_token({"sub":"user","large":"x"*20000})
    assert security.verify_token(security.create_access_token({"sub":"user"})).username=="user"
