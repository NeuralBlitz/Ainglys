from datetime import datetime, timedelta, timezone
import jwt
import pytest
from fastapi import HTTPException
from ai_hub.security import create_access_token, verify_token, verify_password, hash_password, authenticate_user

SECRET = "test-only-jwt-claim-secret-at-least-32-characters"


@pytest.fixture(autouse=True)
def secret(monkeypatch):
    monkeypatch.setenv("JWT_SECRET_KEY", SECRET)


@pytest.mark.parametrize("payload", [
    {"sub":"user"}, {"exp":4102444800}, {"sub":"", "exp":4102444800},
    {"sub":"user", "exp":4102444800, "scopes":"admin"},
    {"sub":"user", "exp":4102444800, "scopes":[1]},
])
def test_signed_but_invalid_claims_are_denied(payload):
    with pytest.raises(HTTPException) as exc:
        verify_token(jwt.encode(payload, SECRET, algorithm="HS256"))
    assert exc.value.status_code == 401


def test_valid_token_and_lifetime_bounds():
    assert verify_token(create_access_token({"sub":"user","scopes":["read"]})).username == "user"
    for duration in (timedelta(0), timedelta(seconds=-1), timedelta(days=2)):
        with pytest.raises(ValueError):
            create_access_token({"sub":"user"}, duration)


def test_disabled_user_and_malformed_password_record():
    stored = hash_password("password")
    assert verify_password("password", stored)
    assert not verify_password(None, stored)
    assert not verify_password("password", None)
    assert authenticate_user({"user":{"username":"user","hashed_password":stored,"disabled":True}},
                             "user", "password") is None
