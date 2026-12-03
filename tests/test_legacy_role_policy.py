import asyncio
import pytest
from fastapi import HTTPException
from ai_hub.security import require_role,User

def test_unknown_required_role_fails_closed():
    with pytest.raises(ValueError):
        require_role("admn")

def test_unknown_user_role_is_denied():
    with pytest.raises(HTTPException) as exc:
        asyncio.run(require_role("user")(User(username="test",role="unknown")))
    assert exc.value.status_code==403

def test_known_hierarchy_retained():
    user=User(username="test",role="admin")
    assert asyncio.run(require_role("researcher")(user))==user
