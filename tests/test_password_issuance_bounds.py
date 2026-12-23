import pytest
from ai_hub.security import hash_password,verify_password

@pytest.mark.parametrize("password",[None,"","x"*4097])
def test_invalid_password_rejected_before_hashing(password):
    with pytest.raises(ValueError):
        hash_password(password)

def test_supported_unicode_password_round_trip():
    password="valid café password"
    assert verify_password(password,hash_password(password))
