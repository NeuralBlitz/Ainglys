import pytest
from fastapi import HTTPException
from ai_hub.security import sanitize_path

@pytest.mark.parametrize("path", ["a/../b", "../a", "/tmp/x", "C:\\temp\\a", "a\\..\\b", "a\x00b", ""])
def test_invalid_path_components_rejected(path):
    with pytest.raises(HTTPException):
        sanitize_path(path)

def test_valid_relative_path():
    assert sanitize_path("models/example.pt")=="models/example.pt"
    assert sanitize_path("models/with..dots.pt")=="models/with..dots.pt"
