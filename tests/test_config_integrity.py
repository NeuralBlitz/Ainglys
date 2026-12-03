import json
import pytest
from ai_hub.config import Config, DEFAULT_CONFIG


def test_defaults_are_independent_and_nested_overrides_preserve_defaults(tmp_path):
    a = Config(str(tmp_path / "a.json"))
    b = Config(str(tmp_path / "b.json"))
    a.set("api.port", 9000)
    assert b.get("api.port") == DEFAULT_CONFIG["api"]["port"] == 8000
    path = tmp_path / "partial.json"
    path.write_text('{"api":{"port":9001}}')
    c = Config(str(path))
    assert c.get("api.port") == 9001
    assert c.get("api.reload") is False


def test_failed_serialization_preserves_saved_and_in_memory_config(tmp_path):
    path = tmp_path / "config.json"
    config = Config(str(path))
    config.save()
    prior = path.read_bytes()
    with pytest.raises(ValueError):
        config.set("model.default_epochs", float("nan"))
    assert config.get("model.default_epochs") == 10
    assert path.read_bytes() == prior


def test_failed_replace_preserves_old_file(tmp_path, monkeypatch):
    import ai_hub.config as module
    path = tmp_path / "config.json"
    c = Config(str(path))
    c.save()
    old = path.read_bytes()
    def fail(*args):
        raise OSError("simulated failure")
    monkeypatch.setattr(module.os, "replace", fail)
    with pytest.raises(OSError):
        c.set("api.port", 9000)
    assert path.read_bytes() == old
    assert c.get("api.port") == 8000
    assert not list(tmp_path.glob(".config-*"))


def test_relative_filename_in_current_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    c = Config("config.json")
    c.set("api.port", 8123)
    assert json.loads((tmp_path / "config.json").read_text())["api"]["port"] == 8123
