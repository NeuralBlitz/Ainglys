from click.testing import CliRunner
from ai_hub.cli import cli


def test_api_start_defaults_to_loopback(monkeypatch):
    import uvicorn
    calls = []
    monkeypatch.setattr(uvicorn, "run", lambda *a, **kw: calls.append(kw))
    assert CliRunner().invoke(cli, ["api","start"]).exit_code == 0
    assert calls[0]["host"] == "127.0.0.1"


def test_web_start_uses_installed_script_and_safe_bind(monkeypatch):
    import subprocess
    from pathlib import Path
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda args, **kwargs: calls.append((args, kwargs)))
    monkeypatch.setenv("AI_HUB_API_URL", "http://localhost:8000")
    result = CliRunner().invoke(cli, ["web","start","--api-url","http://localhost:9000"])
    assert result.exit_code == 0, result.output
    args, kwargs = calls[0]
    assert Path(args[2]).is_file()
    assert args[-2:] == ["--server.address","127.0.0.1"]
    assert kwargs["check"] is True
    assert __import__("os").environ["AI_HUB_API_URL"] == "http://localhost:9000"
