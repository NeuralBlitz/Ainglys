"""Render opt-in job overlay without starting services or printing secrets."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import pytest


def test_job_overlay_keeps_private_separate_volume():
    if not shutil.which("docker"):
        pytest.skip("Docker unavailable")
    if subprocess.run(["docker", "compose", "version"], capture_output=True).returncode:
        pytest.skip("Compose unavailable")
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, AI_HUB_API_KEY="test-only-compose-key-32-characters",
               AI_HUB_API_KEYS_JSON=json.dumps([dict(id="reader", sha256="0"*64, scopes=["read"])]))
    result = subprocess.run(["docker", "compose", "-f", "docker-compose.yml", "-f",
                             "compose.jobs.yml", "config", "--format", "json"],
                            cwd=root, env=env, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, "Job overlay configuration failed"
    config = json.loads(result.stdout)
    api = config["services"]["api"]
    assert api["environment"]["AI_HUB_JOB_DB"] == "/app/job-state/jobs.sqlite3"
    mounts = {v["target"]: v for v in api["volumes"]}
    assert mounts["/app/job-state"]["source"] == "job_data"
    assert mounts["/app/job-state"]["type"] == "volume"
    assert mounts["/app/models"]["source"] != "job_data"
    assert set(config["services"]) <= {"api", "ui"}
    assert all(p["host_ip"] == "127.0.0.1" for p in api["ports"])
