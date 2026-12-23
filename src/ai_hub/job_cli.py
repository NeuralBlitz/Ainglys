"""Scoped job management commands; admission only, never starts a worker."""
import json
import os
import re
from urllib.parse import urlsplit

import click
import requests

_JOB_ID = re.compile(r"[0-9a-f]{32}\Z")
_REQUEST_KEY = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}\Z")


def _request(method, path, *, payload=None, params=None, request_key=None):
    token = os.environ.get("AI_HUB_API_KEY", "")
    if not 32 <= len(token) <= 1024:
        raise click.ClickException("Configure a scoped AI_HUB_API_KEY")
    base = os.environ.get("AI_HUB_API_URL", "http://localhost:8000").rstrip("/")
    try:
        parsed = urlsplit(base)
        if (parsed.scheme not in ("http", "https") or not parsed.hostname
                or parsed.username or parsed.password or parsed.query or parsed.fragment
                or parsed.path or (parsed.scheme == "http" and
                    parsed.hostname not in {"localhost", "127.0.0.1", "::1"})):
            raise ValueError("Unsafe API URL")
        parsed.port
    except ValueError as exc:
        raise click.ClickException("Use a root HTTPS API URL or localhost HTTP") from exc
    headers = {"X-API-Key": token}
    if request_key is not None:
        headers["Idempotency-Key"] = request_key
    try:
        with requests.Session() as session:
            # Avoid forwarding scoped credentials through ambient proxies.
            session.trust_env = False
            response = session.request(method, base + path, json=payload, params=params,
                                       headers=headers, timeout=(5, 15), allow_redirects=False)
            if not 200 <= response.status_code < 300:
                raise click.ClickException(f"Job API returned HTTP {response.status_code}")
            result = response.json()
    except (requests.RequestException, ValueError) as exc:
        raise click.ClickException("Job API request failed") from exc
    click.echo(json.dumps(result, indent=2))


@click.group("jobs")
def jobs():
    """Manage durable job admission (does not execute jobs)."""


@jobs.command("submit")
@click.option("--request-key", required=True)
@click.option("--input-dim", type=click.IntRange(1, 512), default=128)
@click.option("--hidden-dim", type=click.IntRange(1, 1024), default=256)
@click.option("--output-dim", type=click.IntRange(1, 128), default=10)
@click.option("--epochs", type=click.IntRange(1, 20), default=10)
def submit(request_key, input_dim, hidden_dim, output_dim, epochs):
    if not _REQUEST_KEY.fullmatch(request_key):
        raise click.ClickException("Invalid request key")
    _request("POST", "/jobs", request_key=request_key, payload={
        "input_dim": input_dim, "hidden_dim": hidden_dim,
        "output_dim": output_dim, "epochs": epochs,
    })


@jobs.command("list")
@click.option("--limit", type=click.IntRange(1, 100), default=50)
@click.option("--offset", type=click.IntRange(0, 4096), default=0)
def list_jobs(limit, offset):
    _request("GET", "/jobs", params={"limit": limit, "offset": offset})


def _job_path(job_id):
    if not _JOB_ID.fullmatch(job_id):
        raise click.ClickException("Invalid job ID")
    return "/jobs/" + job_id


@jobs.command("status")
@click.argument("job_id")
def status(job_id):
    _request("GET", _job_path(job_id))


@jobs.command("cancel")
@click.argument("job_id")
def cancel(job_id):
    _request("POST", _job_path(job_id) + "/cancel")


@jobs.command("result")
@click.argument("job_id")
def result(job_id):
    """Retrieve owned successful result metadata (requires result API)."""
    _request("GET", _job_path(job_id) + "/result")
