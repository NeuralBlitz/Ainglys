"""Opt-in trusted worker primitive for one synthetic-training claim.

The child is a separate CPU process, not an OS security sandbox. No model
artifacts are published and no user-controlled command is executed.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from .job_ledger import Claim, JobLedger

MAX_RUNTIME_SECONDS = 120


def _task_command():
    return [sys.executable, "-m", "ai_hub.job_worker", "--task"]


def _child_environment(directory: str):
    # Do not inherit API keys, registry entries, proxy secrets or PYTHONPATH.
    env = {name: os.environ[name] for name in ("PATH", "LANG", "LC_ALL", "LC_CTYPE")
           if name in os.environ}
    env.update(HOME=directory, TMPDIR=directory, CUDA_VISIBLE_DEVICES="",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1")
    return env


def run_claim(ledger: JobLedger, claim: Claim, *, timeout_seconds: int = 60) -> bool:
    """Run one trusted synthetic claim; return whether a terminal update committed.

    The caller must supply a genuine claim from the ledger. A process is killed
    and reaped before cancellation/timeout is acknowledged. Failure to update
    the ledger leaves recovery to lease expiration, not automatic replay.
    """
    if type(timeout_seconds) is not int or not 1 <= timeout_seconds <= MAX_RUNTIME_SECONDS:
        raise ValueError("Invalid worker runtime")
    if claim.job.spec.get("kind") != "synthetic_train":
        raise ValueError("Unsupported job kind")
    job_id, token = claim.job.id, claim.token
    if not ledger.renew(job_id, token, timeout_seconds + 15):
        current = ledger.get(claim.job.owner, job_id)
        if current and current.cancel_requested:
            return ledger.finish(job_id, token, "cancelled")
        return False
    deadline = time.monotonic() + timeout_seconds
    outcome = "failed"
    try:
        with tempfile.TemporaryDirectory(prefix="ainglys-job-") as directory:
            with tempfile.TemporaryFile() as source:
                source.write(json.dumps(claim.job.spec, allow_nan=False).encode("utf-8"))
                source.seek(0)
                child = subprocess.Popen(
                    _task_command(), stdin=source, stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL, cwd=directory,
                    env=_child_environment(directory),
                )
                try:
                    while True:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            break
                        current = ledger.get(claim.job.owner, job_id)
                        if not current or current.state != "running":
                            return False
                        if current.cancel_requested:
                            outcome = "cancelled"
                            break
                        try:
                            code = child.wait(timeout=min(remaining, 0.5))
                        except subprocess.TimeoutExpired:
                            continue
                        if time.monotonic() <= deadline and code == 0:
                            outcome = "succeeded"
                        break
                finally:
                    if child.poll() is None:
                        child.kill()
                    child.wait()
    except OSError:
        outcome = "failed"
    return ledger.finish(job_id, token, outcome)


def _task() -> int:
    """Fixed, non-publishing CPU synthetic training task, executed in the child."""
    import math
    import torch
    from .api import JobSubmission
    from .ml_engine import MLEngine

    raw = sys.stdin.buffer.read(65537)
    if len(raw) > 65536:
        return 1
    spec = json.loads(raw)
    if not isinstance(spec, dict) or spec.pop("kind", None) != "synthetic_train":
        return 1
    request = JobSubmission.model_validate(spec)
    torch.set_num_threads(1)
    torch.manual_seed(42)
    candidate = MLEngine(request.input_dim, request.hidden_dim, request.output_dim)
    if candidate.device.type != "cpu":
        return 1
    x = torch.randn(1000, request.input_dim)
    y = torch.randint(0, request.output_dim, (1000,))
    result = candidate.train(x, y, request.epochs, learning_rate=request.learning_rate)
    return 0 if math.isfinite(result["final_loss"]) else 1


if __name__ == "__main__":
    if sys.argv[1:] != ["--task"]:
        raise SystemExit(2)
    raise SystemExit(_task())
