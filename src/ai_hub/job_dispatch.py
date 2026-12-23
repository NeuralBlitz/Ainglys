"""Explicit operator-invoked dispatch of at most one trusted job."""
from __future__ import annotations
import argparse
import os
import uuid
from .job_ledger import JobLedger, JobStoreError
from .job_worker import run_claim, MAX_RUNTIME_SECONDS


def dispatch_once(ledger: JobLedger, worker: str, timeout_seconds: int = 60) -> str:
    if type(timeout_seconds) is not int or not 1 <= timeout_seconds <= MAX_RUNTIME_SECONDS:
        raise ValueError("Invalid worker runtime")
    claim = ledger.claim(worker, lease_seconds=timeout_seconds + 15)
    if claim is None:
        return "idle"
    try:
        committed = run_claim(ledger, claim, timeout_seconds=timeout_seconds)
    except ValueError:
        committed = ledger.finish(claim.job.id, claim.token, "failed")
    return "completed" if committed else "lost-claim"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout", type=int, default=60)
    args = parser.parse_args(argv)
    try:
        ledger = JobLedger(os.environ.get("AI_HUB_JOB_DB", ""))
        status = dispatch_once(ledger, "worker-" + uuid.uuid4().hex, args.timeout)
    except (ValueError, JobStoreError):
        parser.exit(1, "Worker configuration or ledger unavailable.\n")
    print(status)
    return 1 if status == "lost-claim" else 0


if __name__ == "__main__":
    raise SystemExit(main())
