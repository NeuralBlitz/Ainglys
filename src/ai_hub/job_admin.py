"""Trusted local ledger inspection and explicit retention maintenance."""
from __future__ import annotations
import argparse
import json
import os
from .job_ledger import JobLedger, JobStoreError


def inventory(ledger: JobLedger) -> dict:
    # Use the ledger transaction to reconcile expired claims before counting.
    with ledger._transaction() as (db, _):
        counts = dict.fromkeys(("queued", "running", "succeeded", "failed", "cancelled"), 0)
        for row in db.execute("SELECT state,COUNT(*) AS total FROM jobs GROUP BY state"):
            counts[row["state"]] = row["total"]
        return {"counts": counts, "total": sum(counts.values())}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prune-terminal-seconds", type=int)
    args = parser.parse_args(argv)
    try:
        ledger = JobLedger(os.environ.get("AI_HUB_JOB_DB", ""))
        if args.prune_terminal_seconds is not None:
            print(json.dumps({"pruned": ledger.prune_terminal(args.prune_terminal_seconds)}))
        else:
            print(json.dumps(inventory(ledger)))
    except (ValueError, JobStoreError):
        parser.exit(1, "Job ledger operation failed.\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
