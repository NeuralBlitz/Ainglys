# Durable job ledger (internal foundation)

The `ai_hub.job_ledger.JobLedger` module provides an internal SQLite lifecycle ledger for future training orchestration. It does **not** execute jobs, expose HTTP routes, or change the synchronous training API. A trusted caller must validate the job specification and authenticate the owner and worker before invoking this module. Job specs are stored as JSON, not interpreted as commands; do not put credentials or sensitive training data into them.

## Lifecycle

| State | Allowed transition |
| --- | --- |
| queued | running via atomic claim; cancelled by owner |
| running | succeeded or failed by current claim holder; cancelled after owner request and worker acknowledgement; failed on lease expiry |
| succeeded, failed, cancelled | terminal; only trusted retention pruning |

Claims are ordered by creation timestamp and ID. SQLite immediate transactions serialize admission and claim changes across processes sharing a private database on the same trusted host. Claim tokens are random, stored as hashes, and omitted from claim representations. A current token is required for renewal and terminal completion. The ledger detects expired leases on subsequent operations and fails the job without automatic replay. This prevents a stale worker from committing further ledger state, not from performing external work.

A running cancellation request is cooperative: it prevents lease renewal but does not kill an executing process. An acknowledged cancellation is terminal; success/failure may still be reported if the operation finishes before acknowledgement. An expired lease records failure with unknown execution outcome. Reconciliation of external side effects is not implemented.

## Bounds and operations

- 128 active jobs globally; 8 active jobs per owner; 4096 records total.
- JSON specification at most 64 KiB; leases 1–300 seconds.
- Explicit trusted retention pruning removes terminal records at least one hour old, never active jobs.
- Database errors or observed wall-clock rollback stop admission rather than allowing unsafe state changes.
- Use an absolute database filename in a private local filesystem directory with restricted permissions. Do not share it over network storage. Backups, clock synchronization, and disk-space management are operator responsibilities.

The existing extended Python CI suite discovers the ledger tests. They cover concurrent process claims, owner isolation, token fencing, expiry, cooperative cancellation, capacity, retention and storage failures.

## Integration gates

Before exposing a job API, implement authenticated owner binding and typed job schemas, admission reservations, idempotency, execution-worker isolation, hard execution deadlines, artifact staging and publication fencing, structured audit events, and operational recovery. The ledger alone is not an execution sandbox, distributed scheduler, exactly-once guarantee, or production-ready job service.

Related: [issue #3](https://github.com/NeuralBlitz/Ainglys/issues/3).
