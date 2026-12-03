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

## Idempotent submission

Trusted callers may supply `request_key` to `submit(owner, spec, request_key=...)`. The key uses the same 1–64 ASCII identifier format as client IDs. The ledger binds the key to the owner and a digest of the sorted-key JSON encoding of the specification in the same transaction as job creation.

- An identical retry returns the existing job's current state without allocating another slot, including at capacity or after completion.
- A changed specification under the same owner/key raises `JobConflictError`; another owner has an independent key namespace.
- Terminal retention pruning also removes the associated key; a retry after pruning can create new work. Do not assume indefinite deduplication.
- Existing databases acquire a separate submission mapping table on the next transaction, without rewriting jobs. No key is required for existing callers.
- Request keys are identifiers, not secrets. The HTTP layer must still bind owners to authenticated identities and validate typed job specifications. Idempotent submission does not guarantee exactly-once execution or external effects.

## Bounds and operations

- 128 active jobs globally; 8 active jobs per owner; 4096 records total.
- At most four live running claims globally, one per owner and one per worker ID. A saturated owner is skipped when selecting queued work. These limits govern ledger claims, not actual CPU/memory usage or processes that outlive an expired lease.
- JSON specification at most 64 KiB; leases 1–300 seconds.
- Explicit trusted retention pruning removes terminal records at least one hour old, never active jobs.
- Database errors or observed wall-clock rollback stop admission rather than allowing unsafe state changes.
- Use an absolute database filename in a private local filesystem directory with restricted permissions. Do not share it over network storage. Backups, clock synchronization, and disk-space management are operator responsibilities.

The existing extended Python CI suite discovers the ledger tests. They cover concurrent process claims, owner isolation, token fencing, expiry, cooperative cancellation, capacity, retention and storage failures.

## Integration gates

The experimental [job API](JOB_API.md) supplies authenticated owner binding, a bounded synthetic training schema and HTTP idempotency handling. Before enabling execution or production use, implement admission reservations, execution-worker isolation, hard execution deadlines, artifact staging and publication fencing, structured audit events, and operational recovery. The ledger alone is not an execution sandbox, distributed scheduler, exactly-once guarantee, or production-ready job service.

Related: [issue #3](https://github.com/NeuralBlitz/Ainglys/issues/3).
