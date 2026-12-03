# Persistent quota accounting (opt-in)

Ainglys supports a SQLite-backed rolling 60-second request and training admission budget on **one trusted host**. Separate API processes can coordinate their budgets when they use the same database on a local filesystem. This is not a multi-host distributed rate limiter or a job scheduler.

## Enable

The default behavior remains the existing in-memory limiter. To enable persistent accounting, set `AI_HUB_QUOTA_DB` to an absolute filename in an existing, private, writable directory owned by the API service account. For example, configure `/var/lib/ainglys/quota/quota.sqlite3` after provisioning its parent with mode 0700. Do not place the database on a network filesystem or expose it through model storage or a public file server.

For the default Compose deployment:

```sh
docker compose -f docker-compose.yml -f compose.persistent-quota.yml config --quiet
docker compose -f docker-compose.yml -f compose.persistent-quota.yml up --build -d
```

Set a strong API key as required by the base Compose file. The overlay mounts a separate named volume at `/app/quota-state`, writable by the existing unprivileged API user. To combine with scoped keys, also include `-f compose.scoped-keys.yml` before the Compose subcommand and configure its registry.

## Semantics

- The existing request and training limit variables apply. Authentication and scope checks precede admission.
- SQLite uses an immediate write transaction to prune expired events, count budgets, and atomically admit a request or reject it with HTTP 429 and Retry-After.
- Scoped identities use stable client IDs; legacy mode uses one separate stable identity. Rotation does not reset persistent budgets while those identities remain unchanged. No raw tokens are stored.
- Up to 33 identities with active records can occupy the store (32 configured scoped clients plus legacy). New identities are rejected when the pool is full; expired events are pruned on admission. At most 10,000 admitted events per identity fit in a rolling window.
- A database failure, lock timeout, invalid path, or detected backward clock movement fails closed with HTTP 503. It never silently falls back to an independent in-memory quota.
- Keep the database volume across container recreation. Deleting it, restoring an older snapshot, or switching to a different file can reset accounting. Avoid `docker compose down -v` when retaining state.
- Use a synchronized host clock. An observed backward clock adjustment blocks admission until time catches up; large forward jumps can expire budgets early.

## Boundaries

This backend coordinates admission across processes on a **single host with one shared local database**. It does not make the shared ML engine or model filesystem multiworker-safe, enforce compute/storage/job-runtime budgets, or provide external IAM, multi-host coordination, audit trails, or high availability. Do not scale API replicas merely because this backend is enabled.

SQLite serializes writers; throughput under production contention and operational recovery have not been benchmarked. A distributed deployment requires an independently validated centralized admission service, identity lifecycle, and model-state isolation.

Tracked by [issue #3](https://github.com/NeuralBlitz/Ainglys/issues/3).
