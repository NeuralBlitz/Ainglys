# Scoped job management API (experimental, opt-in)

This API persists bounded synthetic-training job specifications and exposes owner-scoped lifecycle management. The API itself does not execute jobs or start a worker. A trusted local operator can explicitly dispatch one job and retrieve validated result metadata; no trained-model artifacts are published. The synchronous training endpoints remain independent. Do not enable it for production until worker isolation and publication fencing are validated.

## Configuration

Configure a scoped API-key registry (see [SCOPED_API_KEYS.md](SCOPED_API_KEYS.md)). Set `AI_HUB_JOB_DB` to an absolute SQLite filename in an existing private directory owned by the service account (directory mode 0700 on POSIX). Keep it separate from model storage and the quota database. A trusted local filesystem is required.

Without this variable, authenticated and authorized job operations return 503. Invalid or unavailable storage also returns 503. The legacy shared-key mode is denied access to these routes (403), even when the job database is configured. The default Compose deployment does not enable job admission. The optional overlay configures a dedicated named volume and requires scoped credentials. Set the base API key and scoped registry securely, then use:

```sh
docker compose -f docker-compose.yml -f compose.jobs.yml config --quiet
docker compose -f docker-compose.yml -f compose.jobs.yml up --build -d
```

Keep the named job volume across container recreation. This overlay does not start a worker.

## Routes

| Method | Endpoint | Required scope |
| --- | --- | --- |
| POST | /jobs | train |
| GET | /jobs | read |
| GET | /jobs/{job_id} | read |
| GET | /jobs/{job_id}/result | read |
| POST | /jobs/{job_id}/cancel | train |

The authenticated client ID determines ownership. The HTTP layer hashes a domain-separated client ID to a stable ledger owner identifier. Do not reuse this reserved owner namespace for other internal jobs. The body cannot set its owner, operation kind, or worker identity. Reads and cancellation of another owner's valid job ID return 404; response views never expose specifications, claim tokens, or internal owner identifiers.

## Submission and retry

```sh
curl --fail-with-body -X POST http://127.0.0.1:8000/jobs \
  -H "X-API-Key: $AI_HUB_API_KEY" \
  -H 'Idempotency-Key: train-001' \
  -H 'Content-Type: application/json' \
  -d '{"input_dim":128,"hidden_dim":256,"output_dim":10,"epochs":2,"learning_rate":0.001}'
```

Use only a scoped token with train permission. Requests accept the existing bounded synthetic training parameters; unknown fields are rejected. The required idempotency key uses 1–64 ASCII letters, digits, hyphens or underscores (first character alphanumeric). A new submission or an identical retry returns HTTP 200 and the current job view: `id`, `state`, `cancel_requested`. A different payload under the same key returns 409. New submissions that exceed ledger capacity return 429. All submission attempts, including retries, consume the normal authenticated request and training rate budgets before ledger admission; cancellation consumes the general budget only.

List results are ordered by creation time and ID descending, with `limit` 1–100 (default 50) and `offset` 0–4096 (default 0). Offset pages are not a snapshot across concurrent mutations. Job IDs are 32 lowercase hexadecimal characters.

Cancelling a queued job marks it cancelled. Cancelling a running job requests cooperative cancellation; this does not prove execution stopped. Repeated cancellation of an already cancelled job is accepted; succeeded or failed jobs return 409. See [JOB_LEDGER.md](JOB_LEDGER.md) for lease and retention semantics. A pruned record no longer deduplicates later retries.

## Explicit execution and result retrieval

In a trusted installed environment with the same private local job database configured, run:

```sh
python -m ai_hub.job_dispatch --timeout 90
```

The command claims at most one eligible job. "completed" means that a terminal ledger transition committed, not necessarily training success. "idle" means no eligible claim; "lost-claim" means no terminal update was accepted. No daemon or automatic retry is provided.

For a successful job, GET /jobs/{job_id}/result returns its ID and validated final_loss and epochs metadata. Missing, unpublished and foreign results return 404. The CLI command ai-hub jobs result JOB_ID retrieves the same metadata. The fixed CPU subprocess is trusted code, not a security sandbox.

## Remaining integration gates

OS-level execution isolation, supervised worker lifecycle, hard CPU and memory reservations, trained-artifact publication fencing, external ingress limits and operational recovery remain outstanding. Existing synchronous training routes continue to operate independently. No multi-host execution or exactly-once guarantee is provided.
