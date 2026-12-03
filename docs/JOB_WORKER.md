# Trusted job-worker primitive (experimental)

`ai_hub.job_worker.run_claim` accepts a genuine synthetic-training claim obtained by a trusted dispatcher. It validates the supported operation, renews the ledger lease, starts one fixed Python child with an allowlisted environment and private temporary working directory, polls cancellation/state and applies a monotonic wall-time deadline. It kills and reaps the immediate child before recording cancellation or timeout. The child validates the same bounded training parameters as the API, runs a CPU-only synthetic training task with a fixed seed, and succeeds only with finite loss.

This is not a worker daemon, scheduler, security sandbox, hard memory/CPU quota, or result publisher. It does not write trained artifacts, preserve results, accept arbitrary commands, or start automatically. The temporary directory is not filesystem isolation. The fixed child is trusted code; no claim is made about descendant-process containment. A killed parent or host crash still needs external supervision and lease-based recovery. No automatic replay occurs. Install the project in a trusted interpreter environment; the child does not inherit PYTHONPATH or service credentials.

Use only in development tests until worker supervision, OS resource controls, model publication fencing, audit logs and result retrieval have been implemented and verified.
