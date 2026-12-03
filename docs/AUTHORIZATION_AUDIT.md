# Authorization decision events

The ai_hub.authorization logger emits INFO records with auth_decision, auth_reason, auth_client_id and auth_scope fields. Decisions describe admission, not successful handler completion. Configure a structured logging formatter and bounded retention in the deployment. Invalid credentials omit client ID; events do not include raw URLs, tokens, digests or bodies. Client IDs are operational identifiers and should be access-controlled. This is not a durable tamper-evident audit log, log sink, alerting system or anonymous-request flood protection.
