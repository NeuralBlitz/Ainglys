"""Structured, credential-free authorization decision logging."""
import logging

logger = logging.getLogger("ai_hub.authorization")


def record_decision(decision: str, reason: str, *, client_id: str | None = None,
                    scope: str | None = None) -> None:
    # Never include headers, credential digests, request bodies, or raw URLs.
    logger.info("authorization_decision", extra={
        "auth_decision": decision,
        "auth_reason": reason,
        "auth_client_id": client_id,
        "auth_scope": scope,
    })
