"""Fail-closed API-key authentication and model identifier validation."""
import os
import re

from fastapi import HTTPException, Request, Security

from .auth_audit import record_decision
from .request_quota import request_quota, principal_request_quotas
from .persistent_quota import PersistentRequestQuota, QuotaStoreError
from .api_principals import authenticate, required_scope, IdentityConfigError
from fastapi.security import APIKeyHeader

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
_MODEL_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}\Z")


def require_api_key(
    request: Request, provided: str | None = Security(_api_key_header)
) -> None:
    """Authenticate, authorize route scope, then consume a quota slot for the authenticated identity."""
    if len(request.headers.getlist("X-API-Key")) > 1:
        raise HTTPException(status_code=401, detail="Invalid API key",
                            headers={"WWW-Authenticate": "APIKey"})
    try:
        principal = authenticate(provided)
    except IdentityConfigError:
        record_decision("error", "identity_configuration")
        raise HTTPException(
            status_code=503, detail="API identity configuration is invalid"
        )

    if principal is None:
        record_decision("denied", "invalid_credential")
        raise HTTPException(
            status_code=401,
            detail="Invalid API key",
            headers={"WWW-Authenticate": "APIKey"},
        )

    path = request.url.path
    if principal.legacy and (path == "/jobs" or path.startswith("/jobs/")):
        record_decision("denied", "scoped_credentials_required", client_id=principal.client_id)
        raise HTTPException(status_code=403, detail="Scoped credentials required for job management")

    required = required_scope(request.method, path)
    if required is None or required not in principal.scopes:
        record_decision("denied", "insufficient_scope", client_id=principal.client_id, scope=required)
        raise HTTPException(status_code=403, detail="Insufficient API permissions")

    try:
        request_limit = int(os.environ.get("AI_HUB_REQUESTS_PER_MINUTE", "600"))
        training_limit = int(os.environ.get("AI_HUB_TRAININGS_PER_MINUTE", "60"))
        if not (1 <= training_limit <= request_limit <= 10000):
            raise ValueError("quota settings out of range")
    except ValueError:
        record_decision("error", "quota_configuration", client_id=principal.client_id, scope=required)
        raise HTTPException(status_code=503, detail="API quota configuration is invalid")

    training = required == "train" and path in {"/train", "/train/supervised", "/jobs"}
    quota_db = os.environ.get("AI_HUB_QUOTA_DB")
    if quota_db is not None:
        # Namespace legacy and scoped identities; never persist a raw token.
        identity = "legacy" if principal.legacy else "scoped:" + principal.client_id
        try:
            wait = PersistentRequestQuota(quota_db).check(
                identity, training=training,
                request_limit=request_limit, training_limit=training_limit,
            )
        except QuotaStoreError:
            record_decision("error", "quota_store", client_id=principal.client_id, scope=required)
            raise HTTPException(
                status_code=503, detail="API quota store is unavailable"
            )
    elif principal.legacy:
        # Preserve the existing single-key quota behavior for deployments
        # without AI_HUB_API_KEYS_JSON.
        wait = request_quota.check(
            provided, training=training,
            request_limit=request_limit, training_limit=training_limit,
        )
    else:
        wait = principal_request_quotas.check(
            principal.client_id, training=training,
            request_limit=request_limit, training_limit=training_limit,
        )
    if wait is not None:
        record_decision("denied", "quota_exceeded", client_id=principal.client_id, scope=required)
        raise HTTPException(
            status_code=429,
            detail="API request quota exceeded",
            headers={"Retry-After": str(wait)},
        )
    # Record only the public client identifier, never the raw API token.
    request.state.api_client_id = principal.client_id
    record_decision("allowed", "admitted", client_id=principal.client_id, scope=required)


def validate_model_name(name: str) -> str:
    """Reject path separators, traversal components and ambiguous model names."""
    if not _MODEL_NAME.fullmatch(name):
        raise HTTPException(
            status_code=422,
            detail="Model name must be 1-64 ASCII letters, numbers, '-' or '_', "
                   "starting with a letter or number",
        )
    return name
