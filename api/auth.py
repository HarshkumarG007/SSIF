"""
auth.py — API Key Security & Environment Policy for SSIF REST Microservice
Student Success Intelligence Framework (SSIF)

Implements constant-time X-API-Key validation for /v1/* inference endpoints,
fail-closed behavior when SSIF_ENV=production lacks configured keys,
and strict CORS origin resolution (prohibiting wildcard "*").
"""
from __future__ import annotations

import hmac
import os

from fastapi import HTTPException, Request, Security, status
from fastapi.security import APIKeyHeader

from src.logger import get_module_logger

logger = get_module_logger("api.auth")

DEFAULT_ALLOWED_ORIGINS = [
    "http://localhost:8501",        # Local Streamlit Observatory
    "https://observatory.ssif.edu", # Production Observatory
]

api_key_header = APIKeyHeader(
    name="X-API-Key",
    auto_error=False,
    description="Institutional API key required when SSIF_API_KEY(S) or SSIF_ENV=production is enabled.",
)

_DEV_WARNING_LOGGED = False


def get_configured_api_keys() -> list[str]:
    """Load configured API keys from SSIF_API_KEYS and SSIF_API_KEY env vars."""
    raw_multi = os.getenv("SSIF_API_KEYS", "")
    raw_single = os.getenv("SSIF_API_KEY", "")
    keys = [k.strip() for k in raw_multi.split(",") if k.strip()]
    if raw_single.strip():
        keys.append(raw_single.strip())
    return keys


def get_auth_mode() -> str:
    """Return human-readable authentication state."""
    env = os.getenv("SSIF_ENV", "development").strip().lower()
    keys = get_configured_api_keys()
    if keys:
        return "api-key-enforced"
    if env == "production":
        return "production-unconfigured-fail-closed"
    return "development-open"


def get_allowed_origins() -> list[str]:
    """Resolve explicit CORS origins from environment while rejecting insecure '*' wildcards."""
    raw = os.getenv("SSIF_ALLOWED_ORIGINS", "")
    if not raw.strip():
        return list(DEFAULT_ALLOWED_ORIGINS)
    parsed = [o.strip() for o in raw.split(",") if o.strip() and o.strip() != "*"]
    return parsed or list(DEFAULT_ALLOWED_ORIGINS)


async def verify_api_key(
    request: Request,
    provided_key: str | None = Security(api_key_header),
) -> str:
    """
    FastAPI dependency enforcing X-API-Key validation on protected routes.
    - When SSIF_API_KEY(S) is set: requires constant-time match (401 missing / 403 invalid).
    - When SSIF_ENV=production without keys: fails closed with 503.
    - Otherwise in local development mode: allows request while tagging X-Auth-Mode header.
    """
    global _DEV_WARNING_LOGGED
    env = os.getenv("SSIF_ENV", "development").strip().lower()
    allowed_keys = get_configured_api_keys()

    if allowed_keys:
        if not provided_key:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Missing X-API-Key authentication header.",
                headers={"WWW-Authenticate": "ApiKey"},
            )
        if not any(hmac.compare_digest(provided_key, expected) for expected in allowed_keys):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Invalid API key supplied.",
            )
        request.state.auth_mode = "api-key-enforced"
        return "api-key-enforced"

    if env == "production":
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Server authentication misconfigured: SSIF_API_KEY must be set in production mode.",
        )

    if not _DEV_WARNING_LOGGED:
        logger.warning(
            "[API Security] Running in unauthenticated development mode (set SSIF_API_KEY or SSIF_ENV=production for strict enforcement)."
        )
        _DEV_WARNING_LOGGED = True
    request.state.auth_mode = "development-open"
    return "development-open"
