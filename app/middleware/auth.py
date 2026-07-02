"""Optional API key authentication middleware."""

from __future__ import annotations

import logging

from fastapi import HTTPException, Request, Security
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.config import settings

logger = logging.getLogger(__name__)

# Use auto_error=False so the dependency doesn't fail when no header is sent
_bearer_scheme = HTTPBearer(auto_error=False)


async def verify_api_key(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Security(_bearer_scheme),
) -> None:
    """Verify the Bearer token if API_KEY is configured.

    If API_KEY is empty, all requests are allowed (open mode).
    If API_KEY is set, the Authorization header must match.
    """
    # No key configured → open access
    if not settings.api_key:
        return

    if credentials is None or credentials.credentials != settings.api_key:
        logger.warning(
            "Unauthorized request from %s to %s",
            request.client.host if request.client else "unknown",
            request.url.path,
        )
        raise HTTPException(
            status_code=401,
            detail={
                "error": {
                    "message": "Invalid or missing API key.",
                    "type": "authentication_error",
                    "code": "invalid_api_key",
                }
            },
        )
