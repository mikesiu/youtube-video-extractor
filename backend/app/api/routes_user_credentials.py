"""Optional GET/PUT for syncing the frontend credentials JSON blob to disk."""

from __future__ import annotations

import json
import logging
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from ..config import get_settings
from ..services.user_credentials.storage import (
    UserCredentialsNotConfiguredError,
    read_credentials_blob,
    write_credentials_blob,
)

logger = logging.getLogger(__name__)

router = APIRouter()


class UserCredentialsPutBody(BaseModel):
    """Same shape as the browser local vault JSON."""

    version: int = Field(..., ge=1)
    profiles: list[dict[str, Any]] = Field(default_factory=list)
    defaultOpenAiProfileId: str | None = None


@router.get("/user-credentials")
def get_user_credentials() -> dict[str, Any]:
    try:
        return read_credentials_blob(get_settings())
    except UserCredentialsNotConfiguredError:
        raise HTTPException(
            status_code=503,
            detail="user_credentials_sync_disabled",
        ) from None
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        logger.warning("user_credentials_read_failed err=%s", exc)
        raise HTTPException(status_code=500, detail="credentials_read_failed") from exc


@router.put("/user-credentials")
def put_user_credentials(body: UserCredentialsPutBody) -> dict[str, str]:
    try:
        write_credentials_blob(
            get_settings(),
            {
                "version": body.version,
                "profiles": body.profiles,
                "defaultOpenAiProfileId": body.defaultOpenAiProfileId,
            },
        )
    except UserCredentialsNotConfiguredError:
        raise HTTPException(
            status_code=503,
            detail="user_credentials_sync_disabled",
        ) from None
    except (OSError, ValueError) as exc:
        logger.warning("user_credentials_write_failed err=%s", exc)
        raise HTTPException(status_code=500, detail="credentials_write_failed") from exc
    return {"status": "ok"}
