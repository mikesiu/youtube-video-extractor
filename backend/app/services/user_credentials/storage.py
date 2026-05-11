"""Resolve and read/write the optional user credentials JSON file."""

from __future__ import annotations

import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Any

from ...config import Settings

logger = logging.getLogger(__name__)


class UserCredentialsNotConfiguredError(Exception):
    pass


def credentials_json_path(settings: Settings) -> Path | None:
    name = (settings.user_credentials_filename or "").strip()
    if not name:
        return None
    if name != Path(name).name or ".." in name or "/" in name or "\\" in name:
        raise ValueError("user_credentials_filename must be a plain basename")
    base = Path(settings.audio_cache_dir).expanduser().resolve()
    base.mkdir(parents=True, exist_ok=True)
    return base / name


def read_credentials_blob(settings: Settings) -> dict[str, Any]:
    path = credentials_json_path(settings)
    if path is None:
        raise UserCredentialsNotConfiguredError()
    if not path.is_file():
        return {"version": 1, "profiles": [], "defaultOpenAiProfileId": None}
    raw = path.read_text(encoding="utf-8")
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("credentials file must be a JSON object")
    return data


def write_credentials_blob(settings: Settings, data: dict[str, Any]) -> None:
    path = credentials_json_path(settings)
    if path is None:
        raise UserCredentialsNotConfiguredError()
    text = json.dumps(data, indent=2)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".cred_", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    logger.info("user_credentials_written path=%s", path.name)
