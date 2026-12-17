from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .api import (
    routes_health,
    routes_knowledge,
    routes_models,
    routes_qa,
    routes_summarize,
    routes_transcripts,
    routes_user_credentials,
)
from .config import get_settings
from .core.exceptions import AppError, app_error_handler
from .core.logging import configure_logging
from .db.session import init_db


def _cors_allow_origins() -> list[str]:
    raw = (get_settings().cors_allow_origins or "").strip()
    if not raw:
        return ["http://localhost:3000", "http://127.0.0.1:3000"]
    return [o.strip() for o in raw.split(",") if o.strip()]


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    configure_logging()
    init_db()
    yield


app = FastAPI(
    title="YouTube Video Extractor",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_allow_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.add_exception_handler(AppError, app_error_handler)

app.include_router(routes_health.router, prefix="/api")
app.include_router(routes_models.router, prefix="/api")
app.include_router(routes_transcripts.router, prefix="/api")
app.include_router(routes_user_credentials.router, prefix="/api")
app.include_router(routes_summarize.router, prefix="/api")
app.include_router(routes_knowledge.router, prefix="/api")
app.include_router(routes_qa.router, prefix="/api")
