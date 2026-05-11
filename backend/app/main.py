from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .api import (
    routes_health,
    routes_models,
    routes_qa,
    routes_summarize,
    routes_transcripts,
    routes_user_credentials,
)
from .core.exceptions import AppError, app_error_handler
from .core.logging import configure_logging
from .db.session import init_db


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
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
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
app.include_router(routes_qa.router, prefix="/api")
