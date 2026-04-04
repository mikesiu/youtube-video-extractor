"""Shared types for the retrieval layer."""

from dataclasses import dataclass


@dataclass
class RetrievalResult:
    """A single chunk returned by a retrieval method.

    ``method`` records which retrieval path produced this result so callers
    can log or inspect provenance.  After reranking it is set to
    "reranked".
    """

    chunk_db_id: str          # transcript_chunks.id UUID PK
    chunk_logical_id: str     # e.g. "chunk_00000"
    transcript_id: str
    start_seconds: float
    end_seconds: float
    text: str
    translated_text: str | None
    score: float
    method: str               # "keyword" | "embedding" | "reranked"
