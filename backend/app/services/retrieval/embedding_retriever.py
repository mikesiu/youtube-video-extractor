"""Embedding-based retriever using sentence-transformers (optional dependency).

``sentence-transformers`` is NOT listed in requirements.txt.  If it is not
installed this module degrades gracefully: ``EmbeddingRetriever`` can still be
imported and instantiated, but ``search()`` will raise ``RuntimeError``.

Embedding storage
-----------------
Vectors are persisted in ``TranscriptChunk.embedding_vector`` as a
JSON-serialised list of floats (e.g. ``"[0.12, -0.34, ...]"``).
Chunks with a NULL or malformed ``embedding_vector`` are **skipped with a
logged warning** — they are never silently ignored and never cause a crash.
"""

import json
import logging
import warnings
from typing import TYPE_CHECKING

from sqlalchemy.orm import Session

from ...db.models import TranscriptChunk as TranscriptChunkORM
from .types import RetrievalResult

if TYPE_CHECKING:
    # Import only for type-checking; not available at runtime without the package.
    from sentence_transformers import SentenceTransformer  # type: ignore[import-untyped]

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Optional dependency guard
# ---------------------------------------------------------------------------

try:
    from sentence_transformers import SentenceTransformer as _SentenceTransformer  # type: ignore[import-untyped]

    _SENTENCE_TRANSFORMERS_AVAILABLE = True
except ModuleNotFoundError:
    _SENTENCE_TRANSFORMERS_AVAILABLE = False
    _SentenceTransformer = None  # type: ignore[assignment,misc]


# ---------------------------------------------------------------------------
# Public retriever
# ---------------------------------------------------------------------------


class EmbeddingRetriever:
    """Cosine-similarity retrieval over pre-computed chunk embeddings.

    The model is loaded lazily — the first call to ``search()`` triggers
    ``_ensure_model_loaded()``.  Model loading is NOT done in ``__init__``
    so that instantiation remains cheap and testable.

    Args:
        db: SQLAlchemy session.
        transcript_id: Scope retrieval to this transcript's chunks.
        model_name: sentence-transformers model identifier.
    """

    def __init__(
        self,
        db: Session,
        transcript_id: str,
        model_name: str = "all-MiniLM-L6-v2",
    ) -> None:
        self._db = db
        self._transcript_id = transcript_id
        self._model_name = model_name
        self._model: "SentenceTransformer | None" = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def search(self, query: str, top_k: int = 10) -> list[RetrievalResult]:
        """Return up to ``top_k`` chunks ranked by cosine similarity.

        Raises:
            RuntimeError: If sentence-transformers is not installed.
        """
        if not _SENTENCE_TRANSFORMERS_AVAILABLE:
            raise RuntimeError(
                "sentence-transformers is not installed. "
                "Install it with: pip install sentence-transformers"
            )

        self._ensure_model_loaded()
        assert self._model is not None  # for type-checker

        chunks = self._load_chunks_with_embeddings()
        if not chunks:
            return []

        import numpy as np  # noqa: PLC0415 — sentence-transformers implies numpy

        query_vec = self._model.encode(query, normalize_embeddings=True)

        scored: list[tuple[TranscriptChunkORM, float]] = []
        for chunk, vec in chunks:
            sim = float(np.dot(query_vec, vec))
            scored.append((chunk, sim))

        scored.sort(key=lambda x: x[1], reverse=True)

        return [
            RetrievalResult(
                chunk_db_id=chunk.id,
                chunk_logical_id=chunk.chunk_id,
                transcript_id=chunk.transcript_id,
                start_seconds=chunk.start_seconds,
                end_seconds=chunk.end_seconds,
                text=chunk.text,
                translated_text=chunk.translated_text,
                score=score,
                method="embedding",
            )
            for chunk, score in scored[:top_k]
        ]

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _ensure_model_loaded(self) -> None:
        if self._model is None:
            self._model = _SentenceTransformer(self._model_name)

    def _load_chunks_with_embeddings(
        self,
    ) -> list[tuple[TranscriptChunkORM, list[float]]]:
        """Load chunks and parse their embedding vectors.

        Chunks with NULL or malformed ``embedding_vector`` JSON are skipped
        with a WARNING log — not silently ignored, not raised as exceptions.
        """
        import numpy as np  # noqa: PLC0415

        rows: list[TranscriptChunkORM] = (
            self._db.query(TranscriptChunkORM)
            .filter(TranscriptChunkORM.transcript_id == self._transcript_id)
            .filter(TranscriptChunkORM.embedding_vector.isnot(None))
            .order_by(TranscriptChunkORM.start_seconds)
            .all()
        )

        valid: list[tuple[TranscriptChunkORM, list[float]]] = []
        for chunk in rows:
            vec = _parse_embedding(chunk.id, chunk.embedding_vector)
            if vec is not None:
                valid.append((chunk, np.array(vec, dtype=np.float32)))
        return valid


# ---------------------------------------------------------------------------
# Module-level helper
# ---------------------------------------------------------------------------


def _parse_embedding(chunk_db_id: str, raw: str | None) -> list[float] | None:
    """Deserialise a JSON embedding vector.

    Returns the parsed list on success, or ``None`` after logging a warning
    when the value is NULL or not valid JSON / not a list of numbers.
    """
    if raw is None:
        # NULL is expected for chunks not yet embedded — no warning needed.
        return None

    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, ValueError) as exc:
        logger.warning(
            "chunk %s has malformed embedding_vector JSON (skipped): %s",
            chunk_db_id,
            exc,
        )
        return None

    if not isinstance(parsed, list) or not parsed:
        logger.warning(
            "chunk %s embedding_vector is not a non-empty list (skipped): %r",
            chunk_db_id,
            type(parsed).__name__,
        )
        return None

    if not all(isinstance(v, (int, float)) for v in parsed):
        logger.warning(
            "chunk %s embedding_vector contains non-numeric values (skipped)",
            chunk_db_id,
        )
        return None

    return [float(v) for v in parsed]
