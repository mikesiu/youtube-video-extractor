"""BM25-based keyword retriever over TranscriptChunk rows.

BM25 implementation notes
--------------------------
Uses the Okapi BM25 formula with default parameters k1=1.5, b=0.75.
No external dependencies — pure stdlib.

Tokeniser
---------
The tokeniser splits on whitespace and non-alphanumeric characters, then
lowercases each token.  This is an **MVP tokeniser** optimised for English
and similar Latin-script languages.

TODO (multilingual): Replace with a proper multilingual tokeniser (e.g.
``sentence-transformers``'s tokeniser, or langdetect + per-language stemmer)
so that CJK, Arabic, and agglutinative languages are handled correctly.  The
current approach will produce poor recall for those scripts because each
"word" may split badly or consist of a single non-alphanumeric run.

Dual-field scoring
------------------
Each chunk stores both ``text`` (original language) and ``translated_text``
(English translation, or NULL).  The retriever scores both fields
independently and keeps the *maximum* score per chunk.  This means an
English query will find chunks whose translated text matches even when the
original audio is in a foreign language.
"""

import math
import re
from collections import Counter

from sqlalchemy.orm import Session

from ...db.models import TranscriptChunk as TranscriptChunkORM
from .types import RetrievalResult

# ---------------------------------------------------------------------------
# BM25 constants
# ---------------------------------------------------------------------------

_BM25_K1: float = 1.5   # term-frequency saturation
_BM25_B: float = 0.75   # length normalisation weight

_TOKENISE_RE = re.compile(r"[^\w]+", re.UNICODE)

# CJK Unicode ranges: Unified Ideographs, Extension A, Compatibility Ideographs,
# Hangul syllables, Hiragana, Katakana.
_CJK_RE = re.compile(
    r"[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff"
    r"\uac00-\ud7af\u3040-\u309f\u30a0-\u30ff]"
)


def _tokenise(text: str) -> list[str]:
    """Multilingual tokeniser supporting CJK + Latin scripts.

    CJK characters (Chinese, Japanese, Korean) are each emitted as individual
    tokens because CJK text has no whitespace between words.  Latin/ASCII runs
    are split on non-word characters and lowercased, as before.

    Example: "N8N係一個Claude" → ["n8n", "係", "一", "個", "claude"]
    """
    tokens: list[str] = []
    # Insert a space before/after every CJK character so the subsequent
    # non-word split produces individual character tokens for CJK while
    # preserving word-level tokens for Latin/ASCII.
    spaced = _CJK_RE.sub(lambda m: f" {m.group()} ", text.lower())
    for token in _TOKENISE_RE.split(spaced):
        if token:
            tokens.append(token)
    return tokens


# ---------------------------------------------------------------------------
# Index
# ---------------------------------------------------------------------------


class _BM25Index:
    """In-memory BM25 index over a list of documents.

    Each document is identified by an integer position in the list passed to
    the constructor.  Callers are responsible for mapping positions back to
    chunk metadata.
    """

    def __init__(self, documents: list[str]) -> None:
        self._n = len(documents)
        tokenised = [_tokenise(d) for d in documents]
        self._doc_len = [len(t) for t in tokenised]
        self._avgdl = sum(self._doc_len) / self._n if self._n else 0.0

        # Inverted index: term → {doc_index: term_freq}
        self._inv: dict[str, dict[int, int]] = {}
        for idx, tokens in enumerate(tokenised):
            for term, freq in Counter(tokens).items():
                self._inv.setdefault(term, {})[idx] = freq

        # Document frequency per term
        self._df: dict[str, int] = {t: len(docs) for t, docs in self._inv.items()}

    def score(self, query_tokens: list[str], doc_idx: int) -> float:
        """BM25 score for query tokens against one document."""
        if self._n == 0:
            return 0.0

        dl = self._doc_len[doc_idx]
        norm = 1 - _BM25_B + _BM25_B * (dl / self._avgdl) if self._avgdl else 1.0
        total = 0.0
        for term in query_tokens:
            if term not in self._inv:
                continue
            tf = self._inv[term].get(doc_idx, 0)
            if tf == 0:
                continue
            df = self._df[term]
            idf = math.log((self._n - df + 0.5) / (df + 0.5) + 1.0)
            tf_norm = (tf * (_BM25_K1 + 1)) / (tf + _BM25_K1 * norm)
            total += idf * tf_norm
        return total

    def search(self, query: str, top_k: int) -> list[tuple[int, float]]:
        """Return ``(doc_idx, score)`` pairs, sorted descending by score."""
        if self._n == 0:
            return []
        tokens = _tokenise(query)
        if not tokens:
            return []

        candidate_idxs: set[int] = set()
        for term in tokens:
            candidate_idxs.update(self._inv.get(term, {}).keys())

        scored = [(idx, self.score(tokens, idx)) for idx in candidate_idxs]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]


# ---------------------------------------------------------------------------
# Public retriever
# ---------------------------------------------------------------------------


class KeywordRetriever:
    """Retrieves chunks from a single transcript using BM25.

    Usage::

        retriever = KeywordRetriever(db, transcript_id="...")
        results = retriever.search("some query", top_k=10)
    """

    def __init__(self, db: Session, transcript_id: str) -> None:
        self._transcript_id = transcript_id
        self._chunks = self._load_chunks(db, transcript_id)
        self._orig_index, self._trans_index = self._build_indexes()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def search(self, query: str, top_k: int = 10) -> list[RetrievalResult]:
        """Return up to ``top_k`` chunks most relevant to ``query``.

        Both ``text`` (original language) and ``translated_text`` are scored.
        The maximum of the two scores is used per chunk so that English queries
        surface foreign-language audio via its English translation.
        """
        orig_hits = dict(self._orig_index.search(query, top_k=len(self._chunks)))
        trans_hits = dict(self._trans_index.search(query, top_k=len(self._chunks)))

        # Merge: keep the higher score per chunk index
        all_idxs = set(orig_hits) | set(trans_hits)
        scored: list[tuple[int, float]] = []
        for idx in all_idxs:
            score = max(orig_hits.get(idx, 0.0), trans_hits.get(idx, 0.0))
            scored.append((idx, score))

        scored.sort(key=lambda x: x[1], reverse=True)

        results: list[RetrievalResult] = []
        for idx, score in scored[:top_k]:
            chunk = self._chunks[idx]
            results.append(
                RetrievalResult(
                    chunk_db_id=chunk.id,
                    chunk_logical_id=chunk.chunk_id,
                    transcript_id=chunk.transcript_id,
                    start_seconds=chunk.start_seconds,
                    end_seconds=chunk.end_seconds,
                    text=chunk.text,
                    translated_text=chunk.translated_text,
                    score=score,
                    method="keyword",
                )
            )
        return results

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _load_chunks(
        db: Session, transcript_id: str
    ) -> list[TranscriptChunkORM]:
        return (
            db.query(TranscriptChunkORM)
            .filter(TranscriptChunkORM.transcript_id == transcript_id)
            .order_by(TranscriptChunkORM.start_seconds)
            .all()
        )

    def _build_indexes(self) -> tuple[_BM25Index, _BM25Index]:
        orig_docs = [c.text or "" for c in self._chunks]
        trans_docs = [c.translated_text or "" for c in self._chunks]
        return _BM25Index(orig_docs), _BM25Index(trans_docs)
