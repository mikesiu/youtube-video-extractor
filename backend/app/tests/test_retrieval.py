"""Tests for the retrieval layer.

Coverage:
- BM25 tokeniser (_tokenise)
- _BM25Index scoring and search
- KeywordRetriever.search (via in-memory DB session stub)
- _parse_embedding (types, NULL, malformed JSON, non-list, non-numeric)
- EmbeddingRetriever.search raises RuntimeError when sentence-transformers absent
- reciprocal_rank_fusion (basic, deduplication, metadata from strongest source)
"""

import json
import logging
from unittest.mock import MagicMock, patch

import pytest

from app.services.retrieval.embedding_retriever import (
    EmbeddingRetriever,
    _parse_embedding,
)
from app.services.retrieval.keyword_retriever import (
    KeywordRetriever,
    _BM25Index,
    _tokenise,
)
from app.services.retrieval.reranker import reciprocal_rank_fusion
from app.services.retrieval.types import RetrievalResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_result(
    chunk_db_id: str,
    score: float,
    method: str = "keyword",
    text: str = "some text",
    translated_text: str | None = None,
    start_seconds: float = 0.0,
    end_seconds: float = 10.0,
    chunk_logical_id: str | None = None,
) -> RetrievalResult:
    return RetrievalResult(
        chunk_db_id=chunk_db_id,
        chunk_logical_id=chunk_logical_id or f"chunk_{chunk_db_id}",
        transcript_id="tx-1",
        start_seconds=start_seconds,
        end_seconds=end_seconds,
        text=text,
        translated_text=translated_text,
        score=score,
        method=method,
    )


def _make_db_chunk(
    id: str,
    chunk_id: str,
    transcript_id: str,
    start: float,
    end: float,
    text: str,
    translated_text: str | None = None,
    embedding_vector: str | None = None,
) -> MagicMock:
    chunk = MagicMock()
    chunk.id = id
    chunk.chunk_id = chunk_id
    chunk.transcript_id = transcript_id
    chunk.start_seconds = start
    chunk.end_seconds = end
    chunk.text = text
    chunk.translated_text = translated_text
    chunk.embedding_vector = embedding_vector
    return chunk


# ---------------------------------------------------------------------------
# _tokenise
# ---------------------------------------------------------------------------


class TestTokenise:
    def test_lowercases(self) -> None:
        assert _tokenise("Hello World") == ["hello", "world"]

    def test_splits_on_punctuation(self) -> None:
        tokens = _tokenise("one,two;three")
        assert tokens == ["one", "two", "three"]

    def test_strips_empty_tokens(self) -> None:
        tokens = _tokenise("  spaced   out  ")
        assert tokens == ["spaced", "out"]

    def test_empty_string(self) -> None:
        assert _tokenise("") == []

    def test_unicode_word(self) -> None:
        # Non-ASCII alpha characters are kept as word chars by \w (Unicode)
        tokens = _tokenise("über café")
        assert "über" in tokens
        assert "café" in tokens


# ---------------------------------------------------------------------------
# _BM25Index
# ---------------------------------------------------------------------------


class TestBM25Index:
    def test_empty_corpus_returns_no_results(self) -> None:
        idx = _BM25Index([])
        assert idx.search("query", top_k=5) == []

    def test_single_doc_exact_match(self) -> None:
        idx = _BM25Index(["the quick brown fox"])
        hits = idx.search("fox", top_k=1)
        assert len(hits) == 1
        assert hits[0][0] == 0
        assert hits[0][1] > 0

    def test_no_matching_term_returns_empty(self) -> None:
        idx = _BM25Index(["the quick brown fox"])
        hits = idx.search("elephant", top_k=5)
        assert hits == []

    def test_empty_query_returns_empty(self) -> None:
        idx = _BM25Index(["the quick brown fox"])
        assert idx.search("", top_k=5) == []

    def test_ranking_order(self) -> None:
        # doc0 has the query term once, doc1 has it three times in a short doc
        docs = ["machine learning is great", "learning learning learning"]
        idx = _BM25Index(docs)
        hits = idx.search("learning", top_k=2)
        # The document with more occurrences should rank first
        assert hits[0][0] == 1

    def test_top_k_limits_results(self) -> None:
        docs = [f"document about topic {i}" for i in range(20)]
        idx = _BM25Index(docs)
        hits = idx.search("document topic", top_k=5)
        assert len(hits) <= 5

    def test_idf_penalises_common_terms(self) -> None:
        # "the" appears in every doc — term with lower df should score higher
        docs = ["the cat sat", "the dog ran", "unique_term here"]
        idx = _BM25Index(docs)
        hits_common = idx.search("the", top_k=3)
        hits_unique = idx.search("unique_term", top_k=3)
        # unique_term should produce a higher score than "the"
        if hits_common and hits_unique:
            assert hits_unique[0][1] > hits_common[0][1]


# ---------------------------------------------------------------------------
# KeywordRetriever
# ---------------------------------------------------------------------------


class TestKeywordRetriever:
    def _make_retriever(self, chunks: list[MagicMock]) -> KeywordRetriever:
        """Build a KeywordRetriever with a mock DB session."""
        db = MagicMock()
        query_mock = db.query.return_value
        query_mock.filter.return_value = query_mock
        query_mock.order_by.return_value = query_mock
        query_mock.all.return_value = chunks

        with patch.object(KeywordRetriever, "_load_chunks", return_value=chunks):
            retriever = KeywordRetriever.__new__(KeywordRetriever)
            retriever._transcript_id = "tx-1"
            retriever._chunks = chunks
            retriever._orig_index, retriever._trans_index = retriever._build_indexes()
        return retriever

    def test_returns_results_sorted_by_score(self) -> None:
        chunks = [
            _make_db_chunk("c1", "chunk_00000", "tx-1", 0, 10, "machine learning AI"),
            _make_db_chunk("c2", "chunk_00001", "tx-1", 10, 20, "cooking recipes food"),
        ]
        retriever = self._make_retriever(chunks)
        results = retriever.search("machine learning", top_k=5)
        assert results[0].chunk_db_id == "c1"
        assert results[0].method == "keyword"

    def test_max_of_orig_and_translated_used(self) -> None:
        # original is irrelevant; translated_text matches the query
        chunks = [
            _make_db_chunk(
                "c1", "chunk_00000", "tx-1", 0, 10,
                text="irrelevant German words",
                translated_text="machine learning in English",
            ),
            _make_db_chunk("c2", "chunk_00001", "tx-1", 10, 20, "cooking recipes"),
        ]
        retriever = self._make_retriever(chunks)
        results = retriever.search("machine learning", top_k=5)
        assert results[0].chunk_db_id == "c1"

    def test_empty_corpus_returns_empty_list(self) -> None:
        retriever = self._make_retriever([])
        assert retriever.search("anything", top_k=5) == []

    def test_no_match_returns_empty_list(self) -> None:
        chunks = [
            _make_db_chunk("c1", "chunk_00000", "tx-1", 0, 10, "hello world"),
        ]
        retriever = self._make_retriever(chunks)
        results = retriever.search("xyzxyzxyz", top_k=5)
        assert results == []

    def test_top_k_respected(self) -> None:
        chunks = [
            _make_db_chunk(f"c{i}", f"chunk_{i:05d}", "tx-1", i * 10, i * 10 + 10,
                           f"topic relevant information {i}")
            for i in range(10)
        ]
        retriever = self._make_retriever(chunks)
        results = retriever.search("topic relevant", top_k=3)
        assert len(results) <= 3

    def test_result_fields_populated(self) -> None:
        chunk = _make_db_chunk(
            "c1", "chunk_00000", "tx-1", 5.0, 15.0, "hello world"
        )
        retriever = self._make_retriever([chunk])
        results = retriever.search("hello", top_k=5)
        assert len(results) == 1
        r = results[0]
        assert r.chunk_db_id == "c1"
        assert r.chunk_logical_id == "chunk_00000"
        assert r.transcript_id == "tx-1"
        assert r.start_seconds == 5.0
        assert r.end_seconds == 15.0
        assert r.text == "hello world"
        assert r.method == "keyword"
        assert r.score > 0.0


# ---------------------------------------------------------------------------
# _parse_embedding
# ---------------------------------------------------------------------------


class TestParseEmbedding:
    def test_none_returns_none_silently(self, caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level(logging.WARNING):
            result = _parse_embedding("chunk-1", None)
        assert result is None
        assert "chunk-1" not in caplog.text  # NULL is expected, no warning

    def test_valid_json_list(self) -> None:
        raw = json.dumps([0.1, 0.2, 0.3])
        result = _parse_embedding("chunk-1", raw)
        assert result == pytest.approx([0.1, 0.2, 0.3])

    def test_malformed_json_logs_warning_and_returns_none(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING):
            result = _parse_embedding("chunk-bad", "not valid json {{")
        assert result is None
        assert "chunk-bad" in caplog.text
        assert "malformed" in caplog.text

    def test_non_list_json_logs_warning(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        raw = json.dumps({"key": "value"})
        with caplog.at_level(logging.WARNING):
            result = _parse_embedding("chunk-dict", raw)
        assert result is None
        assert "chunk-dict" in caplog.text

    def test_empty_list_logs_warning(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        raw = json.dumps([])
        with caplog.at_level(logging.WARNING):
            result = _parse_embedding("chunk-empty", raw)
        assert result is None
        assert "chunk-empty" in caplog.text

    def test_non_numeric_values_logs_warning(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        raw = json.dumps([0.1, "bad", 0.3])
        with caplog.at_level(logging.WARNING):
            result = _parse_embedding("chunk-str", raw)
        assert result is None
        assert "chunk-str" in caplog.text

    def test_integer_values_accepted(self) -> None:
        raw = json.dumps([1, 2, 3])
        result = _parse_embedding("chunk-int", raw)
        assert result == pytest.approx([1.0, 2.0, 3.0])


# ---------------------------------------------------------------------------
# EmbeddingRetriever — availability guard
# ---------------------------------------------------------------------------


class TestEmbeddingRetrieverUnavailable:
    def test_raises_runtime_error_when_not_installed(self) -> None:
        with patch(
            "app.services.retrieval.embedding_retriever._SENTENCE_TRANSFORMERS_AVAILABLE",
            False,
        ):
            db = MagicMock()
            retriever = EmbeddingRetriever(db, "tx-1")
            with pytest.raises(RuntimeError, match="sentence-transformers"):
                retriever.search("query")


# ---------------------------------------------------------------------------
# reciprocal_rank_fusion
# ---------------------------------------------------------------------------


class TestReciprocalRankFusion:
    def test_empty_input_returns_empty(self) -> None:
        assert reciprocal_rank_fusion([]) == []

    def test_empty_lists_return_empty(self) -> None:
        assert reciprocal_rank_fusion([[], []]) == []

    def test_single_list_passthrough(self) -> None:
        results = [_make_result("c1", 1.0), _make_result("c2", 0.5)]
        output = reciprocal_rank_fusion([results], top_k=5)
        ids = [r.chunk_db_id for r in output]
        assert "c1" in ids
        assert "c2" in ids

    def test_method_set_to_reranked(self) -> None:
        results = [_make_result("c1", 1.0)]
        output = reciprocal_rank_fusion([results])
        assert output[0].method == "reranked"

    def test_rrf_score_replaces_original_score(self) -> None:
        results = [_make_result("c1", 999.0)]
        output = reciprocal_rank_fusion([results])
        # RRF score for rank 1 = 1 / (60 + 1) ≈ 0.0164
        assert output[0].score == pytest.approx(1 / 61, rel=1e-4)

    def test_duplicate_chunk_merged(self) -> None:
        kw = [_make_result("c1", 0.9), _make_result("c2", 0.5)]
        em = [_make_result("c1", 0.8), _make_result("c3", 0.7)]
        output = reciprocal_rank_fusion([kw, em], top_k=10)
        ids = [r.chunk_db_id for r in output]
        assert ids.count("c1") == 1  # deduplicated

    def test_chunk_in_both_lists_ranks_higher_than_single_list_chunk(self) -> None:
        # c1 appears in both lists at rank 1 → should outscore c2 which only
        # appears in one list at rank 1
        kw = [_make_result("c1", 1.0), _make_result("c2", 0.9)]
        em = [_make_result("c1", 0.95)]
        output = reciprocal_rank_fusion([kw, em], top_k=5)
        assert output[0].chunk_db_id == "c1"

    def test_top_k_limits_output(self) -> None:
        results = [_make_result(f"c{i}", float(10 - i)) for i in range(10)]
        output = reciprocal_rank_fusion([results], top_k=3)
        assert len(output) == 3

    def test_metadata_from_strongest_source(self) -> None:
        """When a chunk appears in multiple lists, metadata comes from the
        result with the highest original score."""
        # Same chunk_db_id, different scores and text fields to distinguish source
        kw_result = _make_result(
            "c1", score=0.9, text="keyword source text", method="keyword"
        )
        em_result = _make_result(
            "c1", score=0.99, text="embedding source text", method="embedding"
        )
        output = reciprocal_rank_fusion([[kw_result], [em_result]], top_k=5)
        assert len(output) == 1
        # embedding result had the higher score → its text is preserved
        assert output[0].text == "embedding source text"

    def test_metadata_strongest_source_keyword_wins(self) -> None:
        """Reverse: keyword score higher than embedding score."""
        kw_result = _make_result(
            "c1", score=0.99, text="keyword source text", method="keyword"
        )
        em_result = _make_result(
            "c1", score=0.5, text="embedding source text", method="embedding"
        )
        output = reciprocal_rank_fusion([[kw_result], [em_result]], top_k=5)
        assert output[0].text == "keyword source text"

    def test_results_sorted_descending_by_rrf_score(self) -> None:
        # c1 appears in both lists at rank 1; c2 only in one at rank 2
        kw = [_make_result("c1", 1.0), _make_result("c2", 0.5)]
        em = [_make_result("c1", 0.8)]
        output = reciprocal_rank_fusion([kw, em], top_k=10)
        scores = [r.score for r in output]
        assert scores == sorted(scores, reverse=True)
