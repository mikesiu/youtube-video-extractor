"""Reciprocal Rank Fusion (RRF) reranker.

Combines results from multiple retrieval lists into a single ranked list.

Algorithm
---------
For each chunk that appears in any input list, its RRF score is the sum of
    1 / (_RRF_K + rank)
across all lists that contain it, where ``rank`` is 1-based.

Chunks with a lower rank (i.e., ranked first) in any list receive a higher
contribution.  _RRF_K=60 is the standard default from the original paper.

Deduplication
-------------
The same ``chunk_db_id`` may appear in multiple input lists (e.g., both
keyword and embedding results).  When merging, the chunk metadata (text,
timestamps, translated_text, etc.) is taken from the result with the
**highest individual ``score``** across all lists — i.e., the source that
was most confident about this chunk.  This preserves the richest provenance
information available.
"""

from .types import RetrievalResult

_RRF_K: int = 60


def reciprocal_rank_fusion(
    result_lists: list[list[RetrievalResult]],
    top_k: int = 10,
) -> list[RetrievalResult]:
    """Merge and re-rank multiple retrieval result lists using RRF.

    Args:
        result_lists: One or more lists of RetrievalResult, each already
            sorted descending by score.  Empty lists are allowed and ignored.
        top_k: Maximum number of results to return.

    Returns:
        Up to ``top_k`` RetrievalResult instances with ``method="reranked"``
        and ``score`` set to the RRF score (not the original retrieval score).
        Results are sorted descending by RRF score.
    """
    if not result_lists:
        return []

    # rrf_scores: chunk_db_id → accumulated RRF score
    rrf_scores: dict[str, float] = {}

    # best_result: chunk_db_id → the result with the highest original score
    # across all lists.  Used to preserve metadata from the strongest source.
    best_result: dict[str, RetrievalResult] = {}

    for results in result_lists:
        for rank_0, result in enumerate(results):
            rank_1 = rank_0 + 1  # 1-based rank
            cid = result.chunk_db_id
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (_RRF_K + rank_1)

            # Keep the result with the highest individual score as the
            # canonical metadata source for this chunk.
            if cid not in best_result or result.score > best_result[cid].score:
                best_result[cid] = result

    # Sort by RRF score descending
    ranked = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)

    output: list[RetrievalResult] = []
    for cid, rrf_score in ranked[:top_k]:
        src = best_result[cid]
        output.append(
            RetrievalResult(
                chunk_db_id=src.chunk_db_id,
                chunk_logical_id=src.chunk_logical_id,
                transcript_id=src.transcript_id,
                start_seconds=src.start_seconds,
                end_seconds=src.end_seconds,
                text=src.text,
                translated_text=src.translated_text,
                score=rrf_score,
                method="reranked",
            )
        )
    return output
