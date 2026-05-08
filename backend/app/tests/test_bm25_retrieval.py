from app.services.qa.bm25_retrieval import select_lines_bm25, tokenize
from app.services.qa.qa_messages import build_qa_user_message


def test_tokenize_lowercase_splits():
    assert tokenize("Hello, World!") == ["hello", "world"]
    assert tokenize("Python3.11") == ["python3", "11"]


def test_bm25_prefers_relevant_line():
    lines = [
        "[00:00] unrelated filler alpha",
        "[00:01] the capital city is Paris for France",
        "[00:02] more unrelated beta gamma",
    ]

    def count_fn(text: str) -> int:
        return max(1, len(text) // 8)

    picked = select_lines_bm25(
        lines,
        "What is the capital of France?",
        count_tokens=count_fn,
        max_user_tokens=500,
        top_n=2,
        neighbor_radius=0,
    )
    assert any("Paris" in line for line in picked)


def test_bm25_neighbor_includes_adjacent_context():
    lines = [
        "[00:00] intro",
        "[00:01] the keyword is zygotene",
        "[00:02] outro",
    ]

    def count_fn(text: str) -> int:
        return max(1, len(text) // 4)

    picked = select_lines_bm25(
        lines,
        "zygotene",
        count_tokens=count_fn,
        max_user_tokens=800,
        top_n=3,
        neighbor_radius=1,
    )
    joined = "\n".join(picked)
    assert "intro" in joined
    assert "zygotene" in joined
    assert "outro" in joined


def test_bm25_neighbors_assembled_in_transcript_order():
    """With radius 1 around the top hit, lines appear in list (time) order."""
    lines = [
        "[00:01] first segment hello",
        "[00:02] second segment django rocks",
        "[00:03] third segment world",
    ]

    def count_fn(text: str) -> int:
        return max(1, len(text) // 10)

    picked = select_lines_bm25(
        lines,
        "django",
        count_tokens=count_fn,
        max_user_tokens=2000,
        top_n=5,
        neighbor_radius=1,
    )
    assert picked == lines


def test_bm25_greedy_stops_at_token_budget():
    lines = [f"[{i:02d}:00] line {i} word" for i in range(20)]

    def count_fn(text: str) -> int:
        return len(text) // 5 + 50

    picked = select_lines_bm25(
        lines,
        "word",
        count_tokens=count_fn,
        max_user_tokens=280,
        top_n=15,
        neighbor_radius=0,
    )
    msg = build_qa_user_message(picked, "word")
    assert count_fn(msg) <= 280
    assert len(picked) >= 1
