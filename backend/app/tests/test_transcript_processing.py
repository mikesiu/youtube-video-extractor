"""Unit and integration tests for Milestone 4: transcript processing pipeline.

Tests are grouped by module:
  - TestMerger        pure, no I/O
  - TestAligner       pure, no I/O
  - TestChunker       pure, no I/O
  - TestRepository    writes to an in-memory SQLite database
"""

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.db.session import Base
from app.services.asr.base import TranscriptSegment
from app.services.transcript.aligner import AlignedSegment, align_translations
from app.services.transcript.chunker import Chunk, ChunkConfig, chunk_segments
from app.services.transcript.merger import MergeConfig, merge_segments
from app.services.transcript.transcript_repository import TranscriptRepository


# ---------------------------------------------------------------------------
# Helpers / factories
# ---------------------------------------------------------------------------


def _seg(
    i: int,
    start: float,
    end: float,
    text: str,
    lang: str = "en",
    source: str = "faster_whisper",
) -> TranscriptSegment:
    return TranscriptSegment(
        segment_id=f"seg_{i:05d}",
        start=start,
        end=end,
        text=text,
        language=lang,
        speaker=None,
        source=source,
    )


def _aligned(
    i: int,
    start: float,
    end: float,
    text: str,
    translated: str | None = None,
    lang: str = "en",
) -> AlignedSegment:
    return AlignedSegment(
        segment_id=f"seg_{i:05d}",
        start=start,
        end=end,
        text=text,
        translated_text=translated,
        language=lang,
        speaker=None,
        source="faster_whisper",
    )


# ---------------------------------------------------------------------------
# DB fixture
# ---------------------------------------------------------------------------


@pytest.fixture()
def db():
    engine = create_engine(
        "sqlite:///:memory:", connect_args={"check_same_thread": False}
    )
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)
    session = Session()
    yield session
    session.close()
    engine.dispose()


# ---------------------------------------------------------------------------
# TestMerger
# ---------------------------------------------------------------------------


class TestMerger:
    def test_empty_input(self) -> None:
        assert merge_segments([]) == []

    def test_single_segment_unchanged(self) -> None:
        seg = _seg(0, 0.0, 5.0, "Hello world this is enough text")
        result = merge_segments([seg])
        assert len(result) == 1
        assert result[0].text == seg.text

    def test_short_segments_merged(self) -> None:
        segs = [
            _seg(0, 0.0, 0.5, "Hi"),        # short, small gap → merge
            _seg(1, 0.6, 1.5, "there."),
        ]
        cfg = MergeConfig(max_gap_seconds=0.5, min_segment_chars=5)
        result = merge_segments(segs, cfg)
        assert len(result) == 1
        assert "Hi" in result[0].text
        assert "there." in result[0].text

    def test_merged_segment_keeps_first_id(self) -> None:
        segs = [_seg(0, 0.0, 0.5, "Hi"), _seg(1, 0.6, 1.5, "there.")]
        cfg = MergeConfig(max_gap_seconds=0.5, min_segment_chars=5)
        result = merge_segments(segs, cfg)
        assert result[0].segment_id == "seg_00000"

    def test_merged_segment_spans_full_range(self) -> None:
        segs = [_seg(0, 1.0, 2.0, "Hi"), _seg(1, 2.1, 4.0, "there.")]
        cfg = MergeConfig(max_gap_seconds=0.5, min_segment_chars=5)
        result = merge_segments(segs, cfg)
        assert result[0].start == 1.0
        assert result[0].end == 4.0

    def test_large_gap_prevents_merge(self) -> None:
        # gap of 3s > max_gap_seconds=0.5 → no merge even if first is short
        segs = [_seg(0, 0.0, 0.5, "Hi"), _seg(1, 3.5, 5.0, "there.")]
        cfg = MergeConfig(max_gap_seconds=0.5, min_segment_chars=5)
        result = merge_segments(segs, cfg)
        assert len(result) == 2

    def test_long_first_segment_not_merged(self) -> None:
        long_text = "This is a sentence long enough to not merge."
        segs = [_seg(0, 0.0, 5.0, long_text), _seg(1, 5.1, 7.0, "Next.")]
        cfg = MergeConfig(max_gap_seconds=0.5, min_segment_chars=20)
        result = merge_segments(segs, cfg)
        assert len(result) == 2

    def test_three_short_segments_all_merged(self) -> None:
        segs = [
            _seg(0, 0.0, 0.4, "A"),
            _seg(1, 0.5, 0.9, "B"),
            _seg(2, 1.0, 1.5, "C"),
        ]
        cfg = MergeConfig(max_gap_seconds=0.5, min_segment_chars=10)
        result = merge_segments(segs, cfg)
        assert len(result) == 1
        assert "A" in result[0].text
        assert "B" in result[0].text
        assert "C" in result[0].text

    def test_preserves_language_and_source(self) -> None:
        segs = [
            _seg(0, 0.0, 0.5, "Hi", lang="de", source="dolphin"),
            _seg(1, 0.6, 1.5, "there.", lang="de", source="dolphin"),
        ]
        cfg = MergeConfig(max_gap_seconds=0.5, min_segment_chars=5)
        result = merge_segments(segs, cfg)
        assert result[0].language == "de"
        assert result[0].source == "dolphin"


# ---------------------------------------------------------------------------
# TestAligner
# ---------------------------------------------------------------------------


class TestAligner:
    def test_no_translation_all_none(self) -> None:
        segs = [_seg(0, 0.0, 5.0, "Hello"), _seg(1, 5.0, 10.0, "World")]
        result = align_translations(segs, None)
        assert len(result) == 2
        assert all(r.translated_text is None for r in result)

    def test_empty_translation_all_none(self) -> None:
        segs = [_seg(0, 0.0, 5.0, "Hello")]
        result = align_translations(segs, [])
        assert result[0].translated_text is None

    def test_empty_original_returns_empty(self) -> None:
        assert align_translations([], None) == []

    def test_good_overlap_matched(self) -> None:
        # Original [0-10s], translated [0-10s] — perfect overlap
        original = [_seg(0, 0.0, 10.0, "Hallo Welt")]
        translated = [_seg(0, 0.0, 10.0, "Hello World")]
        result = align_translations(original, translated)
        assert result[0].translated_text == "Hello World"

    def test_partial_overlap_accepted(self) -> None:
        # Original [0-10s], translated [2-12s] — 8s overlap
        # overlap/orig = 8/10 = 0.8 >= 0.25 ✓
        # overlap/trans = 8/10 = 0.8 >= 0.25 ✓
        original = [_seg(0, 0.0, 10.0, "Original")]
        translated = [_seg(0, 2.0, 12.0, "Translated")]
        result = align_translations(original, translated)
        assert result[0].translated_text == "Translated"

    def test_weak_overlap_returns_none(self) -> None:
        # Original [0-10s], translated [9-19s] — only 1s overlap
        # overlap/orig = 1/10 = 0.10 < 0.25 → reject (conservative)
        original = [_seg(0, 0.0, 10.0, "Original")]
        translated = [_seg(0, 9.0, 19.0, "Translated")]
        result = align_translations(original, translated)
        assert result[0].translated_text is None

    def test_no_overlap_returns_none(self) -> None:
        # Original [0-5s], translated [6-11s] — zero overlap
        original = [_seg(0, 0.0, 5.0, "Original")]
        translated = [_seg(0, 6.0, 11.0, "Translated")]
        result = align_translations(original, translated)
        assert result[0].translated_text is None

    def test_large_translated_segment_rejected(self) -> None:
        # Original [0-5s], translated [0-100s]
        # overlap/trans = 5/100 = 0.05 < 0.25 → reject (conservative)
        original = [_seg(0, 0.0, 5.0, "Short original")]
        translated = [_seg(0, 0.0, 100.0, "Very long translated covering everything")]
        result = align_translations(original, translated)
        assert result[0].translated_text is None

    def test_multiple_translated_segs_combined(self) -> None:
        # Original [0-10s] covered by two translated segs [0-5s] and [5-10s]
        # Each: overlap=5s, orig_frac=0.5>=0.25, trans_frac=1.0>=0.25 → both accepted
        original = [_seg(0, 0.0, 10.0, "Original")]
        translated = [
            _seg(0, 0.0, 5.0, "First half"),
            _seg(1, 5.0, 10.0, "Second half"),
        ]
        result = align_translations(original, translated)
        assert result[0].translated_text == "First half Second half"

    def test_preserves_original_text_and_fields(self) -> None:
        original = [_seg(0, 1.5, 3.5, "Hallo", lang="de")]
        result = align_translations(original, None)
        r = result[0]
        assert r.text == "Hallo"
        assert r.language == "de"
        assert r.start == 1.5
        assert r.end == 3.5
        assert r.segment_id == "seg_00000"

    def test_zero_duration_segment_returns_none(self) -> None:
        # Zero-length original segment → cannot compute fractions safely
        original = [_seg(0, 5.0, 5.0, "Empty")]
        translated = [_seg(0, 4.0, 6.0, "Around it")]
        result = align_translations(original, translated)
        assert result[0].translated_text is None


# ---------------------------------------------------------------------------
# TestChunker
# ---------------------------------------------------------------------------


def _long_text(words: int = 100) -> str:
    return " ".join(f"word{i}" for i in range(words))


class TestChunker:
    def test_empty_input(self) -> None:
        assert chunk_segments([]) == []

    def test_single_short_segment_becomes_one_chunk(self) -> None:
        segs = [_aligned(0, 0.0, 5.0, "Short.")]
        result = chunk_segments(segs)
        assert len(result) == 1
        assert result[0].text == "Short."

    def test_chunk_id_format(self) -> None:
        segs = [_aligned(0, 0.0, 5.0, "text")]
        result = chunk_segments(segs)
        assert result[0].chunk_id == "chunk_00000"

    def test_multiple_chunks_sequential_ids(self) -> None:
        # Create enough segments to force two chunks
        cfg = ChunkConfig(
            min_duration_seconds=5.0,
            max_duration_seconds=10.0,
            min_chars=10,
            max_chars=200,
            natural_break_gap_seconds=0.1,
        )
        segs = [
            _aligned(i, float(i * 2), float(i * 2 + 1.9), f"Word{i}.")
            for i in range(10)
        ]
        result = chunk_segments(segs, cfg)
        assert len(result) >= 2
        for j, chunk in enumerate(result):
            assert chunk.chunk_id == f"chunk_{j:05d}"

    def test_segment_ids_in_original_order(self) -> None:
        cfg = ChunkConfig(
            min_duration_seconds=0.1,
            max_duration_seconds=100.0,
            min_chars=1,
            max_chars=10000,
        )
        segs = [_aligned(i, float(i), float(i + 0.9), f"w{i}") for i in range(5)]
        result = chunk_segments(segs, cfg)
        # All in one chunk — IDs must be in original order
        all_ids = [sid for chunk in result for sid in chunk.segment_ids]
        assert all_ids == ["seg_00000", "seg_00001", "seg_00002", "seg_00003", "seg_00004"]

    def test_segment_ids_not_deduplicated(self) -> None:
        # If two segments share the same ID (e.g. after merging), both appear
        cfg = ChunkConfig(min_duration_seconds=0.1, max_duration_seconds=100.0, min_chars=1, max_chars=10000)
        segs = [
            AlignedSegment("seg_00000", 0.0, 1.0, "A", None, "en", None, "fw"),
            AlignedSegment("seg_00000", 1.0, 2.0, "B", None, "en", None, "fw"),
        ]
        result = chunk_segments(segs, cfg)
        assert result[0].segment_ids == ["seg_00000", "seg_00000"]

    def test_force_close_on_duration_cap(self) -> None:
        cfg = ChunkConfig(
            min_duration_seconds=5.0,
            max_duration_seconds=10.0,
            min_chars=1,
            max_chars=999999,
            natural_break_gap_seconds=100.0,  # disable natural-break trigger
        )
        # 11 segments × ~2s each — after 6 segments the window is ~12s,
        # which exceeds max_duration (10s) while more segments still remain,
        # so the force-close fires before the last segment.
        segs = [_aligned(i, float(i * 2), float(i * 2 + 1.9), f"word{i}") for i in range(11)]
        result = chunk_segments(segs, cfg)
        # Must produce multiple chunks; the first was closed by the duration cap
        assert len(result) >= 2
        assert (result[0].end - result[0].start) >= cfg.max_duration_seconds - 1.0

    def test_force_close_on_char_cap(self) -> None:
        cfg = ChunkConfig(
            min_duration_seconds=9999.0,  # disable duration trigger
            max_duration_seconds=99999.0,
            min_chars=9999,
            max_chars=50,
        )
        # Each segment contributes ~10 chars → after ~5 segs, force-close
        segs = [_aligned(i, float(i * 10), float(i * 10 + 9), "0123456789") for i in range(10)]
        result = chunk_segments(segs, cfg)
        # Some chunk must have been forced by char cap
        assert any(len(c.text) >= cfg.max_chars - 20 for c in result)

    def test_translated_text_joined_in_chunk(self) -> None:
        cfg = ChunkConfig(min_duration_seconds=0.1, max_duration_seconds=100.0, min_chars=1, max_chars=10000)
        segs = [
            _aligned(0, 0.0, 1.0, "Hallo", "Hello"),
            _aligned(1, 1.0, 2.0, "Welt", "World"),
        ]
        result = chunk_segments(segs, cfg)
        assert result[0].translated_text == "Hello World"

    def test_all_none_translated_text_stays_none(self) -> None:
        cfg = ChunkConfig(min_duration_seconds=0.1, max_duration_seconds=100.0, min_chars=1, max_chars=10000)
        segs = [_aligned(i, float(i), float(i + 1), f"text{i}", None) for i in range(3)]
        result = chunk_segments(segs, cfg)
        assert result[0].translated_text is None

    def test_chunk_start_end(self) -> None:
        cfg = ChunkConfig(min_duration_seconds=0.1, max_duration_seconds=100.0, min_chars=1, max_chars=10000)
        segs = [_aligned(0, 1.5, 3.0, "A"), _aligned(1, 3.0, 5.5, "B")]
        result = chunk_segments(segs, cfg)
        assert result[0].start == 1.5
        assert result[0].end == 5.5


# ---------------------------------------------------------------------------
# TestRepository
# ---------------------------------------------------------------------------


class TestRepository:
    def _make_video(self, db) -> str:
        """Insert a minimal video row and return its PK."""
        from app.db.models import Video
        import uuid

        v = Video(
            id=str(uuid.uuid4()),
            video_id="test_vid_001",
            source_url="https://www.youtube.com/watch?v=test_vid_001",
        )
        db.add(v)
        db.commit()
        return v.id

    def test_save_transcript_returns_orm_instance(self, db) -> None:
        from app.db.models import Transcript

        repo = TranscriptRepository(db)
        video_id = self._make_video(db)
        segs = [_aligned(0, 0.0, 5.0, "Hello world")]

        transcript = repo.save_transcript(
            video_db_id=video_id,
            source_type="faster_whisper",
            source_language="en",
            aligned_segments=segs,
        )
        assert isinstance(transcript, Transcript)
        assert transcript.id is not None

    def test_raw_text_contains_original_only(self, db) -> None:
        repo = TranscriptRepository(db)
        video_id = self._make_video(db)
        segs = [
            _aligned(0, 0.0, 5.0, "Hello", "Hallo"),
            _aligned(1, 5.0, 10.0, "World", "Welt"),
        ]
        transcript = repo.save_transcript(
            video_db_id=video_id,
            source_type="faster_whisper",
            source_language="en",
            aligned_segments=segs,
            target_language="de",
        )
        # raw_text must be original language text only
        assert "Hello" in transcript.raw_text
        assert "World" in transcript.raw_text
        assert "Hallo" not in transcript.raw_text
        assert "Welt" not in transcript.raw_text

    def test_target_language_stored(self, db) -> None:
        repo = TranscriptRepository(db)
        video_id = self._make_video(db)
        transcript = repo.save_transcript(
            video_db_id=video_id,
            source_type="youtube_captions",
            source_language="fr",
            aligned_segments=[_aligned(0, 0.0, 1.0, "Bonjour", "Hello")],
            target_language="en",
        )
        assert transcript.source_language == "fr"
        assert transcript.target_language == "en"

    def test_no_translation_target_language_is_none(self, db) -> None:
        repo = TranscriptRepository(db)
        video_id = self._make_video(db)
        transcript = repo.save_transcript(
            video_db_id=video_id,
            source_type="faster_whisper",
            source_language="en",
            aligned_segments=[_aligned(0, 0.0, 5.0, "Hello")],
        )
        assert transcript.target_language is None

    def test_segments_stored_with_separate_original_and_translation(self, db) -> None:
        repo = TranscriptRepository(db)
        video_id = self._make_video(db)
        segs = [_aligned(0, 0.0, 5.0, "Hallo", "Hello")]
        transcript = repo.save_transcript(
            video_db_id=video_id,
            source_type="faster_whisper",
            source_language="de",
            aligned_segments=segs,
            target_language="en",
        )
        db_segs = repo.get_segments(transcript.id)
        assert len(db_segs) == 1
        assert db_segs[0].text == "Hallo"
        assert db_segs[0].translated_text == "Hello"

    def test_segment_without_translation_stores_null(self, db) -> None:
        repo = TranscriptRepository(db)
        video_id = self._make_video(db)
        segs = [_aligned(0, 0.0, 5.0, "No translation", None)]
        transcript = repo.save_transcript(
            video_db_id=video_id,
            source_type="faster_whisper",
            source_language="en",
            aligned_segments=segs,
        )
        db_segs = repo.get_segments(transcript.id)
        assert db_segs[0].translated_text is None

    def test_save_and_retrieve_chunks(self, db) -> None:
        repo = TranscriptRepository(db)
        video_id = self._make_video(db)
        transcript = repo.save_transcript(
            video_db_id=video_id,
            source_type="faster_whisper",
            source_language="en",
            aligned_segments=[_aligned(0, 0.0, 5.0, "Hello world")],
        )
        chunks = [
            Chunk(
                chunk_id="chunk_00000",
                start=0.0,
                end=5.0,
                text="Hello world",
                translated_text=None,
                segment_ids=["seg_00000"],
                language="en",
                source="faster_whisper",
            )
        ]
        repo.save_chunks(transcript.id, chunks)
        retrieved = repo.get_chunks(transcript.id)
        assert len(retrieved) == 1
        assert retrieved[0].chunk_id == "chunk_00000"
        assert retrieved[0].text == "Hello world"
        assert retrieved[0].translated_text is None
        assert retrieved[0].embedding_vector is None

    def test_chunk_original_and_translation_stored_separately(self, db) -> None:
        repo = TranscriptRepository(db)
        video_id = self._make_video(db)
        transcript = repo.save_transcript(
            video_db_id=video_id,
            source_type="faster_whisper",
            source_language="de",
            aligned_segments=[_aligned(0, 0.0, 5.0, "Hallo", "Hello")],
            target_language="en",
        )
        chunks = [
            Chunk(
                chunk_id="chunk_00000",
                start=0.0,
                end=5.0,
                text="Hallo",
                translated_text="Hello",
                segment_ids=["seg_00000"],
                language="de",
                source="faster_whisper",
            )
        ]
        repo.save_chunks(transcript.id, chunks)
        retrieved = repo.get_chunks(transcript.id)
        assert retrieved[0].text == "Hallo"              # original
        assert retrieved[0].translated_text == "Hello"   # translation, separate

    def test_get_chunks_returns_in_time_order(self, db) -> None:
        repo = TranscriptRepository(db)
        video_id = self._make_video(db)
        transcript = repo.save_transcript(
            video_db_id=video_id,
            source_type="faster_whisper",
            source_language="en",
            aligned_segments=[
                _aligned(0, 0.0, 5.0, "First"),
                _aligned(1, 5.0, 10.0, "Second"),
            ],
        )
        chunks = [
            Chunk("chunk_00000", 0.0, 5.0, "First", None, ["seg_00000"], "en", "fw"),
            Chunk("chunk_00001", 5.0, 10.0, "Second", None, ["seg_00001"], "en", "fw"),
        ]
        repo.save_chunks(transcript.id, chunks)
        retrieved = repo.get_chunks(transcript.id)
        starts = [c.start_seconds for c in retrieved]
        assert starts == sorted(starts)
