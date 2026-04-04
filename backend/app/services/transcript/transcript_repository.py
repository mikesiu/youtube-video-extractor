"""Persists processed transcripts and chunks to the database.

Design notes
------------
- ``raw_text`` on the Transcript row contains the full joined
  **original-language** text only. It is never a mix of original and
  translated text, and it is never the translated text alone.
- Each TranscriptSegment row stores ``text`` (original) and
  ``translated_text`` (translation) as separate columns. NULL means no
  translation was available for that segment.
- Each TranscriptChunk row stores ``text`` (original) and
  ``translated_text`` separately in the same way.
- embedding_vector is left NULL here and populated by the retrieval layer
  (Phase 6).
"""

import uuid

from sqlalchemy.orm import Session

from ...db.models import (
    Transcript as TranscriptORM,
    TranscriptChunk as TranscriptChunkORM,
    TranscriptSegment as TranscriptSegmentORM,
)
from ...services.transcript.aligner import AlignedSegment
from ...services.transcript.chunker import Chunk
from ...utils.text import join_texts


class TranscriptRepository:
    def __init__(self, db: Session) -> None:
        self._db = db

    # ------------------------------------------------------------------
    # Write operations
    # ------------------------------------------------------------------

    def save_transcript(
        self,
        video_db_id: str,
        source_type: str,
        source_language: str,
        aligned_segments: list[AlignedSegment],
        target_language: str | None = None,
    ) -> TranscriptORM:
        """Persist a transcript and its segments.

        ``raw_text`` is the full joined original-language text of all
        segments — it does NOT contain translated text.

        Args:
            video_db_id: Primary key of the videos row.
            source_type: "youtube_captions" | "faster_whisper" | "dolphin" etc.
            source_language: BCP-47 code of the original audio language.
            aligned_segments: Segments with optional translated_text per segment.
            target_language: BCP-47 code of the translation, or None.

        Returns:
            The newly created Transcript ORM instance.
        """
        # raw_text = original language text only, joined in segment order
        raw_text = join_texts(
            [s.text for s in aligned_segments if s.text.strip()],
            separator=" ",
        )

        transcript = TranscriptORM(
            id=str(uuid.uuid4()),
            video_id=video_db_id,
            source_type=source_type,
            source_language=source_language,
            target_language=target_language,  # None when no translation was run
            raw_text=raw_text,
        )
        self._db.add(transcript)
        self._db.flush()  # assign transcript.id without committing the transaction

        for seg in aligned_segments:
            self._db.add(
                TranscriptSegmentORM(
                    id=str(uuid.uuid4()),
                    transcript_id=transcript.id,
                    segment_id=seg.segment_id,
                    start_seconds=seg.start,
                    end_seconds=seg.end,
                    text=seg.text,                    # original language
                    translated_text=seg.translated_text,  # translation or NULL
                    speaker=seg.speaker,
                    source_label=seg.source,
                )
            )

        self._db.commit()
        self._db.refresh(transcript)
        return transcript

    def save_chunks(
        self,
        transcript_db_id: str,
        chunks: list[Chunk],
    ) -> list[TranscriptChunkORM]:
        """Persist a list of Chunks for a Transcript.

        Each chunk's ``text`` (original) and ``translated_text`` are stored
        in separate columns. embedding_vector is left NULL for Phase 6.

        Args:
            transcript_db_id: Primary key of the transcripts row.
            chunks: Chunks produced by chunker.chunk_segments().

        Returns:
            List of newly created TranscriptChunk ORM instances.
        """
        db_chunks: list[TranscriptChunkORM] = []

        for chunk in chunks:
            db_chunk = TranscriptChunkORM(
                id=str(uuid.uuid4()),
                transcript_id=transcript_db_id,
                chunk_id=chunk.chunk_id,
                start_seconds=chunk.start,
                end_seconds=chunk.end,
                text=chunk.text,                     # original language text
                translated_text=chunk.translated_text,   # translation or NULL
                embedding_vector=None,               # populated in Phase 6
            )
            self._db.add(db_chunk)
            db_chunks.append(db_chunk)

        self._db.commit()
        return db_chunks

    # ------------------------------------------------------------------
    # Read operations
    # ------------------------------------------------------------------

    def get_chunks(self, transcript_db_id: str) -> list[TranscriptChunkORM]:
        """Return all chunks for a transcript, ordered by start_seconds."""
        return (
            self._db.query(TranscriptChunkORM)
            .filter(TranscriptChunkORM.transcript_id == transcript_db_id)
            .order_by(TranscriptChunkORM.start_seconds)
            .all()
        )

    def get_segments(self, transcript_db_id: str) -> list[TranscriptSegmentORM]:
        """Return all segments for a transcript, ordered by start_seconds."""
        return (
            self._db.query(TranscriptSegmentORM)
            .filter(TranscriptSegmentORM.transcript_id == transcript_db_id)
            .order_by(TranscriptSegmentORM.start_seconds)
            .all()
        )
