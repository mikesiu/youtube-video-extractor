"""Background job pipeline for video extraction.

Entry point: run_extraction_job(job_id)

The pipeline runs inside an RQ worker process.  Each step is a private helper
function so the top-level function stays readable and traceable.  Progress is
written to the database after every stage so the frontend can poll for updates.

Error handling
--------------
Any exception in the pipeline is caught by the top-level handler, which:
  1. Logs the full traceback for debugging.
  2. Writes a short error_message to the DB via tracker.fail().
  3. Re-raises so RQ records the job as failed.
"""

import json
import logging
import uuid
from pathlib import Path

from sqlalchemy.orm import Session

from ...config import get_settings
from ...db.crud_jobs import get_job
from ...db.crud_results import create_result, get_result_by_job_id
from ...db.models import ChunkLabel, Job, Video
from ...db.session import SessionLocal
from ...services.asr.base import TranscriptSegment
from ...services.asr.registry import get_asr_provider
from ...services.llm.classification_service import ClassificationService
from ...services.llm.extraction_service import ExtractionService
from ...services.llm.ollama_client import get_llm_provider
from ...services.llm.section_builder import (
    build_highlights,
    build_sections,
    generate_fallback_highlights,
    generate_fallback_sections,
)
from ...services.llm.types import ChunkClassification, ExtractionResult
from ...services.retrieval.embedding_retriever import EmbeddingRetriever
from ...services.retrieval.keyword_retriever import KeywordRetriever
from ...services.retrieval.reranker import reciprocal_rank_fusion
from ...services.retrieval.types import RetrievalResult
from ...services.transcript.aligner import align_translations
from ...services.transcript.chunker import chunk_segments
from ...services.transcript.merger import merge_segments
from ...services.transcript.transcript_repository import TranscriptRepository
from ...services.youtube.audio_download_service import download_audio
from ...services.youtube.caption_service import CaptionSegment, fetch_captions
from ...services.youtube.metadata_service import fetch_metadata
from .progress_tracker import ProgressTracker

logger = logging.getLogger(__name__)


class TranscriptFetchError(RuntimeError):
    """Raised when the requested transcript mode cannot produce segments."""


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def run_extraction_job(job_id: str) -> None:
    """Execute the full extraction pipeline for a previously created job.

    This function is designed to be enqueued by task_dispatcher and executed
    by an RQ worker.  It opens its own DB session and closes it in a finally
    block regardless of success or failure.

    Args:
        job_id: Primary key of the jobs row to process.
    """
    db = SessionLocal()
    tracker = ProgressTracker(job_id, db)
    try:
        settings = get_settings()

        # --- Stage 1: validating -------------------------------------------
        tracker.set_stage("validating")
        job = _load_job(db, job_id)

        # --- Stage 2: parsing_video_id ------------------------------------
        tracker.set_stage("parsing_video_id")
        video = _load_video(db, job.video_id)
        video_id = video.video_id

        # --- Stage 3: fetching_metadata ------------------------------------
        tracker.set_stage("fetching_metadata")
        _fetch_and_update_metadata(db, video, video_id)

        # --- Stage 4: fetching_transcript ---------------------------------
        tracker.set_stage("fetching_transcript")
        raw_segments, source_type, audio_path = _fetch_transcript(
            job, video_id, settings, tracker
        )

        # --- Optional translation (ASR path only) -------------------------
        translated_segments = _handle_translation(job, audio_path, tracker)

        # --- Stage 5: normalizing -----------------------------------------
        # For ASR paths the provider already normalises internally;
        # for captions we convert CaptionSegment → TranscriptSegment here.
        tracker.set_stage("normalizing")
        segments = _normalize(raw_segments, source_type)

        if not segments:
            raise TranscriptFetchError(
                f"No usable transcript segments after normalisation for video_id={video_id!r}"
            )
        detected_language = segments[0].language

        # --- Stage 6: merging ---------------------------------------------
        tracker.set_stage("merging")
        merged = merge_segments(segments)
        merged_translated = (
            merge_segments(translated_segments) if translated_segments else None
        )

        # --- Stage 7: chunking --------------------------------------------
        tracker.set_stage("chunking")
        aligned = align_translations(merged, merged_translated)
        chunks = chunk_segments(aligned)

        # --- Stage 8: persisting_transcript --------------------------------
        tracker.set_stage("persisting_transcript")
        repo = TranscriptRepository(db)
        transcript = repo.save_transcript(
            video_db_id=video.id,
            source_type=source_type,
            source_language=detected_language,
            aligned_segments=aligned,
            target_language=job.translation_target,
        )
        repo.save_chunks(transcript.id, chunks)

        # --- Stage 9: analyzing_prompt ------------------------------------
        tracker.set_stage("analyzing_prompt")
        llm_provider = get_llm_provider(job.llm_model)
        extraction_svc = ExtractionService(llm_provider)

        if job.output_mode == "full_transcript":
            # full_transcript mode: skip BM25 retrieval and per-chunk classification.
            # Load every chunk in timestamp order and send the whole transcript to the LLM.
            tracker.set_stage("retrieving_chunks")
            all_orm_chunks = repo.get_chunks(transcript.id)

            tracker.set_stage("classifying_chunks")
            # No LLM classification — treat all chunks as directly relevant.
            relevant = _all_chunks_as_classified(all_orm_chunks)

            tracker.set_stage("generating_result")
            extraction_result = extraction_svc.extract_full_transcript(
                job.user_prompt,
                relevant,
                output_language=job.translation_target or "",
                max_context_tokens=settings.ollama_num_ctx,
            )

            if not extraction_result.sections and relevant:
                logger.info(
                    "job=%s  full_transcript extraction returned no sections — "
                    "applying chunk-based fallback",
                    job.id,
                )
                fallback_sections = generate_fallback_sections(relevant)
                extraction_result = ExtractionResult(
                    highlights=extraction_result.highlights,
                    sections=[s.model_dump() for s in fallback_sections],
                    raw_llm_output=extraction_result.raw_llm_output,
                )

        else:
            prompt_analysis = extraction_svc.analyze_prompt(job.user_prompt)

            # --- Stage 10: retrieving_chunks ------------------------------
            # Use retrieval_query (normalized prompt + BM25 keyword tail) for better recall.
            # full_detail uses a higher top_k so more candidates reach classification.
            tracker.set_stage("retrieving_chunks")
            retrieval_query = prompt_analysis.retrieval_query or job.user_prompt
            retrieved = _retrieve_chunks(
                db, transcript.id, retrieval_query, settings, job.output_mode
            )

            # --- Stage 11: classifying_chunks -----------------------------
            # output_mode is forwarded so full_detail uses inclusive classification,
            # allowing more chunks to reach the extraction step.
            tracker.set_stage("classifying_chunks")
            classification_svc = ClassificationService(llm_provider)
            all_classifications = classification_svc.classify_chunks(
                job.user_prompt,
                prompt_analysis.targets,
                retrieved,
                normalized_prompt=prompt_analysis.normalized_prompt or None,
                output_mode=job.output_mode,
                output_language=job.translation_target or "",
            )
            _persist_chunk_labels(db, job.id, all_classifications)
            relevant = classification_svc.filter_relevant_chunks(all_classifications)

            # --- Stage 12: generating_result ------------------------------
            # Use normalized_prompt internally; section_hints guide output structure.
            # job.user_prompt is preserved separately for display in the result envelope.
            tracker.set_stage("generating_result")
            extraction_result = extraction_svc.extract(
                prompt_analysis.normalized_prompt or job.user_prompt,
                prompt_analysis.targets,
                relevant,
                section_hints=prompt_analysis.section_hints,
                highlight_hints=prompt_analysis.highlight_hints,
                output_mode=job.output_mode,
                output_language=job.translation_target or "",
            )

        # --- full_detail section fallback -----------------------------------
        # In full_detail mode the LLM is only asked to produce sections (not
        # highlights).  If it returns an empty sections array — either because
        # the model truncated or the prompt was too demanding — reconstruct
        # sections directly from the relevant chunks so the result is never empty.
        if job.output_mode == "full_detail" and not extraction_result.sections and relevant:
            logger.info(
                "job=%s  full_detail extraction returned no sections — "
                "applying chunk-based fallback sections",
                job.id,
            )
            fallback_sections = generate_fallback_sections(relevant)
            extraction_result = ExtractionResult(
                highlights=extraction_result.highlights,
                sections=[s.model_dump() for s in fallback_sections],
                raw_llm_output=extraction_result.raw_llm_output,
            )

        # --- Stage 13: persisting_result ----------------------------------
        # set_stage("persisting_result") also sets status="completed" and pct=100
        tracker.set_stage("persisting_result")
        _persist_final_result(db, job, video, extraction_result)

    except Exception as exc:
        # Log the full traceback here; tracker.fail() stores only the summary.
        logger.exception("job=%s  fatal error during pipeline", job_id)
        try:
            tracker.fail(str(exc))
        except Exception:
            logger.warning(
                "job=%s  could not write failure status to DB", job_id, exc_info=True
            )
        raise

    finally:
        db.close()


# ---------------------------------------------------------------------------
# Stage helpers — validation and setup
# ---------------------------------------------------------------------------


def _load_job(db: Session, job_id: str) -> Job:
    job = get_job(db, job_id)
    if job is None:
        raise ValueError(f"Job {job_id!r} not found in database")
    if not job.user_prompt:
        raise ValueError(f"Job {job_id!r} has no user_prompt")
    if not job.llm_model:
        raise ValueError(f"Job {job_id!r} has no llm_model")
    return job


def _load_video(db: Session, video_db_id: str) -> Video:
    video = db.query(Video).filter(Video.id == video_db_id).first()
    if video is None:
        raise ValueError(f"Video record {video_db_id!r} not found")
    return video


def _fetch_and_update_metadata(db: Session, video: Video, video_id: str) -> None:
    meta = fetch_metadata(video_id)
    video.title = meta.title
    video.channel_name = meta.channel_name
    video.duration_seconds = meta.duration_seconds
    video.thumbnail_url = meta.thumbnail_url
    video.published_at = meta.published_at
    db.commit()
    db.refresh(video)


# ---------------------------------------------------------------------------
# Stage helpers — transcript acquisition
# ---------------------------------------------------------------------------


def _fetch_transcript(
    job: Job,
    video_id: str,
    settings: object,
    tracker: ProgressTracker,
) -> tuple[list, str, Path | None]:
    """Fetch raw transcript segments according to the job's source mode.

    Returns:
        (raw_segments, source_type, audio_path)
        - raw_segments: list[CaptionSegment] for captions, list[TranscriptSegment] for ASR
        - source_type: "youtube_captions" | asr engine name
        - audio_path: Path to the downloaded WAV file, or None for captions
    """
    mode = job.transcript_source_mode

    if mode == "youtube_captions":
        return _fetch_captions_strict(job, video_id)

    if mode == "stt":
        return _fetch_via_asr(job, video_id, settings)

    # mode == "auto"
    return _fetch_auto(job, video_id, settings)


def _fetch_captions_strict(
    job: Job, video_id: str
) -> tuple[list[CaptionSegment], str, None]:
    """Fetch captions and raise if none are available.

    Used when transcript_source_mode == "youtube_captions".  In this mode
    there is no ASR fallback — a missing caption track is a hard failure.
    """
    segs = fetch_captions(video_id)
    if not segs:
        raise TranscriptFetchError(
            f"transcript_source is 'youtube_captions' but no captions are available "
            f"for video_id={video_id!r}. Use 'auto' or 'stt' to fall back to ASR."
        )
    logger.info(
        "job=%s  transcript source: YouTube captions  segments=%d",
        job.id,
        len(segs),
    )
    return segs, "youtube_captions", None


def _fetch_via_asr(
    job: Job, video_id: str, settings: object
) -> tuple[list[TranscriptSegment], str, Path]:
    """Download audio and run ASR. Used when transcript_source_mode == "stt"."""
    audio_path = download_audio(video_id, Path(settings.audio_cache_dir))
    engine = job.asr_engine or settings.default_asr_engine
    segs = _run_asr(engine, audio_path, settings)
    logger.info(
        "job=%s  transcript source: ASR (engine=%s)  segments=%d",
        job.id,
        engine,
        len(segs),
    )
    return segs, engine, audio_path


def _fetch_auto(
    job: Job, video_id: str, settings: object
) -> tuple[list, str, Path | None]:
    """Try captions first; fall back to ASR if captions are unavailable."""
    segs = fetch_captions(video_id)
    if segs:
        logger.info(
            "job=%s  transcript source: YouTube captions (auto mode)  segments=%d",
            job.id,
            len(segs),
        )
        return segs, "youtube_captions", None

    engine = job.asr_engine or settings.default_asr_engine
    logger.info(
        "job=%s  transcript source: ASR fallback (auto mode, no captions found)"
        "  video_id=%r  engine=%s",
        job.id,
        video_id,
        engine,
    )
    audio_path = download_audio(video_id, Path(settings.audio_cache_dir))
    asr_segs = _run_asr(engine, audio_path, settings)
    return asr_segs, engine, audio_path


def _run_asr(
    engine: str, audio_path: Path, settings: object
) -> list[TranscriptSegment]:
    provider = get_asr_provider(
        engine,
        model_size=settings.whisper_model_size,
        device=settings.whisper_device,
        compute_type=settings.whisper_compute_type,
    )
    return provider.transcribe(audio_path)


def _handle_translation(
    job: Job,
    audio_path: Path | None,
    tracker: ProgressTracker,
) -> list[TranscriptSegment] | None:
    """Run a second ASR pass in translate mode if translation was requested.

    Returns translated segments, or None if translation was not requested or
    could not be performed.  Captions cannot be auto-translated at this stage;
    a warning is written to the DB and logged clearly in that case.
    """
    if not job.translation_target:
        return None

    if audio_path is not None:
        # ASR source — run a second pass with task="translate"
        logger.info(
            "job=%s  running translation pass to target=%r",
            job.id,
            job.translation_target,
        )
        engine = job.asr_engine or "faster_whisper"
        settings = get_settings()
        provider = get_asr_provider(
            engine,
            model_size=settings.whisper_model_size,
            device=settings.whisper_device,
            compute_type=settings.whisper_compute_type,
        )
        return provider.transcribe(audio_path, task="translate")

    # Caption source — cannot translate at this stage
    msg = (
        f"Translation to {job.translation_target!r} was requested, but caption-based "
        "transcripts cannot be automatically translated at this stage. "
        "Translation skipped — original language text will be used. "
        "To enable translation, set transcript_source to 'stt' or 'auto'."
    )
    logger.warning("job=%s  %s", job.id, msg)
    tracker.warn(msg)
    return None


def _normalize(raw_segments: list, source_type: str) -> list[TranscriptSegment]:
    """Convert raw segments to the canonical TranscriptSegment shape.

    ASR providers already return TranscriptSegment (normalised internally).
    Caption segments require conversion via normalize_captions().
    """
    if source_type == "youtube_captions":
        from ...services.asr.transcript_normalizer import normalize_captions
        return normalize_captions(raw_segments)
    # ASR path: segments are already TranscriptSegment instances
    return raw_segments


# ---------------------------------------------------------------------------
# Stage helpers — retrieval and classification
# ---------------------------------------------------------------------------


def _retrieve_chunks(
    db: Session,
    transcript_id: str,
    query: str,
    settings: object,
    output_mode: str = "highlights_first",
) -> list[RetrievalResult]:
    """Retrieve top-k candidate chunks using keyword search and optionally embeddings.

    full_detail mode uses settings.retrieval_top_k_full_detail (default 25) so that
    the downstream classification and extraction steps have more candidates to work
    with.  highlights_first uses settings.retrieval_top_k (default 10).
    """
    top_k = (
        settings.retrieval_top_k_full_detail
        if output_mode == "full_detail"
        else settings.retrieval_top_k
    )

    keyword_results = KeywordRetriever(db, transcript_id).search(query, top_k=top_k)

    if not settings.enable_embedding_retrieval:
        return keyword_results

    try:
        embedding_results = EmbeddingRetriever(
            db, transcript_id, settings.embedding_model_name
        ).search(query, top_k=top_k)
    except RuntimeError as exc:
        logger.warning(
            "Embedding retrieval skipped — %s. Falling back to keyword results.", exc
        )
        return keyword_results

    return reciprocal_rank_fusion(
        [keyword_results, embedding_results],
        top_k=top_k,
    )


def _persist_chunk_labels(
    db: Session,
    job_id: str,
    classifications: list[ChunkClassification],
) -> None:
    """Write ChunkLabel rows for every classified chunk."""
    for c in classifications:
        db.add(
            ChunkLabel(
                id=str(uuid.uuid4()),
                job_id=job_id,
                chunk_id=c.chunk_db_id,
                label=c.label,
                confidence=c.confidence,
                matched_targets_json=json.dumps(c.matched_targets),
                reasons_json=json.dumps(c.reasons),
            )
        )
    db.commit()


# ---------------------------------------------------------------------------
# Stage helpers — result persistence
# ---------------------------------------------------------------------------


def _persist_final_result(
    db: Session,
    job: Job,
    video: Video,
    extraction_result: ExtractionResult,
) -> None:
    """Persist highlights, sections, and the full result envelope.

    Raw LLM dicts are passed through section_builder for validation before
    storage.  Malformed items are dropped with logging rather than stored in a
    shape that would later fail Pydantic validation in the API route.

    Fallback highlight generation runs when the LLM returned no highlights but
    sections contain usable points.  Deletes any pre-existing result row for
    this job so that a retried job always produces a fresh result.
    """
    # Validate raw LLM output — drops malformed items, converts to typed objects.
    typed_highlights = build_highlights(extraction_result.highlights)
    typed_sections = build_sections(extraction_result.sections)

    highlights = [h.model_dump() for h in typed_highlights]
    sections = [s.model_dump() for s in typed_sections]

    if not highlights:
        fallback = generate_fallback_highlights(typed_sections)
        if fallback:
            highlights = [h.model_dump() for h in fallback]
            logger.info(
                "job=%s  applied %d fallback highlight(s) from section points",
                job.id,
                len(highlights),
            )

    if not highlights and not sections:
        logger.warning(
            "job=%s  extraction returned no content "
            "(output_mode=%r, raw_llm_output=%.300r)",
            job.id,
            job.output_mode,
            extraction_result.raw_llm_output,
        )

    result_envelope = {
        "job_id": job.id,
        "video": {
            "video_id": video.video_id,
            "title": video.title,
            "channel": video.channel_name,
        },
        "request": {
            # Always display the original user prompt, never the normalized version.
            "prompt": job.user_prompt,
            "asr_engine": job.asr_engine,
            "llm_model": job.llm_model,
            "translation_target": job.translation_target,
        },
        "highlights": highlights,
        "sections": sections,
    }

    existing = get_result_by_job_id(db, job.id)
    if existing is not None:
        db.delete(existing)
        db.commit()

    create_result(
        db,
        job_id=job.id,
        highlights_json=json.dumps(highlights),
        sections_json=json.dumps(sections),
        result_json=json.dumps(result_envelope),
    )


# ---------------------------------------------------------------------------
# full_transcript helpers
# ---------------------------------------------------------------------------


def _all_chunks_as_classified(
    orm_chunks: list,
) -> list[ChunkClassification]:
    """Convert ORM chunk rows to ChunkClassification without LLM calls.

    Used in full_transcript mode where every chunk is treated as relevant
    and classification is skipped entirely.
    """
    return [
        ChunkClassification(
            chunk_db_id=c.id,
            chunk_logical_id=c.chunk_id,
            start_seconds=float(c.start_seconds),
            end_seconds=float(c.end_seconds),
            text=c.text or "",
            translated_text=c.translated_text,
            label="directly_relevant",
            confidence=1.0,
            matched_targets=[],
            reasons=[],
        )
        for c in orm_chunks
    ]
