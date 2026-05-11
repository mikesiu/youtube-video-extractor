"""Caption-first transcription orchestration (M1); uploads and chunked ASR."""

from __future__ import annotations

import logging
import shutil
import subprocess
import time
import uuid
from pathlib import Path

from ...config import get_settings
from ...db import crud_jobs
from ...db.session import SessionLocal
from ...services.jobs.progress_tracker import ProgressTracker
from ...services.youtube.caption_service import fetch_captions_from_info
from ...services.youtube.url_parser import InvalidYouTubeURLError, parse_youtube_url
from ..asr.base import TranscriptSegment
from .chunked_asr import transcribe_wav_maybe_chunked
from .media_probe import probe_media_duration_seconds
from .pipeline_timer import PipelineTimer
from .youtube_media import download_audio_best, fetch_video_info

logger = logging.getLogger(__name__)


def _upload_media_path(cache_dir: Path, video_pk: str) -> Path | None:
    base = cache_dir / "uploads" / video_pk
    if not base.is_dir():
        return None
    for p in sorted(base.glob("source.*")):
        if p.is_file():
            return p
    return None


def run_transcription_job(job_id: str) -> None:
    settings = get_settings()
    db = SessionLocal()
    tracker = ProgressTracker(job_id, db)
    work_root = Path(settings.audio_cache_dir) / job_id
    timer: PipelineTimer | None = None
    try:
        job = crud_jobs.get_transcription_job(db, job_id)
        if job is None:
            logger.error("transcription job not found: %s", job_id)
            return
        video = job.video
        if video is None:
            tracker.fail("video missing for job")
            return

        asr_engine = (job.asr_engine or "whisperx").strip().lower()
        kind = (video.source_kind or "youtube").strip().lower()

        if kind == "upload":
            _run_upload_pipeline(
                db,
                job_id,
                video,
                asr_engine,
                work_root,
                settings,
                tracker,
            )
            return

        _run_youtube_pipeline(
            db,
            job_id,
            video,
            asr_engine,
            work_root,
            settings,
            tracker,
        )
    except InvalidYouTubeURLError as exc:
        if timer:
            timer.mark("failed_invalid_url", error=str(exc)[:200])
        tracker.fail(f"invalid url: {exc}")
    except subprocess.CalledProcessError as exc:
        if timer:
            timer.mark("failed_ffmpeg", error=str(exc)[:120])
        logger.exception("ffmpeg failed job=%s", job_id)
        err = (exc.stderr or exc.stdout or str(exc))[:2000]
        tracker.fail(f"ffmpeg error: {err}")
    except Exception as exc:
        if timer:
            timer.mark("failed_exception", error_type=type(exc).__name__)
        logger.exception("transcription failed job=%s", job_id)
        tracker.fail(str(exc))
    finally:
        shutil.rmtree(work_root, ignore_errors=True)
        db.close()


def _run_upload_pipeline(
    db,
    job_id: str,
    video,
    asr_engine: str,
    work_root: Path,
    settings,
    tracker: ProgressTracker,
) -> None:
    cache = Path(settings.audio_cache_dir)
    timer = PipelineTimer(job_id, video.video_id, asr_engine=asr_engine)
    timer.mark("validated_upload", source_url=video.source_url[:120])

    tracker.set_stage("fetching_metadata")
    media_path = _upload_media_path(cache, video.id)
    if media_path is None or not media_path.is_file():
        tracker.fail("upload file missing or expired")
        return

    duration = probe_media_duration_seconds(media_path)
    dur_int = int(round(duration)) if duration is not None else None
    crud_jobs.update_video_metadata(
        db,
        video.id,
        title=video.title,
        channel_name=None,
        duration_seconds=dur_int,
        thumbnail_url=None,
    )
    db.refresh(video)
    timer.mark("metadata_probed", duration_s=duration)

    tracker.set_stage("fetching_transcript")
    work_root.mkdir(parents=True, exist_ok=True)
    source = asr_engine if asr_engine in ("whisperx", "sensevoice") else "whisperx"
    timer.mark("asr_branch_start", transcript_source=source)

    wav_path = work_root / "normalized" / f"{uuid.uuid4().hex}.wav"
    _ffmpeg_to_16k_mono_wav(media_path, wav_path)
    timer.mark("ffmpeg_normalize_done", wav=str(wav_path.name))

    def _on_chunk(i: int, n: int) -> None:
        tracker.set_asr_chunk_progress(i, n)

    segments, lang = transcribe_wav_maybe_chunked(
        asr_engine,
        wav_path,
        max_single_duration_s=settings.asr_max_wav_duration_seconds,
        chunk_duration_s=settings.asr_chunk_duration_seconds,
        language=None,
        work_dir=work_root / "asr_chunks",
        on_chunk=_on_chunk,
    )
    timer.mark(
        "asr_complete",
        segment_count=len(segments),
        transcript_source=source,
    )

    _persist_and_finalize(
        db,
        job_id,
        video.id,
        segments,
        lang,
        source,
        tracker,
        timer,
    )

    upload_dir = cache / "uploads" / video.id
    shutil.rmtree(upload_dir, ignore_errors=True)
    timer.mark("upload_staging_removed", upload_dir=str(upload_dir))


def _run_youtube_pipeline(
    db,
    job_id: str,
    video,
    asr_engine: str,
    work_root: Path,
    settings,
    tracker: ProgressTracker,
) -> None:
    tracker.set_stage("validating")
    parsed = parse_youtube_url(video.source_url)
    timer = PipelineTimer(
        job_id,
        parsed.video_id,
        asr_engine=asr_engine,
    )
    timer.mark("validated_url", source_url=video.source_url[:120])

    tracker.set_stage("fetching_metadata")
    info = fetch_video_info(parsed.normalized_url)
    timer.mark(
        "metadata_fetched",
        duration_s=info.get("duration"),
        declared_language=info.get("language"),
        manual_sub_langs=len((info.get("subtitles") or {})),
        auto_sub_langs=len((info.get("automatic_captions") or {})),
    )
    crud_jobs.update_video_metadata(
        db,
        video.id,
        title=info.get("title"),
        channel_name=info.get("uploader") or info.get("channel"),
        duration_seconds=info.get("duration"),
        thumbnail_url=info.get("thumbnail"),
    )
    db.refresh(video)

    tracker.set_stage("fetching_transcript")
    work_root.mkdir(parents=True, exist_ok=True)
    segments: list[TranscriptSegment] = []
    source = "youtube_captions"
    lang: str | None = info.get("language")

    caption_segments = fetch_captions_from_info(
        info, parsed.video_id, video_language=lang
    )
    timer.mark(
        "captions_attempted",
        caption_segment_count=len(caption_segments),
    )
    if not caption_segments:
        logger.warning(
            "transcription_no_native_captions job=%s video_id=%s "
            "manual_sub_langs=%s auto_sub_langs=%s — using ASR (%s)",
            job_id,
            parsed.video_id,
            len((info.get("subtitles") or {})),
            len((info.get("automatic_captions") or {})),
            asr_engine,
        )
    if caption_segments:
        segments = [
            TranscriptSegment(
                segment_id=cs.segment_id,
                start=cs.start,
                end=cs.end,
                text=cs.text,
                language=cs.language,
                speaker=None,
                source="youtube_captions",
            )
            for cs in caption_segments
        ]
        lang = segments[0].language if segments else lang
        timer.mark(
            "captions_used_short_circuit",
            transcript_source="youtube_captions",
            segment_count=len(segments),
        )

    if not segments:
        source = (
            asr_engine if asr_engine in ("whisperx", "sensevoice") else "whisperx"
        )
        audio_dir = work_root / "audio"
        timer.mark("asr_branch_start", transcript_source=source)
        raw_audio = download_audio_best(parsed.normalized_url, audio_dir)
        timer.mark(
            "audio_downloaded",
            raw_audio=str(raw_audio.name),
            raw_suffix=raw_audio.suffix,
        )
        wav_path = work_root / "normalized" / f"{uuid.uuid4().hex}.wav"
        _ffmpeg_to_16k_mono_wav(raw_audio, wav_path)
        timer.mark("ffmpeg_normalize_done", wav=str(wav_path.name))

        def _on_chunk(i: int, n: int) -> None:
            tracker.set_asr_chunk_progress(i, n)

        segments, lang = transcribe_wav_maybe_chunked(
            asr_engine,
            wav_path,
            max_single_duration_s=settings.asr_max_wav_duration_seconds,
            chunk_duration_s=settings.asr_chunk_duration_seconds,
            language=None,
            work_dir=work_root / "asr_chunks",
            on_chunk=_on_chunk,
        )
        timer.mark(
            "asr_complete",
            segment_count=len(segments),
            transcript_source=source,
        )
        lang = segments[0].language if segments else lang

    _persist_and_finalize(
        db,
        job_id,
        video.id,
        segments,
        lang,
        source,
        tracker,
        timer,
    )


def _persist_and_finalize(
    db,
    job_id: str,
    video_pk: str,
    segments: list[TranscriptSegment],
    lang: str | None,
    source: str,
    tracker: ProgressTracker,
    timer: PipelineTimer,
) -> None:
    tracker.set_stage("normalizing")
    timer.mark("normalizing_stage")

    tracker.set_stage("persisting_transcript")
    rows = [(s.segment_id, s.start, s.end, s.text, s.source) for s in segments]
    transcript = crud_jobs.create_transcript_with_segments(
        db,
        video_pk=video_pk,
        source_type=source,
        source_language=lang,
        segments=rows,
    )
    crud_jobs.finalize_transcription_job(
        db,
        job_id,
        transcript_id=transcript.id,
        source=source,
        language=lang,
    )
    timer.mark("job_complete", transcript_id=transcript.id, source=source)


def _ffmpeg_to_16k_mono_wav(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(src),
        "-ar",
        "16000",
        "-ac",
        "1",
        "-c:a",
        "pcm_s16le",
        str(dst),
    ]
    subprocess.run(
        cmd,
        check=True,
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
    )
    logger.info(
        "ffmpeg_normalize_ok src=%s dst=%s elapsed_s=%.2f",
        src.name,
        dst.name,
        time.perf_counter() - t0,
    )
