"""Caption-first transcription orchestration (M1)."""

from __future__ import annotations

import logging
import shutil
import subprocess
import uuid
from pathlib import Path

from ...config import get_settings
from ...db import crud_jobs
from ...db.session import SessionLocal
from ...services.jobs.progress_tracker import ProgressTracker
from ...services.youtube.url_parser import InvalidYouTubeURLError, parse_youtube_url
from ..asr.base import TranscriptSegment
from ..asr.whisperx_service import WhisperXAsrProvider
from .vtt_parser import parse_vtt
from .youtube_media import (
    download_audio_best,
    fetch_video_info,
    try_download_english_vtt,
)

logger = logging.getLogger(__name__)


def run_transcription_job(job_id: str) -> None:
    settings = get_settings()
    db = SessionLocal()
    tracker = ProgressTracker(job_id, db)
    work_root = Path(settings.audio_cache_dir) / job_id
    try:
        job = crud_jobs.get_transcription_job(db, job_id)
        if job is None:
            logger.error("transcription job not found: %s", job_id)
            return
        video = job.video
        if video is None:
            tracker.fail("video missing for job")
            return

        tracker.set_stage("validating")
        parsed = parse_youtube_url(video.source_url)

        tracker.set_stage("fetching_metadata")
        info = fetch_video_info(parsed.normalized_url)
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
        cap_dir = work_root / "captions"
        segments: list[TranscriptSegment] = []
        source = "youtube_captions"
        lang: str | None = info.get("language")

        vtt_path = try_download_english_vtt(parsed.normalized_url, cap_dir)
        if vtt_path and vtt_path.is_file():
            text = vtt_path.read_text(encoding="utf-8", errors="ignore")
            cues = parse_vtt(text)
            if cues:
                for i, c in enumerate(cues):
                    segments.append(
                        TranscriptSegment(
                            segment_id=f"cap-{i}",
                            start=c.start,
                            end=c.end,
                            text=c.text,
                            language=(lang or "en"),
                            speaker=None,
                            source="youtube_captions",
                        )
                    )

        if not segments:
            source = "whisperx"
            audio_dir = work_root / "audio"
            raw_audio = download_audio_best(parsed.normalized_url, audio_dir)
            wav_path = work_root / "normalized" / f"{uuid.uuid4().hex}.wav"
            _ffmpeg_to_16k_mono_wav(raw_audio, wav_path)
            provider = WhisperXAsrProvider()
            segments = provider.transcribe(wav_path, language=None)
            lang = segments[0].language if segments else None

        tracker.set_stage("normalizing")

        tracker.set_stage("persisting_transcript")
        rows = [
            (s.segment_id, s.start, s.end, s.text, s.source) for s in segments
        ]
        transcript = crud_jobs.create_transcript_with_segments(
            db,
            video_pk=video.id,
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
    except InvalidYouTubeURLError as exc:
        tracker.fail(f"invalid url: {exc}")
    except subprocess.CalledProcessError as exc:
        logger.exception("ffmpeg failed job=%s", job_id)
        err = (exc.stderr or exc.stdout or str(exc))[:2000]
        tracker.fail(f"ffmpeg error: {err}")
    except Exception as exc:
        logger.exception("transcription failed job=%s", job_id)
        tracker.fail(str(exc))
    finally:
        shutil.rmtree(work_root, ignore_errors=True)
        db.close()


def _ffmpeg_to_16k_mono_wav(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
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
    subprocess.run(cmd, check=True, capture_output=True, text=True)
