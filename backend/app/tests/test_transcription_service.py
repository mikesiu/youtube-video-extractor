from pathlib import Path
from unittest.mock import MagicMock, patch

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.db.models import Transcript, TranscriptionJob, Video
from app.db.session import Base
from app.services.asr.base import TranscriptSegment
from app.services.transcription import transcription_service


def _memory_session_factory():
    eng = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(eng)
    return sessionmaker(autocommit=False, autoflush=False, bind=eng)


def test_run_job_caption_path_persists_segments(tmp_path: Path):
    vtt_file = tmp_path / "subs.vtt"
    vtt_file.write_text(
        """WEBVTT

00:00:01.000 --> 00:00:03.000
Hello world.
""",
        encoding="utf-8",
    )

    Sess = _memory_session_factory()
    db = Sess()
    v = Video(
        id="vid-1",
        video_id="dQw4w9WgXcQ",
        source_url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
    )
    db.add(v)
    db.commit()
    job = TranscriptionJob(id="job-1", video_id=v.id, status="queued")
    db.add(job)
    db.commit()
    db.close()

    with patch.object(transcription_service, "SessionLocal", Sess):
        with patch.object(
            transcription_service,
            "fetch_video_info",
            return_value={
                "title": "T",
                "uploader": "U",
                "duration": 10,
                "thumbnail": "http://x",
                "language": "en",
            },
        ), patch.object(
            transcription_service,
            "try_download_english_vtt",
            return_value=vtt_file,
        ), patch.object(transcription_service.shutil, "rmtree"):
            transcription_service.run_transcription_job("job-1")

    db = Sess()
    job2 = db.query(TranscriptionJob).filter_by(id="job-1").one()
    assert job2.status == "ready"
    assert job2.source == "youtube_captions"
    assert job2.transcript_id is not None
    tr = db.query(Transcript).filter_by(id=job2.transcript_id).one()
    assert len(tr.segments) >= 1
    assert "Hello" in tr.segments[0].text
    db.close()


def test_whisperx_path_invokes_provider(tmp_path: Path):
    Sess = _memory_session_factory()
    db = Sess()
    v = Video(
        id="vid-2",
        video_id="jNQXAC9IVRw",
        source_url="https://www.youtube.com/watch?v=jNQXAC9IVRw",
    )
    db.add(v)
    db.commit()
    job = TranscriptionJob(id="job-2", video_id=v.id, status="queued")
    db.add(job)
    db.commit()
    db.close()

    fake_seg = TranscriptSegment(
        segment_id="1",
        start=0.0,
        end=1.0,
        text="hi",
        language="en",
        speaker=None,
        source="whisperx",
    )
    raw_audio = tmp_path / "raw.m4a"
    raw_audio.write_bytes(b"x")

    with patch.object(transcription_service, "SessionLocal", Sess):
        with patch.object(
            transcription_service,
            "fetch_video_info",
            return_value={"title": "T", "duration": 10, "language": "en"},
        ), patch.object(
            transcription_service,
            "try_download_english_vtt",
            return_value=None,
        ), patch.object(
            transcription_service,
            "download_audio_best",
            return_value=raw_audio,
        ), patch.object(
            transcription_service,
            "_ffmpeg_to_16k_mono_wav",
        ) as mock_ff, patch.object(
            transcription_service,
            "WhisperXAsrProvider",
        ) as MockProv, patch.object(transcription_service.shutil, "rmtree"):
            mock_ff.return_value = None
            MockProv.return_value.transcribe.return_value = [fake_seg]
            transcription_service.run_transcription_job("job-2")

    db = Sess()
    job2 = db.query(TranscriptionJob).filter_by(id="job-2").one()
    assert job2.status == "ready"
    assert job2.source == "whisperx"
    MockProv.return_value.transcribe.assert_called_once()
    db.close()
