from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.db.models import Transcript, TranscriptionJob, Video
from app.db.session import Base
from app.services.asr.base import TranscriptSegment
from app.services.transcription import transcription_service
from app.services.youtube.caption_service import CaptionSegment


def _memory_session_factory():
    eng = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(eng)
    return sessionmaker(autocommit=False, autoflush=False, bind=eng)


def test_run_job_caption_path_persists_segments(tmp_path: Path):
    cap = [
        CaptionSegment(
            segment_id="seg_00001",
            start=1.0,
            end=3.0,
            text="Hello world.",
            language="en",
        )
    ]

    Sess = _memory_session_factory()
    db = Sess()
    v = Video(
        id="vid-1",
        video_id="dQw4w9WgXcQ",
        source_url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
    )
    db.add(v)
    db.commit()
    job = TranscriptionJob(id="job-1", video_id=v.id, status="queued", asr_engine="whisperx")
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
            "fetch_captions_from_info",
            return_value=cap,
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


def test_run_job_caption_path_skips_audio_download(tmp_path: Path):
    cap = [
        CaptionSegment(
            segment_id="s1",
            start=0.0,
            end=1.0,
            text="你好",
            language="zh",
        )
    ]

    Sess = _memory_session_factory()
    db = Sess()
    v = Video(
        id="vid-cn",
        video_id="abc12345678",
        source_url="https://www.youtube.com/watch?v=abc12345678",
    )
    db.add(v)
    db.commit()
    job = TranscriptionJob(id="job-cn", video_id=v.id, status="queued", asr_engine="whisperx")
    db.add(job)
    db.commit()
    db.close()

    with patch.object(transcription_service, "SessionLocal", Sess):
        with patch.object(
            transcription_service,
            "fetch_video_info",
            return_value={
                "title": "T",
                "duration": 10,
                "language": "zh",
            },
        ), patch.object(
            transcription_service,
            "fetch_captions_from_info",
            return_value=cap,
        ), patch.object(
            transcription_service,
            "download_audio_best",
        ) as mock_audio, patch.object(transcription_service.shutil, "rmtree"):
            transcription_service.run_transcription_job("job-cn")

    mock_audio.assert_not_called()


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
    job = TranscriptionJob(id="job-2", video_id=v.id, status="queued", asr_engine="whisperx")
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
            "fetch_captions_from_info",
            return_value=[],
        ), patch.object(
            transcription_service,
            "download_audio_best",
            return_value=raw_audio,
        ), patch.object(
            transcription_service,
            "_ffmpeg_to_16k_mono_wav",
        ) as mock_ff, patch.object(
            transcription_service,
            "transcribe_wav_maybe_chunked",
        ) as mock_tx, patch.object(transcription_service.shutil, "rmtree"):
            mock_ff.return_value = None
            mock_tx.return_value = ([fake_seg], "en")
            transcription_service.run_transcription_job("job-2")

    db = Sess()
    job2 = db.query(TranscriptionJob).filter_by(id="job-2").one()
    assert job2.status == "ready"
    assert job2.source == "whisperx"
    mock_tx.assert_called_once()
    assert mock_tx.call_args[0][0] == "whisperx"
    db.close()


def test_sensevoice_path_invokes_provider(tmp_path: Path):
    Sess = _memory_session_factory()
    db = Sess()
    v = Video(
        id="vid-3",
        video_id="jNQXAC9IVRw",
        source_url="https://www.youtube.com/watch?v=jNQXAC9IVRw",
    )
    db.add(v)
    db.commit()
    job = TranscriptionJob(id="job-3", video_id=v.id, status="queued", asr_engine="sensevoice")
    db.add(job)
    db.commit()
    db.close()

    fake_seg = TranscriptSegment(
        segment_id="1",
        start=0.0,
        end=1.0,
        text="nei hou",
        language="yue",
        speaker=None,
        source="sensevoice",
    )
    raw_audio = tmp_path / "raw.m4a"
    raw_audio.write_bytes(b"x")

    with patch.object(transcription_service, "SessionLocal", Sess):
        with patch.object(
            transcription_service,
            "fetch_video_info",
            return_value={"title": "T", "duration": 10, "language": "yue"},
        ), patch.object(
            transcription_service,
            "fetch_captions_from_info",
            return_value=[],
        ), patch.object(
            transcription_service,
            "download_audio_best",
            return_value=raw_audio,
        ), patch.object(
            transcription_service,
            "_ffmpeg_to_16k_mono_wav",
        ) as mock_ff, patch.object(
            transcription_service,
            "transcribe_wav_maybe_chunked",
        ) as mock_tx, patch.object(transcription_service.shutil, "rmtree"):
            mock_ff.return_value = None
            mock_tx.return_value = ([fake_seg], "yue")
            transcription_service.run_transcription_job("job-3")

    db = Sess()
    job3 = db.query(TranscriptionJob).filter_by(id="job-3").one()
    assert job3.status == "ready"
    assert job3.source == "sensevoice"
    mock_tx.assert_called_once()
    assert mock_tx.call_args[0][0] == "sensevoice"
    db.close()


def test_run_upload_job_invokes_chunked_asr(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    cache.mkdir()
    upload_dir = cache / "uploads" / "vid-up"
    upload_dir.mkdir(parents=True)
    (upload_dir / "source.mp4").write_bytes(b"fake-mp4-bytes")

    Sess = _memory_session_factory()
    db = Sess()
    v = Video(
        id="vid-up",
        video_id="upload_deadbeef",
        source_kind="upload",
        source_url="upload://vid-up",
        title="clip.mp4",
    )
    db.add(v)
    db.commit()
    job = TranscriptionJob(
        id="job-up", video_id=v.id, status="queued", asr_engine="whisperx"
    )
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
    settings = SimpleNamespace(
        audio_cache_dir=str(cache),
        asr_max_wav_duration_seconds=600.0,
        asr_chunk_duration_seconds=600.0,
    )

    with patch.object(transcription_service, "SessionLocal", Sess):
        with patch.object(
            transcription_service, "get_settings", return_value=settings
        ), patch.object(
            transcription_service,
            "_ffmpeg_to_16k_mono_wav",
        ) as mock_ff, patch.object(
            transcription_service,
            "transcribe_wav_maybe_chunked",
        ) as mock_tx, patch.object(
            transcription_service, "probe_media_duration_seconds", return_value=60.0
        ), patch.object(transcription_service.shutil, "rmtree") as mock_rm:
            mock_ff.return_value = None
            mock_tx.return_value = ([fake_seg], "en")
            transcription_service.run_transcription_job("job-up")

    db = Sess()
    job2 = db.query(TranscriptionJob).filter_by(id="job-up").one()
    assert job2.status == "ready"
    assert job2.source == "whisperx"
    mock_tx.assert_called_once()
    upload_removed = any(
        len(call.args) > 0 and Path(call.args[0]) == upload_dir
        for call in mock_rm.call_args_list
    )
    assert upload_removed
    db.close()
