"""Unit tests for ProgressTracker (M1 transcription stages)."""

from unittest.mock import MagicMock, patch

import pytest

from app.services.jobs.progress_tracker import ProgressTracker, _STAGE_MAP


class TestStageMap:
    def test_m1_stages_are_defined(self):
        expected = {
            "validating",
            "fetching_metadata",
            "fetching_transcript",
            "transcribing",
            "normalizing",
            "persisting_transcript",
        }
        assert set(_STAGE_MAP.keys()) == expected

    def test_progress_pct_is_monotonically_increasing(self):
        pcts = [pct for _, pct in _STAGE_MAP.values()]
        assert pcts == sorted(pcts), "progress_pct values must be monotonically increasing"

    def test_all_stages_use_running_status(self):
        for stage, (status, _) in _STAGE_MAP.items():
            assert status == "running", f"{stage!r} should have status 'running'"


class TestProgressTrackerSetStage:
    def test_set_stage_calls_update_job_status_with_correct_args(self):
        mock_db = MagicMock()
        with patch("app.services.jobs.progress_tracker.crud_jobs") as mock_crud:
            tracker = ProgressTracker("job-abc", mock_db)
            tracker.set_stage("validating")

        mock_crud.update_job_status.assert_called_once_with(
            mock_db,
            "job-abc",
            status="running",
            stage="validating",
            progress_pct=5,
        )

    def test_unknown_stage_defaults_to_running_pct_0(self):
        mock_db = MagicMock()
        with patch("app.services.jobs.progress_tracker.crud_jobs") as mock_crud:
            tracker = ProgressTracker("job-1", mock_db)
            tracker.set_stage("totally_unknown_stage")

        mock_crud.update_job_status.assert_called_once_with(
            mock_db,
            "job-1",
            status="running",
            stage="totally_unknown_stage",
            progress_pct=0,
        )


class TestProgressTrackerFail:
    def test_fail_calls_update_job_status_with_failed(self):
        mock_db = MagicMock()
        with patch("app.services.jobs.progress_tracker.crud_jobs") as mock_crud:
            tracker = ProgressTracker("job-1", mock_db)
            tracker.fail("something went wrong")

        mock_crud.update_job_status.assert_called_once_with(
            mock_db,
            "job-1",
            status="failed",
            error_message="something went wrong",
        )


class TestProgressTrackerWarn:
    def test_warn_calls_update_job_warning(self):
        mock_db = MagicMock()
        with patch("app.services.jobs.progress_tracker.crud_jobs") as mock_crud:
            tracker = ProgressTracker("job-1", mock_db)
            tracker.warn("caption timing approximate")

        mock_crud.update_job_warning.assert_called_once_with(
            mock_db, "job-1", "caption timing approximate"
        )
