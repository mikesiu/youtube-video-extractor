"""Unit tests for ProgressTracker."""

from unittest.mock import MagicMock, call, patch

import pytest

from app.services.jobs.progress_tracker import ProgressTracker, _STAGE_MAP


class TestStageMap:
    def test_all_13_stages_are_defined(self):
        expected = {
            "validating", "parsing_video_id", "fetching_metadata",
            "fetching_transcript", "normalizing", "merging", "chunking",
            "persisting_transcript", "analyzing_prompt", "retrieving_chunks",
            "classifying_chunks", "generating_result", "persisting_result",
        }
        assert set(_STAGE_MAP.keys()) == expected

    def test_progress_pct_is_monotonically_increasing(self):
        pcts = [pct for _, pct in _STAGE_MAP.values()]
        assert pcts == sorted(pcts), "progress_pct values must be monotonically increasing"

    def test_final_stage_sets_completed_and_100(self):
        status, pct = _STAGE_MAP["persisting_result"]
        assert status == "completed"
        assert pct == 100

    def test_intermediate_stages_set_processing(self):
        for stage, (status, _) in _STAGE_MAP.items():
            if stage != "persisting_result":
                assert status == "processing", f"{stage!r} should have status 'processing'"

    def test_first_stage_pct_is_5(self):
        assert _STAGE_MAP["validating"][1] == 5

    def test_classifying_chunks_pct_is_80(self):
        # LLM classification can be slow — ensure it has enough visual weight
        assert _STAGE_MAP["classifying_chunks"][1] == 80


class TestProgressTrackerSetStage:
    def test_set_stage_calls_update_job_status_with_correct_args(self):
        mock_db = MagicMock()
        with patch("app.services.jobs.progress_tracker.crud_jobs") as mock_crud:
            tracker = ProgressTracker("job-abc", mock_db)
            tracker.set_stage("validating")

        mock_crud.update_job_status.assert_called_once_with(
            mock_db,
            "job-abc",
            status="processing",
            stage="validating",
            progress_pct=5,
        )

    def test_set_stage_persisting_result_sends_completed(self):
        mock_db = MagicMock()
        with patch("app.services.jobs.progress_tracker.crud_jobs") as mock_crud:
            tracker = ProgressTracker("job-xyz", mock_db)
            tracker.set_stage("persisting_result")

        mock_crud.update_job_status.assert_called_once_with(
            mock_db,
            "job-xyz",
            status="completed",
            stage="persisting_result",
            progress_pct=100,
        )

    def test_unknown_stage_defaults_to_processing_pct_0(self):
        mock_db = MagicMock()
        with patch("app.services.jobs.progress_tracker.crud_jobs") as mock_crud:
            tracker = ProgressTracker("job-1", mock_db)
            tracker.set_stage("totally_unknown_stage")

        mock_crud.update_job_status.assert_called_once_with(
            mock_db,
            "job-1",
            status="processing",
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
            tracker.warn("translation skipped")

        mock_crud.update_job_warning.assert_called_once_with(
            mock_db, "job-1", "translation skipped"
        )
