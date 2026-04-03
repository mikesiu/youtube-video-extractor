You are building a local-first monorepo app called `youtube-video-extractor`.

Goal:
Build a web app that accepts a YouTube URL and a user prompt, then extracts only the information relevant to the prompt from the video. This is not a generic summarizer. It must support:
- YouTube captions when available
- speech-to-text fallback with selectable ASR engines
- optional translation
- prompt-guided filtering of irrelevant content
- highlight-first output
- expandable detailed script with timestamps
- selectable LLM backends

Tech stack:
- Frontend: Next.js 14+, TypeScript, Tailwind, shadcn/ui
- Backend: FastAPI, Python 3.11+, Pydantic, Uvicorn
- Queue/cache: Redis
- Jobs: RQ or Celery
- Database: SQLite for MVP
- Local model serving: Ollama for LLMs
- Audio/video tools: yt-dlp, ffmpeg
- ASR engines:
  - faster-whisper
  - Dolphin ASR
- LLM choices:
  - Qwen2.5-7B-Instruct
  - Llama-3.1-8B-Instruct

Architecture rules:
- Use a provider-based design for ASR and LLM selection
- Keep business logic out of route files
- Use background jobs for transcription and extraction
- Save intermediate artifacts and final results to the database
- All outputs must be traceable back to transcript chunks and timestamps
- Build typed schemas for all request/response payloads
- Make the MVP work locally first

Monorepo structure:
- frontend/
- backend/

Create the project in this order.

PHASE 1 — BACKEND SCAFFOLD
1. Create backend FastAPI app structure:
   - backend/app/main.py
   - backend/app/config.py
   - backend/app/dependencies.py
   - backend/app/core/logging.py
   - backend/app/core/exceptions.py
   - backend/app/api/routes_health.py
   - backend/app/api/routes_videos.py
   - backend/app/api/routes_jobs.py
   - backend/app/api/routes_results.py
   - backend/app/api/routes_models.py
   - backend/app/db/session.py
   - backend/app/db/models.py
   - backend/app/db/schemas.py
   - backend/app/db/crud_videos.py
   - backend/app/db/crud_jobs.py
   - backend/app/db/crud_results.py

2. Add SQLAlchemy models for:
   - videos
   - jobs
   - transcripts
   - transcript_segments
   - transcript_chunks
   - chunk_labels
   - results

3. Add Pydantic request/response schemas for:
   - extraction request
   - job status response
   - result response
   - model list response

4. Implement routes:
   - GET /api/health
   - GET /api/models
   - POST /api/videos/extract
   - GET /api/jobs/{job_id}
   - GET /api/results/{job_id}

5. Implement minimal working backend with placeholder services so endpoints run.

PHASE 2 — YOUTUBE INTAKE
Create these services:
- backend/app/services/youtube/url_parser.py
- backend/app/services/youtube/metadata_service.py
- backend/app/services/youtube/caption_service.py
- backend/app/services/youtube/audio_download_service.py

Implement:
1. URL parser:
   - validate youtube.com and youtu.be URLs
   - extract normalized video_id

2. Metadata service:
   - use yt-dlp first for MVP
   - return title, channel, duration, thumbnail, publish date

3. Caption service:
   - fetch transcript/captions if available
   - normalize into segment list with start/end/text

4. Audio download service:
   - use yt-dlp to download bestaudio
   - convert to wav 16k mono using ffmpeg
   - cache by video_id

PHASE 3 — ASR LAYER
Create:
- backend/app/services/asr/base.py
- backend/app/services/asr/faster_whisper_service.py
- backend/app/services/asr/dolphin_service.py
- backend/app/services/asr/language_detection.py
- backend/app/services/asr/transcript_normalizer.py

Implement a common provider interface:
- transcribe(audio_path, language=None, task='transcribe'|'translate')

Implement:
1. faster-whisper provider
2. Dolphin provider
3. transcript normalizer that converts all transcript outputs into:
   {
     "segment_id": "...",
     "start": float,
     "end": float,
     "text": "...",
     "language": "...",
     "speaker": null,
     "source": "..."
   }

Add ASR registry:
- faster_whisper
- dolphin

PHASE 4 — TRANSCRIPT PROCESSING
Create:
- backend/app/services/transcript/chunker.py
- backend/app/services/transcript/merger.py
- backend/app/services/transcript/aligner.py
- backend/app/services/transcript/transcript_repository.py
- backend/app/utils/timecode.py
- backend/app/utils/text.py
- backend/app/utils/file_paths.py
- backend/app/utils/ffmpeg.py

Implement:
1. Segment merger
2. Chunker that produces chunks of roughly 30–90 seconds or 400–1200 chars
3. Parallel storage of:
   - original transcript text
   - translated text if applicable
4. Utility to render hh:mm:ss timestamps

PHASE 5 — LLM LAYER
Create:
- backend/app/services/llm/base.py
- backend/app/services/llm/ollama_client.py
- backend/app/services/llm/prompt_templates.py
- backend/app/services/llm/classification_service.py
- backend/app/services/llm/extraction_service.py
- backend/app/services/llm/section_builder.py
- backend/app/services/llm/answer_renderer.py

Implement LLM registry:
- qwen2.5-7b-instruct
- llama3.1-8b-instruct

Ollama model names should be configurable in config.

Prompting behavior:
1. Prompt analyzer:
   - infer exact extraction targets
   - return structured JSON
2. Chunk classifier:
   - classify each chunk as directly_relevant, partially_relevant, filler, sponsor, intro_outro, unrelated
   - identify which user targets it matches
3. Final extractor:
   - generate highlights
   - generate detailed sections
   - attach supporting script snippets
   - must not behave like a generic summary model

All LLM outputs should be structured JSON.

PHASE 6 — RETRIEVAL LAYER
Create:
- backend/app/services/retrieval/keyword_retriever.py
- backend/app/services/retrieval/embedding_retriever.py
- backend/app/services/retrieval/reranker.py

For MVP:
1. Implement keyword-based retrieval first
2. Make embedding retrieval optional and easy to disable
3. Retrieve top-k chunks relevant to the prompt before classification
4. Then classify/rerank them with the selected LLM

PHASE 7 — JOB SYSTEM
Create:
- backend/app/services/jobs/task_dispatcher.py
- backend/app/services/jobs/worker_tasks.py
- backend/app/services/jobs/progress_tracker.py

Implement background job pipeline:
1. validate request
2. parse video ID
3. fetch metadata
4. get transcript:
   - if transcript_source == youtube_captions, force captions
   - if transcript_source == stt, force selected ASR
   - if transcript_source == auto, try captions then fallback to selected ASR
5. optional translation
6. normalize transcript
7. chunk transcript
8. analyze prompt
9. retrieve candidate chunks
10. classify chunks
11. generate final result
12. persist results
13. update job status at each stage

Expose progress for frontend polling.

PHASE 8 — FRONTEND SCAFFOLD
Create Next.js app with:
- app/page.tsx
- app/history/page.tsx
- components/
- lib/api.ts
- lib/types.ts

Main page must include:
- YouTube URL input
- prompt textarea
- transcript source selector:
  - Auto
  - YouTube captions
  - Speech-to-text
- ASR selector:
  - faster-whisper
  - Dolphin ASR
- translation selector
- LLM selector:
  - Qwen2.5-7B-Instruct
  - Llama-3.1-8B-Instruct
- output mode:
  - Highlights first
  - Full detail
- noise filter selector:
  - Low
  - Medium
  - Aggressive
- checkboxes:
  - Show timestamps
  - Show evidence script
  - Preserve original transcript

When submitted:
- call POST /api/videos/extract
- poll GET /api/jobs/{job_id}
- display progress stages

PHASE 9 — RESULTS UI
Build result screen components:
- VideoMetadataCard
- HighlightSummaryCard
- SectionResults
- SupportingScriptPanel
- TranscriptViewer
- JobProgressPanel

Requirements:
- show highlights first
- allow expanding each section for detailed bullets
- allow expanding supporting script with timestamps
- render original and translated transcript if available
- support rerun with different prompt or model later

PHASE 10 — HISTORY AND EXPORT
Add history page:
- list recent jobs
- list status
- reopen results

Add exporters:
- JSON export
- Markdown export
- leave PDF exporter scaffolded but optional for MVP

DATABASE SCHEMA
Implement tables:
1. videos
   - id
   - video_id
   - source_url
   - title
   - channel_name
   - duration_seconds
   - thumbnail_url
   - published_at
   - created_at

2. jobs
   - id
   - video_id
   - status
   - transcript_source_mode
   - asr_engine
   - llm_model
   - translation_target
   - user_prompt
   - output_mode
   - noise_filter_level
   - created_at
   - updated_at
   - error_message

3. transcripts
   - id
   - video_id
   - source_type
   - source_language
   - target_language
   - raw_text
   - created_at

4. transcript_segments
   - id
   - transcript_id
   - segment_id
   - start_seconds
   - end_seconds
   - text
   - translated_text
   - speaker
   - source_label

5. transcript_chunks
   - id
   - transcript_id
   - chunk_id
   - start_seconds
   - end_seconds
   - text
   - translated_text
   - embedding_vector nullable

6. chunk_labels
   - id
   - job_id
   - chunk_id
   - label
   - confidence
   - matched_targets_json
   - reasons_json

7. results
   - id
   - job_id
   - highlights_json
   - sections_json
   - result_json
   - created_at

API CONTRACTS
POST /api/videos/extract request:
{
  "youtube_url": "https://www.youtube.com/watch?v=abc123",
  "prompt": "Extract all advice on creating guitar chords",
  "transcript_source": "auto",
  "asr_engine": "faster_whisper",
  "llm_model": "qwen2.5-7b-instruct",
  "translation_target": null,
  "output_mode": "highlights_first",
  "noise_filter_level": "medium",
  "show_evidence": true,
  "preserve_original_transcript": true
}

GET /api/models response:
{
  "asr": ["faster_whisper", "dolphin"],
  "llm": ["qwen2.5-7b-instruct", "llama3.1-8b-instruct"]
}

FINAL RESULT SHAPE
Return final result JSON like:
{
  "job_id": "job_123",
  "video": {
    "video_id": "abc123",
    "title": "How to build chords",
    "channel": "Example Music"
  },
  "request": {
    "prompt": "Extract all advice on creating guitar chords",
    "asr_engine": "faster_whisper",
    "llm_model": "qwen2.5-7b-instruct",
    "translation_target": "en"
  },
  "highlights": [
    {
      "title": "Choose the song key first",
      "timestamp": "02:31",
      "summary": "The speaker says to identify the tonal center before building chord shapes.",
      "chunk_ids": ["chunk_004"]
    }
  ],
  "sections": [
    {
      "title": "Finding the key",
      "points": [
        {
          "timestamp": "02:31",
          "detail": "Start by finding the tonal center of the melody before assigning chords."
        }
      ],
      "supporting_script": [
        {
          "timestamp_start": "02:31",
          "timestamp_end": "02:50",
          "text": "Before you build the chord progression, first listen for the home note..."
        }
      ]
    }
  ]
}

IMPORTANT IMPLEMENTATION RULES
- Do not collapse the whole transcript into one summary
- Always preserve timestamped evidence
- Use only relevant transcript chunks for the final extraction
- Keep source transcript and translated transcript separate
- Make providers swappable
- Keep code clean and typed
- Add TODO comments only where future work is genuinely needed
- Make the app runnable locally with clear setup instructions

DELIVERABLES
1. Working monorepo scaffold
2. Backend API with job pipeline
3. Frontend UI for submitting and viewing jobs
4. ASR provider selection
5. LLM selection
6. Prompt-guided extraction pipeline
7. README with setup steps
8. Example .env file
9. Basic tests for parser, chunker, and route health