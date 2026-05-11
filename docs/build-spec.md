# youtube-video-extractor — Build Spec

This is the source of truth for the project. If anything in `CLAUDE.md`, `README.md`, or the `.cursor/rules/` files conflicts with this document, this document wins.

## Goal

Build a local-first web app that:

1. Accepts a YouTube URL.
2. Produces a timestamped transcript using YouTube captions when available, otherwise WhisperX speech-to-text with VAD.
3. Displays the full transcript with timestamps to the user.
4. Lets the user request, on demand, either:
   - a comprehensive summary of the transcript, or
   - a bounded answer to a specific question over the transcript.
5. Lets the user select the LLM that powers steps 4a and 4b — local Ollama models or BYOK OpenAI.

Output is grounded in the transcript with `[hh:mm:ss]` timestamps preserved. Q&A refuses out-of-scope questions verbatim. The app is not a real-time transcription tool and is not a generic web summarizer.

## Tech stack

- Frontend: Next.js 14+, TypeScript, Tailwind, shadcn/ui
- Backend: FastAPI, Python 3.11+, Pydantic, Uvicorn
- Queue/cache: Redis + RQ for async transcription jobs
- Database: SQLite for MVP
- ASR: `whisperx` with Voice Activity Detection (VAD)
- Local LLM serving: Ollama (`qwen2.5-7b-instruct`, `llama3.1-8b-instruct`)
- Cloud LLM: OpenAI (BYOK; key supplied per request, never persisted)
- Audio/video tools: `yt-dlp`, `ffmpeg`
- GPU acceleration: AMD ROCm via PyTorch ROCm wheels under WSL/Ubuntu

## Architecture rules

- Routes only validate input, call services, and shape responses. Business logic lives in `backend/app/services/`.
- Use background jobs for transcription. Summary and Q&A are short request/response handlers (no job queue).
- Persist transcripts and summaries through the DB layer. Q&A is stateless.
- Build typed schemas for every request and response.
- BYOK OpenAI: the API key may be kept in a **browser local vault** (localStorage) and optional JSON import/export, or synced to a **server-side JSON file** when `USER_CREDENTIALS_FILENAME` is set (see README). Keys are still **never written to the app database** or application logs; request bodies remain redacted in logging.
- Make the MVP work locally first.

## High-level flow

```
User submits youtube_url
        |
        v
[M1] Transcription job (async, polled)
   1. yt-dlp probes for captions
      - if found, parse VTT to segments
      - if not, yt-dlp downloads bestaudio
                ffmpeg -> 16 kHz mono WAV
                whisperx (VAD chunked, ROCm GPU) -> aligned segments
   2. Segments persisted to DB
   3. Job status -> ready
        |
        v
[M2] Frontend ScriptViewer renders [hh:mm:ss] text rows
        |
        +--> [M3] User clicks "Summarize"
        |       Backend loads segments, formats as [hh:mm:ss] text,
        |       sends to selected LLM with strict comprehensive-summary system prompt,
        |       persists to summaries table, returns markdown.
        |
        +--> [M4] User asks a question
                Backend loads segments, formats as [hh:mm:ss] text,
                sends to selected LLM with strict bounded-Q&A system prompt,
                returns answer or the exact refusal sentence.
                Stateless — not persisted by default.
```

## Milestones

The execution sequence is M0 → M1 → M2 → M3 → M4. Each milestone is its own propose / approve / implement / verify cycle per the workflow in `CLAUDE.md`.

---

### M0 — Preparation & teardown

Goal: leave the repo in a "green build, empty stage" state — old extraction code removed, schema aligned with the new flow, ASR providers replaced — before any new transcription code is written. Pure debt clearance.

#### M0.1 — Doc alignment

Edits to `CLAUDE.md`:

- Goal section rewritten to match this document's Goal.
- Delete the line "This is NOT a generic summarizer."
- Replace the "must support" feature list with: YouTube captions when available; WhisperX speech-to-text fallback with VAD; timestamped transcript display; on-demand comprehensive summarization; bounded Q&A that refuses out-of-scope questions verbatim; selectable LLM backends (local Ollama plus BYOK OpenAI).
- Tech stack: replace `faster-whisper` and `Dolphin ASR` with `whisperx (with VAD)`. Append `OpenAI (BYOK: gpt-4o, gpt-4o-mini, gpt-4.1-mini)` to the LLM list.
- Architecture rules: change "Use background jobs for transcription and extraction" to "Use background jobs for transcription".
- Output behavior: replace the "do not collapse the full transcript… use only relevant transcript chunks for final extraction… keep original and translated transcript separate" block with: "Summary covers the full transcript with `[hh:mm:ss]` timestamps. Q&A answers only from the transcript and refuses out-of-scope questions verbatim. All outputs preserve timestamps."

Edits to `.cursor/rules/00-project-context.mdc`:

- Replace `This app is prompt-guided extraction, not generic summarization.` with `This app produces full-transcript summaries and bounded Q&A grounded in the transcript with timestamps preserved.`
- Update `Queue/cache defaults: Redis + RQ for async extraction/transcription jobs` to `Queue/cache defaults: Redis + RQ for async transcription jobs`.

Edits to `docs/codiing-standards.md`:

- Project-specific rules: drop "Do not implement generic summarization as the final behavior". Replace "Every result must be traceable to transcript chunks and timestamps" with "Every output preserves `[hh:mm:ss]` timestamps from the transcript". Drop "Keep original transcript and translated transcript separate" (translation is deferred).

Edits to `README.md`:

- API endpoint table replaced with the M1–M4 contracts in the API Contracts section below. Setup instructions left untouched in M0; M1 owns the WhisperX install steps.

#### M0.2 — Database & model cleanup

- Delete `backend/app.db` (3 MB local-only artifact, no production data). Verify `.gitignore` excludes `app.db`.
- `backend/app/db/models.py`:
  - Drop columns from `Job`: `user_prompt`, `output_mode`, `noise_filter_level`, `show_evidence`, `preserve_original_transcript`, `translation_target`.
  - Drop tables `chunk_labels`, `transcript_chunks`, `results`. Drop the corresponding `relationship(...)` declarations on `Job`, `Video`, and the now-deleted `TranscriptChunk`.
  - Keep tables `videos`, `transcripts`, `transcript_segments`. Drop `transcripts.target_language` (translation deferred).
- `backend/app/db/schemas.py`:
  - Drop `ExtractionRequest.{prompt,output_mode,noise_filter_level,show_evidence,preserve_original_transcript,translation_target}` and the `HighlightItem`, `SectionItem`, `ResultResponse` models.
  - This is a temporary stub state; M1 replaces this file's transcription-relevant types wholesale.
- Delete `backend/app/db/crud_results.py`. Remove chunk-label helpers from `crud_jobs.py`.

#### M0.3 — Service & route teardown

Deleted with `git rm`:

- `backend/app/services/llm/{classification_service,extraction_service,section_builder,intent_rules,answer_renderer,prompt_templates,types}.py`
- `backend/app/services/retrieval/` entire directory
- `backend/app/services/transcript/{aligner,merger,chunker,transcript_repository}.py`. The package `__init__.py` stays empty for now.
- `backend/app/services/asr/faster_whisper_service.py`
- `backend/app/services/asr/dolphin_service.py`
- `backend/app/services/asr/registry.py`
- `backend/app/services/asr/transcript_normalizer.py` (M1 reinstates a slimmed version if the new caption parser needs normalization)
- `backend/app/services/asr/language_detection.py`
- `backend/scripts/dolphin_runner.py` and `backend/scripts/smoke_test_asr.py`
- `backend/app/api/routes_results.py` and the corresponding mount in `backend/app/main.py`
- Tests for retired components: `tests/test_llm.py`, `tests/test_retrieval.py`, `tests/test_transcript_processing.py`, `tests/test_transcript_normalizer.py`

Refactored:

- `backend/app/services/jobs/worker_tasks.py` is gutted to a small placeholder that transitions any submitted job to `failed` with the message "transcription pipeline not yet implemented in this milestone". Prevents broken imports between M0 and M1.
- `backend/app/api/routes_videos.py`, `routes_jobs.py` left in place but with their handlers replaced by 410 Gone responses pointing at the new transcripts API. M1 deletes these route files.
- `backend/app/api/routes_models.py` returns `{"asr": [], "llm": []}` until M1 repopulates the ASR list and M3 repopulates the LLM list.

Frontend deletions:

- `frontend/components/HighlightSummaryCard.tsx`
- `frontend/components/SectionResults.tsx`
- `frontend/components/SupportingScriptPanel.tsx`
- `frontend/components/TranscriptViewer.tsx` (replaced by `ScriptViewer.tsx` in M2)
- `frontend/app/history/page.tsx`

Frontend kept (reused by M2/M3 with minor prop changes):

- `frontend/components/JobProgressPanel.tsx`
- `frontend/components/VideoMetadataCard.tsx`

`frontend/app/page.tsx` reduced to a placeholder banner ("Pipeline rebuilt — M1 in progress") so `npm run build` stays green.

Config cleanup in `backend/app/config.py`:

- Drop keys: `dolphin_*`, `whisper_*`, `retrieval_*`, `enable_embedding_retrieval`, `embedding_model_name`, `default_asr_engine`.
- WhisperX keys are added in M1, not M0.

Requirements:

- `backend/requirements.txt`: remove `faster-whisper`. `whisperx` is added in M1.

#### M0.4 — Verification gate

- `pip install -r backend/requirements.txt` clean (no missing-import errors).
- `python -m pytest backend/app/tests/ -v` — surviving tests pass: `test_health.py`, `test_url_parser.py`, `test_utils.py`.
- `uvicorn app.main:app --reload` starts without import errors. `GET /api/health` returns 200. `GET /api/models` returns `{"asr": [], "llm": []}`.
- `npm run build` in `frontend/` succeeds.
- M0 commit reads as a deletion commit (large `-` count, small `+` count).

---

### M1 — Extraction & WhisperX pipeline (backend only)

Goal: `POST /api/transcripts` → poll → receive `[{timestamp, text}]`. Async + polling per the contract below.

New service:

- `backend/app/services/transcription/transcription_service.py`
  - Priority 1: probe captions via `yt-dlp --write-auto-subs --sub-langs "en.*,en"` (preferred) and any-language fallback. Parse VTT into `[{start, end, text}]` segments.
  - Priority 2: download audio with `yt-dlp -f bestaudio`, convert to 16 kHz mono WAV via ffmpeg, run WhisperX with VAD chunking and word-level alignment.

New ASR provider:

- `backend/app/services/asr/whisperx_service.py`. Single concrete WhisperX class behind a thin `AsrProvider` ABC in `base.py`. No registry abstraction — when a second provider is added later, the registry can return.

WhisperX must:

- Use VAD (`pyannote` default, `silero` fallback) to chunk audio before transcription. Long-form videos must not be passed in a single forward pass.
- Use the ROCm-built PyTorch wheel. ROCm exposes itself as `cuda` to torch, so `device="cuda"` is correct under WSL/ROCm.
- Use `compute_type="float16"` on ROCm GPU and `int8` on CPU.
- Tune `batch_size` (default 8) downward when VRAM is tight to prevent OOM on long videos.
- Run word-level alignment via the language-appropriate alignment model (auto-select).

WhisperX config keys added in `backend/app/config.py`:

- `whisperx_model_size` (default `large-v2`)
- `whisperx_device` (default `cuda`)
- `whisperx_compute_type` (default `float16`)
- `whisperx_batch_size` (default `8`)
- `whisperx_vad_method` (default `pyannote`)
- `whisperx_chunk_size` (default `30` seconds)
- `whisperx_align_model` (default empty → auto by language)
- `hip_visible_devices` env passthrough for ROCm

Dependency install:

- `backend/requirements.txt` gains `whisperx>=3.1.0`.
- A new `backend/requirements-rocm.txt` pins the ROCm-built torch + torchaudio so CPU-only contributors don't pull ROCm by accident:
  ```
  --index-url https://download.pytorch.org/whl/rocm6.x
  torch
  torchaudio
  ```
- `README.md` setup section gains: install ROCm wheel first, then run `pip install --no-deps whisperx>=3.1.0` to prevent whisperx pulling CUDA torch over the ROCm wheel. Set `HSA_OVERRIDE_GFX_VERSION` for unsupported GFX.

DB shape after M1:

- `Job` is renamed to `TranscriptionJob`. Final columns: `id, video_id, status, stage, progress_pct, source ('youtube_captions'|'whisperx'), language, error_message, warning_message, created_at, updated_at`.
- `Transcript` and `TranscriptSegment` tables unchanged in shape (target_language already dropped in M0).
- Wipe `app.db` again on first run.

API contract:

- `POST /api/transcripts`
  body: `{ "youtube_url": "https://..." }`
  response: `{ "transcript_job_id": "...", "status": "queued" }`
- `GET /api/transcripts/{job_id}/status`
  response: `{ "status": "queued"|"running"|"ready"|"failed", "stage": "...", "progress_pct": 0-100, "error_message": null|str, "warning": null|str }`
- `GET /api/transcripts/{job_id}` (when status=`ready`)
  response:
  ```
  {
    "transcript_id": "...",
    "video": { "video_id": "...", "title": "...", "channel": "...", "duration_seconds": 1234, "thumbnail_url": "..." },
    "source": "youtube_captions" | "whisperx",
    "language": "en",
    "segments": [
      { "timestamp": "00:00:12", "text": "Hello and welcome.", "start": 12.34, "end": 14.10 },
      ...
    ]
  }
  ```

`timestamp` is rendered as `hh:mm:ss` (or `mm:ss` for sub-1h videos) for direct UI display. `start` and `end` are floats in seconds preserved for downstream LLM passing.

Pipeline stages exposed via `GET .../status`:

`validating → fetching_metadata → fetching_transcript (captions or whisperx) → normalizing → persisting_transcript → ready`

Tests:

- `tests/test_transcription_service.py` — mocked yt-dlp + whisperx
- `tests/test_routes_transcripts.py` — httpx + in-memory worker stub

Verification:

- `GET /api/health` returns 200.
- `GET /api/models` returns at least `{"asr": ["whisperx"]}`.
- `POST /api/transcripts` with a short captioned video → poll → segments returned.
- `POST /api/transcripts` with a video that has no captions → poll → WhisperX runs, segments returned with VAD-aligned timestamps.

---

### M2 — Frontend script display (frontend only)

Goal: render the transcript array with timestamps in a clean component.

New component `frontend/components/ScriptViewer.tsx`:

- Props: `segments: TranscriptSegment[]`, `videoTitle?: string`, `videoChannel?: string`, `source: "youtube_captions" | "whisperx"`.
- Rows: `[hh:mm:ss] text`. Click a timestamp to copy it to the clipboard.
- Sticky header with `video title · source badge · segment count · total duration`.
- Basic windowing only if performance demands it; defer `react-window` unless transcript length > 5000 segments.

`frontend/lib/types.ts` adds:

```ts
export interface TranscriptSegment { timestamp: string; text: string; start: number; end: number; }
export interface TranscriptionJobStatus { status: "queued"|"running"|"ready"|"failed"; stage: string|null; progress_pct: number|null; error_message: string|null; warning: string|null; }
export interface TranscriptResponse { transcript_id: string; video: { video_id: string; title: string|null; channel: string|null; duration_seconds: number|null; thumbnail_url: string|null }; source: "youtube_captions"|"whisperx"; language: string|null; segments: TranscriptSegment[]; }
```

`frontend/lib/api.ts` adds `submitTranscription`, `pollTranscriptionStatus`, `fetchTranscript`. Polling reuses the existing recursive-`setTimeout` pattern.

`frontend/app/page.tsx` rewritten as state machine: `idle → submitting → polling → ready`. While polling, render `<JobProgressPanel />`. When ready, render `<VideoMetadataCard />` + `<ScriptViewer />`.

Verification: `npm run build` succeeds; manual run with a known captioned video shows timestamps and text.

---

### M3 — LLM routing & summarization (full stack)

Goal: user clicks "Summarize", picks a model (and optionally pastes an OpenAI key), gets a comprehensive summary back.

New service tree `backend/app/services/llm_v2/`:

- `base.py`: `LlmProvider` protocol.
  ```python
  class LlmProvider(Protocol):
      def complete(self, *, system: str, user: str, temperature: float, max_tokens: int) -> LlmResponse: ...
  ```
- `ollama_provider.py`: wraps the existing `backend/app/services/llm/ollama_client.py` (kept) for `qwen2.5-7b-instruct` and `llama3.1-8b-instruct`.
- `openai_provider.py`: thin httpx client. Reads API key from request only — never from env, never written to DB or logs.
- `router.py`: `get_provider(model_id: str, openai_api_key: Optional[str]) -> LlmProvider`. Raises `MissingApiKeyError` when `model_id` starts with `openai/` and the key is missing.

Supported `model_id` values (configurable list in `backend/app/config.py`):

- `qwen2.5-7b-instruct`
- `llama3.1-8b-instruct`
- `openai/gpt-4o-mini`
- `openai/gpt-4o`
- `openai/gpt-4.1-mini`

New service `backend/app/services/summarization/summarize_service.py`:

System prompt (fixed, versioned via `prompt_version`):

> You are a careful assistant that reads a transcript of a video and writes a comprehensive summary. Cover every distinct topic, claim, and example in the transcript. Preserve the speaker's order. Cite timestamps in `[hh:mm:ss]` form. Do not invent information not present in the transcript. If sections of the transcript are unclear, say so explicitly.

User message format:

```
[hh:mm:ss] segment text
[hh:mm:ss] segment text
...
```

New DB table `summaries`:

- `id, transcript_id, model_id, prompt_version, content, token_usage_json, created_at`
- Cache key: `(transcript_id, model_id, prompt_version)`. Re-summarize only when one of these changes.

API:

- `POST /api/transcripts/{transcript_id}/summarize`
  body: `{ "model_id": "qwen2.5-7b-instruct", "openai_api_key": null|"sk-...", "openai_api_base": null|"https://api.openai.com/v1" }` (optional `openai_api_base` overrides server default for OpenAI-compatible endpoints only)
  response: `{ "summary_id": "...", "content": "...", "model_id": "...", "cached": true|false }`
  Errors:
  - `400 missing_api_key` when an `openai/*` model is selected without a key
  - `404 transcript_not_found`
  - `422 transcript_too_long` (rare; same token-budget guard as M4)
- `GET /api/summaries/{summary_id}` → `{ content, model_id, created_at }`

Security:

- A logging filter redacts any field named `openai_api_key` and any value starting with `sk-` from log output.
- The key never appears in DB rows, error messages, or job records.

Frontend additions:

- `frontend/components/ModelPicker.tsx` — radio cards for Ollama + OpenAI logical models.
- Settings dialog: generic credential profiles (CRUD), localStorage persistence, JSON import/export; optional sync to server credentials file when configured.
- `frontend/components/SummarizeButton.tsx` and `frontend/components/SummaryPanel.tsx` (renders markdown).
- `frontend/lib/api.ts` adds `requestSummary({ transcriptId, modelId, openaiApiKey })`.

Tests:

- Router: `MissingApiKeyError` on `openai/*` without a key; provider selection per model id.
- Summarize service: mocked provider, verify timestamp formatting and prompt assembly.
- E2E: `POST /api/transcripts/{id}/summarize` against each model returns content; cache hit on second call.

---

### M4 — Contextual Q&A (full stack)

Goal: user asks a question, gets an answer grounded only in the transcript or the exact refusal sentence.

#### Decision: full-context window, no vector store (for MVP)

Rationale:

- Context budgets — Qwen2.5-7B 32k, Llama-3.1-8B 128k, OpenAI 4o/4o-mini 128k.
- Typical 60-min YouTube transcript ≈ 10–15k tokens — well within all three.
- For the small percentage of videos that exceed budget, return a clear `TranscriptTooLongError` with the offending token count rather than silently degrading.

Token-budget guard in `backend/app/services/qa/qa_service.py`:

- OpenAI: estimate via `tiktoken`.
- Local: estimate via `len(chars) / 4` heuristic (good enough for guard purposes).
- Reject before sending if `system + user + reserve > model_context`.

Vector-store fallback is deferred (M4.5):

> If users repeatedly hit `TranscriptTooLongError`, add `services/retrieval/keyword_retriever.py` (BM25 over segments) plus top-k retrieval. Embeddings are explicitly out of scope until BM25 hits its own ceiling.

This keeps M4 lean and avoids reintroducing the retrieval pipeline that M0 just retired.

#### Service

`backend/app/services/qa/qa_service.py` with the strict system prompt (verbatim, must not be paraphrased):

> You are a precise data extractor. Answer the user's question using ONLY the provided transcript. If the answer is not contained within the transcript, reply exactly with 'The video does not contain this information.' Do not use outside knowledge.

User message format:

```
Transcript:
[hh:mm:ss] segment text
[hh:mm:ss] segment text
...

Question: <user question>
```

LLM call settings:

- `temperature = 0.1`
- `max_tokens = 512` (configurable)

Refusal handling:

- The exact string `The video does not contain this information.` is treated as a sentinel by the API layer (returned as-is) and by tests (must not be rewritten by post-processing).

#### API

- `POST /api/transcripts/{transcript_id}/qa`
  body: `{ "question": "...", "model_id": "...", "openai_api_key": null|"sk-...", "openai_api_base": null|string }`
  response: `{ "answer": "...", "model_id": "...", "token_usage": { "input": 1234, "output": 56 } | null, "refused": true|false }`
  - `refused` is true when `answer == "The video does not contain this information."`.
  - Same error codes as `/summarize` plus `422 transcript_too_long`.

Stateless: not persisted by default. If multi-turn or history is wanted later, add a `qa_history` table in M4.5.

#### Frontend additions

- `frontend/components/QaPanel.tsx` — question input, ask button, answer area, "asked questions" list (in-memory only).
- Reuses `<ModelPicker />` from M3 with a single shared model selection across summarize + Q&A.

Tests:

- Refusal phrasing: mocked provider returns the exact refusal sentence; the API layer does not rewrite it.
- Token-budget guard: synthetic over-budget transcript raises `TranscriptTooLongError` before the provider is called.
- E2E: in-scope question returns an answer with timestamps; out-of-scope question returns the exact refusal sentence.

---

## API contracts (canonical)

```
GET    /api/health                                  -> { ok: true }
GET    /api/models                                  -> { asr: ["whisperx"], llm: [...] }

POST   /api/transcripts                             body { youtube_url }
                                                    -> { transcript_job_id, status: "queued" }
GET    /api/transcripts/{job_id}/status             -> { status, stage, progress_pct, error_message?, warning? }
GET    /api/transcripts/{job_id}                    -> { transcript_id, video, source, language, segments[] }

POST   /api/transcripts/{transcript_id}/summarize   body { model_id, openai_api_key?, openai_api_base? }
                                                    -> { summary_id, content, model_id, cached }
GET    /api/summaries/{summary_id}                  -> { content, model_id, created_at }

POST   /api/transcripts/{transcript_id}/qa          body { question, model_id, openai_api_key?, openai_api_base? }
                                                    -> { answer, model_id, token_usage?, refused }

GET    /api/user-credentials                         -> JSON blob (503 if server file sync disabled)
PUT    /api/user-credentials                         body: same JSON blob (disabled if not configured)
```

## Database schema (after M1–M4)

- `videos` — unchanged from current. Keys: `id, video_id, source_url, title, channel_name, duration_seconds, thumbnail_url, published_at, created_at`.
- `transcription_jobs` — replaces `jobs`. Keys: `id, video_id, status, stage, progress_pct, source, language, error_message, warning_message, created_at, updated_at`.
- `transcripts` — keys: `id, video_id, source_type, source_language, raw_text, created_at`. (`target_language` dropped in M0.)
- `transcript_segments` — keys: `id, transcript_id, segment_id, start_seconds, end_seconds, text, speaker, source_label`. (`translated_text` dropped in M0.)
- `summaries` — new in M3. Keys: `id, transcript_id, model_id, prompt_version, content, token_usage_json, created_at`.
- Dropped (M0): `chunk_labels`, `transcript_chunks`, `results`.

## Output behavior rules

- Summary covers the full transcript with `[hh:mm:ss]` timestamps.
- Q&A answers only from the transcript and refuses out-of-scope questions verbatim with the sentinel sentence.
- All outputs preserve timestamps from the transcript.
- Source transcript text is canonical. Translation is deferred until after M4.
- Provider interfaces (LLM, ASR) are swappable; concrete files live in `services/asr/` and `services/llm_v2/`.

## Open assumptions (revisable on request)

1. Translation is deferred. Reintroducing it would add a second WhisperX `task="translate"` pass in M1 plus a `translated_text` column on `transcript_segments`.
2. `faster_whisper` and `dolphin` are deleted, not retired. Re-adding either later means a fresh implementation behind `AsrProvider`.
3. `user_prompt` was dropped entirely in M0 (chosen over the nullable-first alternative).
4. OpenAI key is in-memory on the frontend. No `localStorage`, no `sessionStorage`, no cookies. A single-line opt-in to `sessionStorage` is available later if requested.
5. Summary cache key includes `prompt_version` so changing the system prompt forces a re-summary.
6. Q&A is stateless. A `qa_history` table is the M4.5 add if multi-turn is wanted.
7. No vector store in M4. BM25 retrieval is the M4.5 fallback if `TranscriptTooLongError` shows up in practice.
