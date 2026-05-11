# CLAUDE.md

## Project overview
This is a local-first monorepo app called `youtube-video-extractor`.

Goal:
Build a web app that accepts a YouTube URL, transcribes the video (using YouTube captions when available, otherwise WhisperX with VAD), displays the timestamped transcript, and lets the user request either a comprehensive summary or a bounded answer to a specific question over that transcript using a selectable LLM (local Ollama models or BYOK OpenAI). All output stays grounded in the transcript with `[hh:mm:ss]` timestamps preserved.

The app must support:
- YouTube captions when available
- WhisperX speech-to-text fallback with Voice Activity Detection
- timestamped transcript display
- on-demand comprehensive summarization
- bounded Q&A that refuses out-of-scope questions verbatim
- selectable LLM backends (local Ollama and BYOK OpenAI)

## Tech stack
Frontend:
- Next.js 14+
- TypeScript
- Tailwind
- shadcn/ui

Backend:
- FastAPI
- Python 3.11+
- Pydantic
- Uvicorn

Storage and jobs:
- SQLite for MVP
- Redis for queue/cache
- background jobs using RQ or Celery

Model and media tools:
- Ollama for local LLM serving
- yt-dlp
- ffmpeg
- whisperx (with VAD)

LLM choices:
- qwen2.5-7b-instruct
- llama3.1-8b-instruct
- OpenAI (BYOK: gpt-4o, gpt-4o-mini, gpt-4.1-mini)

## Source of truth
Always read and follow:
- `docs/build-spec.md`
- `docs/coding-standards.md`

If anything conflicts with assumptions, follow `docs/build-spec.md`.

## Architecture rules
- Use provider-based design for ASR and LLM selection
- Keep business logic out of route files
- Use background jobs for transcription
- Summarization and Q&A are short request/response handlers (no job queue)
- Save transcripts and summaries through the DB layer; Q&A is stateless
- Build typed schemas for all request/response payloads
- BYOK OpenAI keys: optional browser local vault (localStorage) + JSON file import/export; optional server-side JSON when configured. Backend never logs or persists keys in the DB; logging redacts `openai_api_key`
- Make the MVP work locally first

## Coding standards
- Prefer simple, readable code over clever code
- Keep files focused on one responsibility
- Keep functions reasonably small
- Use clear names
- Avoid duplication
- Add type hints where appropriate
- Do not hardcode paths, model names, or secrets
- Use config/settings for environment-based values
- Keep route files thin
- Put logic into services, utils, db, or domain-specific modules
- Add comments only when they clarify intent
- Do not leave placeholder code without marking it clearly

## Backend structure expectations
Backend code should generally live under:

- `backend/app/api/`
- `backend/app/core/`
- `backend/app/db/`
- `backend/app/services/`
- `backend/app/utils/`

Guidelines:
- routes only validate input, call services, and shape responses
- services hold business logic
- db layer handles persistence
- utils contain generic helpers only

## Frontend structure expectations
Frontend code should generally live under:
- `frontend/app/`
- `frontend/components/`
- `frontend/lib/`

Guidelines:
- UI components should stay presentational when possible
- API calls should go through `frontend/lib/api.ts`
- shared types should go through `frontend/lib/types.ts`

## Development workflow
For each milestone:
1. Read `docs/build-spec.md`
2. Propose a plan first
3. Wait for approval before making large changes
4. Implement only the requested milestone
5. Run tests and basic verification
6. Summarize what changed
7. List any TODOs or limitations clearly

## Verification loop
After completing any non-trivial change, always:
1. run relevant tests
2. run linting if configured
3. start or check the backend if backend files changed
4. verify the main affected API routes
5. report failures clearly
6. fix straightforward issues before stopping

When backend changes are made, verify at minimum:
- `GET /api/health`
- `GET /api/models`
- any changed route related to the task

When frontend changes are made, verify at minimum:
- app builds successfully
- main page loads
- changed UI flow still works

## Safety rules
- Do not delete large sections of code unless necessary
- Do not rewrite unrelated files
- Do not add major dependencies without explaining why
- Ask before making architecture-wide refactors
- Preserve `[hh:mm:ss]` timestamps in all outputs
- Never persist or log a user-supplied OpenAI API key in the database or logs; local vault / configured credentials file is user-owned storage only

## Output behavior
- Summary covers the full transcript with `[hh:mm:ss]` timestamps preserved
- Q&A answers only from the transcript and refuses out-of-scope questions verbatim with the sentinel sentence specified in `docs/build-spec.md`
- All outputs preserve timestamps from the transcript
- Return structured JSON where required by spec

## When unsure
If requirements are unclear:
- ask a focused question, or
- make the smallest safe assumption and state it clearly