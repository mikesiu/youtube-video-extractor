# CLAUDE.md

## Project overview
This is a local-first monorepo app called `youtube-video-extractor`.

Goal:
Build a web app that accepts a YouTube URL and a user prompt, then extracts only the information relevant to the prompt from the video.

This is NOT a generic summarizer.

The app must support:
- YouTube captions when available
- speech-to-text fallback with selectable ASR engines
- optional translation
- prompt-guided filtering of irrelevant content
- highlight-first output
- expandable detailed script with timestamps
- selectable LLM backends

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
- faster-whisper
- Dolphin ASR

LLM choices:
- qwen2.5-7b-instruct
- llama3.1-8b-instruct

## Source of truth
Always read and follow:
- `docs/build-spec.md`
- `docs/coding-standards.md`

If anything conflicts with assumptions, follow `docs/build-spec.md`.

## Architecture rules
- Use provider-based design for ASR and LLM selection
- Keep business logic out of route files
- Use background jobs for transcription and extraction
- Save intermediate artifacts and final results to the database
- All outputs must be traceable back to transcript chunks and timestamps
- Build typed schemas for all request/response payloads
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
- Preserve traceability to timestamps and transcript chunks

## Output behavior
When implementing extraction:
- do not collapse the full transcript into one generic summary
- preserve timestamped evidence
- use only relevant transcript chunks for final extraction
- keep original and translated transcript separate
- return structured JSON where required by spec

## When unsure
If requirements are unclear:
- ask a focused question, or
- make the smallest safe assumption and state it clearly