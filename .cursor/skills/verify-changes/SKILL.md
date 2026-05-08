---
name: verify-changes
description: Use when finishing any non-trivial backend or frontend change in this repo. Runs the post-change verification loop from `docs/verification-loop.md`: detects what changed, runs targeted tests, hits `/api/health` and `/api/models`, exercises modified endpoints/pages, and produces a pass/fail/fix/remaining report. Refuses to declare success unless all hard exit criteria are met.
---

# verify-changes

The project's `CLAUDE.md` and `docs/verification-loop.md` both require a verification pass after every non-trivial change. Use this skill at the end of every backend or frontend task.

## When to use

- Just finished editing files under `backend/app/**` or `backend/tests/**`.
- Just finished editing files under `frontend/app/**`, `frontend/components/**`, or `frontend/lib/**`.
- Closing out a milestone from `docs/build-spec.md`.
- Reviewer asked for verification before merge.

Do NOT skip this skill on the grounds that the change "looks small". The rule in `CLAUDE.md` is explicit: "Do not claim success without verification."

## Inputs you need

- The list of files changed in the working tree (or in the current branch vs. `main`).
- A running Redis if you intend to fully exercise job endpoints; otherwise stay on routes that don't enqueue jobs.

## Step-by-step

### 1. Detect what changed

Run, from the repo root:

```bash
git status -s
git diff --name-only HEAD
```

Classify each path into `backend`, `frontend`, `docs`, or `other`. Skip steps for layers you did not touch.

### 2. Backend verification (only if backend files changed)

1. Run targeted tests first, then a full sweep:
   ```bash
   cd backend
   python -m pytest -q app/tests/<changed_module>_test.py   # if a clearly related test file exists
   python -m pytest -q                                       # full suite
   ```
2. If the backend is not already running, start it in a separate terminal:
   ```bash
   cd backend
   uvicorn app.main:app --reload
   ```
3. Hit the baseline endpoints and capture the actual response:
   ```bash
   curl -s -o - -w "\nHTTP %{http_code}\n" http://localhost:8000/api/health
   curl -s -o - -w "\nHTTP %{http_code}\n" http://localhost:8000/api/models
   ```
   - `/api/health` MUST return `200` with `{"status":"ok"}` (or the equivalent shape from `backend/app/api/routes_health.py`).
   - `/api/models` MUST return `200` with both `asr` and `llm` arrays present.
4. For every endpoint touched by the change, send at least one request and record:
   - HTTP status code
   - response body shape (top-level keys, types)
   - any unexpected stack traces in the uvicorn logs

### 3. Frontend verification (only if frontend files changed)

From `frontend/`:
```bash
npm run lint
npm run build
```
Both MUST exit with code `0`. If `npm run dev` is needed to verify the changed page renders, start it and confirm:
- the changed page loads at its route without runtime errors
- the browser console has no new errors
- the affected user flow still completes (e.g., submit form, see job progress)

### 4. Write the verification report

Produce a final block in this exact shape (matches `docs/verification-loop.md`):

```
Verification report
- Commands run: <list>
- Passed: <list>
- Failed: <list>
- Fixes applied: <list>
- Remaining limitations: <list>
```

Be explicit if something was not tested (e.g., "Did not exercise `/api/videos/extract` because Redis was unavailable").

## Hard exit criteria

Do NOT declare success unless ALL applicable items below hold:

- [ ] All targeted `pytest` tests passed (no failures, no errors).
- [ ] If backend changed: `GET /api/health` returned `200`.
- [ ] If backend changed: `GET /api/models` returned `200` and listed `faster_whisper`/`dolphin` in `asr` and the configured LLMs in `llm`.
- [ ] If backend changed: every endpoint modified by this task was hit at least once and its status code + body shape recorded.
- [ ] If frontend changed: `npm run lint` exited `0`.
- [ ] If frontend changed: `npm run build` exited `0`.
- [ ] A written verification report (the block above) was emitted with `Passed`, `Failed`, `Fixes applied`, and `Remaining limitations` filled in.

If any box is unchecked, say so explicitly and either fix the failure (per `CLAUDE.md`: "fix straightforward issues before stopping") or stop and report it. Do not paper over a failed step.
