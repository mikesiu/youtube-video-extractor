---
name: add-backend-feature
description: Use when the user asks to add a new FastAPI endpoint or extend an existing one. Enforces the layered architecture from `.cursor/rules/backend-patterns.mdc` and `.cursor/rules/database-patterns.mdc`: thin route, business logic in services, persistence via `db/crud_*.py`, typed Pydantic schemas, and tests covering happy + error paths. Ends by running the `verify-changes` skill.
---

# add-backend-feature

This skill encodes the only acceptable way to add a backend feature in this repo. The rules come from `CLAUDE.md`, `docs/codiing-standards.md`, `.cursor/rules/backend-patterns.mdc`, and `.cursor/rules/database-patterns.mdc`. Violating any of them is a blocking issue at review time.

## When to use

- "Add an endpoint that ..."
- "Expose a new field on `/api/...`"
- "Add a CRUD operation for `<aggregate>`"
- Adding a new service that backs an HTTP route

Do NOT use this skill for:
- ASR/LLM provider changes (use `add-asr-or-llm-provider` instead).
- Pure refactors with no new behavior.
- Frontend-only work.

## Architecture you must follow

```
client -> backend/app/api/routes_<area>.py  (thin: validate -> call service -> shape response)
              |
              v
       backend/app/services/<area>/...      (business logic; raises domain exceptions)
              |
              v
       backend/app/db/crud_<aggregate>.py   (persistence; uses session from db/session.py)
              |
              v
       backend/app/db/models.py             (SQLAlchemy)
       backend/app/db/schemas.py            (Pydantic request/response)
```

Routes do NOT touch the ORM. Services do NOT raise `HTTPException`. CRUD modules do NOT call services.

## Step-by-step

### 1. Define the contract first

Edit `backend/app/db/schemas.py` and add:
- A `<Feature>Request` Pydantic model for the input.
- A `<Feature>Response` Pydantic model for the output.

Reuse existing field types where they exist (e.g., reuse `JobStatus`, `TranscriptSegment` shapes). Do NOT duplicate types.

### 2. Persistence layer (only if data needs to be stored or retrieved)

If the feature reads or writes the database:
1. Add or extend a SQLAlchemy model in `backend/app/db/models.py`. Use snake_case columns. Preserve traceability columns (e.g., `chunk_id`, `start_seconds`, `end_seconds`, separate `text`/`translated_text`) when relevant.
2. Add a `crud_<aggregate>.py` helper in `backend/app/db/` (or extend an existing one). Name helpers by `<aggregate>_<action>`, e.g. `create_chunk_label`, `get_results_for_job`.
3. Use the session dependency from `backend/app/dependencies.py`; do NOT build a session manually in the CRUD module's call sites.
4. If the schema migration is non-trivial, document it in the PR/commit message - even with SQLite, schema changes need to be intentional.

### 3. Business logic in a service

Create or extend `backend/app/services/<area>/<feature>_service.py`:
- Accept primitive args or Pydantic models, return primitives or domain dataclasses (NOT FastAPI response objects).
- Raise typed exceptions from `backend/app/core/exceptions.py` (e.g., `VideoNotFound`, `JobNotReady`). Add a new exception there if none fits.
- Log operational failures via `backend/app/core/logging.py` with structured context (job_id, video_id, etc.). Avoid vague messages.
- For job-pipeline work: update job status/progress on both success and failure paths BEFORE re-raising.

### 4. Thin route handler

Add the handler in `backend/app/api/routes_<area>.py`:

```python
@router.post("/<path>", response_model=<Feature>Response)
def <feature>_endpoint(
    payload: <Feature>Request,
    db: Session = Depends(get_db),
) -> <Feature>Response:
    try:
        result = <feature>_service.run(payload, db=db)
    except <DomainError> as e:
        raise HTTPException(status_code=<code>, detail=str(e)) from e
    return <Feature>Response.model_validate(result)
```

The handler MUST be limited to: dependency injection, calling the service, mapping domain exceptions to `HTTPException`, and returning the response model. No ORM queries. No LLM calls. No business branching.

### 5. Wire up the router

If the route file is new, register the router in `backend/app/main.py` with the `/api` prefix (mirroring the existing `routes_health`, `routes_models`, `routes_videos`, `routes_jobs`, `routes_results`).

### 6. Tests

Add `backend/app/tests/test_routes_<area>.py` (or extend an existing one). Mirror the style of `backend/app/tests/test_routes_jobs.py` and use `backend/app/tests/conftest.py` fixtures. Cover at minimum:

1. Happy path: 2xx response with the documented body shape.
2. At least one validation/error path: 4xx response (e.g., bad input, unknown id).
3. If persistence was added: a test that round-trips through the CRUD layer asserting the row exists and traceability fields (timestamps, chunk_ids) are preserved.

Run them targeted first, then with the full suite:
```bash
cd backend
python -m pytest -q app/tests/test_routes_<area>.py
python -m pytest -q
```

### 7. Public-API documentation

If the route is part of the public API (anything mounted under `/api/`), update the `## API endpoints` table in `README.md` with method, path, and one-line description.

### 8. Run the `verify-changes` skill

End with `verify-changes`. Confirm `/api/health` and `/api/models` are still 200, and that your new endpoint is exercised at least once with the actual payload shape.

## Hard exit criteria

- [ ] Route handler contains no ORM queries, no LLM calls, no multi-branch business logic - just validate, call service, return response model.
- [ ] Both `<Feature>Request` and `<Feature>Response` Pydantic models exist in `backend/app/db/schemas.py`.
- [ ] If persistence was needed: a `crud_*.py` helper exists and is used by the service. Models live in `backend/app/db/models.py`.
- [ ] Service raises typed exceptions from `backend/app/core/exceptions.py`, never `HTTPException`.
- [ ] Tests exist in `backend/app/tests/` covering the happy path AND at least one error path.
- [ ] `python -m pytest -q` is green.
- [ ] If the route is public, `README.md` "API endpoints" table is updated.
- [ ] The `verify-changes` skill ran and emitted a clean report that exercised the new endpoint.

If any box is unchecked, the feature is not done. Do not declare success.
