# Run from repository root after backend venv + frontend deps are installed.
#   pip install -r backend/requirements-dev.txt   # honcho
#   ./scripts/check-prereqs.sh                    # optional
#   honcho start
#
# Start Redis and Ollama on the host first (Honcho does not manage them).

api: sh -c 'cd backend && exec ./.venv/bin/uvicorn app.main:app --reload --host 0.0.0.0 --port 8000'
worker: sh -c 'cd backend && exec ./.venv/bin/rq worker transcription'
web: sh -c 'cd frontend && exec npm run dev'
