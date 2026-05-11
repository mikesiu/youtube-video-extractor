# YouTube Video Extractor

A local-first web app that accepts a YouTube URL and a user prompt, then extracts only the information relevant to the prompt from the video.

## Requirements

### System dependencies

These must be installed on your machine before running the backend:

| Dependency | Purpose | Install |
|---|---|---|
| **Python 3.11+** | Backend runtime | [python.org](https://www.python.org) |
| **ffmpeg** | Audio conversion (to 16kHz mono WAV) | `sudo apt install ffmpeg` / `brew install ffmpeg` |
| **Deno** | JS runtime for yt-dlp when fetching YouTube media | [deno.land](https://deno.land) (`curl -fsSL https://deno.land/install.sh \| sh`) or `sudo apt install deno` where available — ensure `deno` is on your `PATH` for the RQ worker |
| **Ollama** | Local LLM serving | [ollama.ai](https://ollama.ai) |
| **Redis** | Job queue and caching | `sudo apt install redis-server` / `brew install redis` |

> ffmpeg is required for any job that uses speech-to-text (ASR). It must be on your `PATH`.

> **YouTube / yt-dlp:** Without Deno on the `PATH` of the **transcription RQ worker**, yt-dlp may warn that no JS runtime is available; captions often still work, but the WhisperX fallback can miss some audio formats on newer or restricted videos. The backend passes `remote_components=["ejs:github"]` so yt-dlp can fetch the JS challenge solver on demand. **`curl-cffi` is pinned below version 0.15** (see `requirements.txt`): newer `curl_cffi` releases are unsupported by yt-dlp until upstream adds them, otherwise impersonation silently falls back.

### Python dependencies

```bash
cd backend
pip install -r requirements.txt
```

This installs `curl-cffi` in a yt-dlp-compatible version range so YouTube impersonation works.

**WhisperX (M1) and ROCm:** On AMD GPUs under WSL/Ubuntu, install the ROCm PyTorch wheel first using `backend/requirements-rocm.txt`, then install the rest with `pip install --no-deps -r requirements.txt` so WhisperX does not pull a CUDA-only `torch`. Set `HSA_OVERRIDE_GFX_VERSION` if your GFX version is unsupported. PyAnnote VAD may require accepting model terms on Hugging Face and setting `HF_TOKEN`; if PyAnnote fails to load, the worker falls back to Silero VAD.

**RQ worker (transcription):** After Redis is up, run a worker that listens on the `transcription` queue (from `backend/` with the same virtualenv):

```bash
rq worker transcription
```

## Running the app

You need five things running concurrently: Ollama, Redis, the RQ worker, the FastAPI backend, and the Next.js frontend. Open a separate terminal for each long-running process.

### 1. Clone the repo

```bash
git clone <repo>
cd youtube-video-extractor
```

### 2. Set up the backend Python environment

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Create a `.env` file in `backend/` if you need to override any defaults (see [Environment variables](#environment-variables)):

```bash
# minimal — silero VAD avoids the Hugging Face token requirement
echo "WHISPERX_VAD_METHOD=silero" > .env
```

### 3. Pull Ollama models

```bash
# lightweight default (recommended — low memory)
ollama pull qwen2.5:1.5b

# larger models (optional — require 8 GB+ RAM)
ollama pull qwen2.5:7b-instruct
ollama pull llama3.1:8b-instruct
```

### 4. Start Ollama (terminal 1)

```bash
ollama serve
```

### 5. Start Redis (terminal 2)

```bash
redis-server
```

### 6. Start the RQ transcription worker (terminal 3)

Run from `backend/` with the virtualenv active:

```bash
cd backend
source .venv/bin/activate
rq worker transcription
```

### 7. Start the FastAPI backend (terminal 4)

```bash
cd backend
source .venv/bin/activate
uvicorn app.main:app --reload
```

The API is available at `http://localhost:8000`. Verify with:

```bash
curl http://localhost:8000/api/health
```

### 8. Start the Next.js frontend (terminal 5)

```bash
cd frontend
npm install   # first time only
npm run dev
```

The app is available at `http://localhost:3000`.

## Starting the app (subsequent runs)

After the first-time setup, use these steps each time you want to run the app. Open a separate terminal for each long-running process.

### Quick status check

Before starting anything, verify what is already running:

```bash
# Redis
redis-cli ping                          # expect: PONG

# Ollama
curl -s http://localhost:11434/api/version   # expect: {"version":"..."}

# FastAPI backend
curl -s http://localhost:8000/api/health     # expect: {"status":"ok"}

# RQ worker (look for "transcription" queue workers)
rq info --url redis://localhost:6379

# Frontend — open http://localhost:3000 in a browser, or:
curl -s -o /dev/null -w "%{http_code}" http://localhost:3000  # expect: 200
```

### Start each service that is not already running

**Ollama (terminal 1)**
```bash
# Skip if `curl http://localhost:11434/api/version` already returns a version.
ollama serve
```

**Redis (terminal 2)**
```bash
# Skip if `redis-cli ping` returns PONG.
# "Address already in use" on port 6379 also means Redis is already up — no action needed.
redis-server
```

**RQ transcription worker (terminal 3)**
```bash
cd backend
source .venv/bin/activate
rq worker transcription
# Healthy output includes: "Worker rq:worker:... started"
# If it exits immediately, check that Redis is up first.
```

**FastAPI backend (terminal 4)**
```bash
cd backend
source .venv/bin/activate
uvicorn app.main:app --reload
# Healthy output: "Application startup complete."
# Confirm: curl http://localhost:8000/api/health  →  {"status":"ok"}
```

**Next.js frontend (terminal 5)**
```bash
cd frontend
npm run dev
# Healthy output: "Ready - started server on 0.0.0.0:3000"
# Open: http://localhost:3000
```

### Current service status (as of last check)

| Service | Port | Status | Notes |
|---|---|---|---|
| Redis | 6379 | ✅ Running | `redis-cli ping` → `PONG` |
| Ollama | 11434 | ✅ Running | version 0.16.3 |
| FastAPI backend | 8000 | ✗ Not started | run `uvicorn app.main:app --reload` |
| RQ worker | — | ✗ Not started | run `rq worker transcription` |
| Next.js frontend | 3000 | ✗ Not started | run `npm run dev` |

## API endpoints

> The extraction endpoints (`POST /api/videos/extract`, `GET /api/jobs/{id}`, `GET /api/results/{id}`) are being retired in M0. The new staged pipeline is documented in `docs/build-spec.md`.

| Method | Path | Description |
|---|---|---|
| GET | `/api/health` | Health check |
| GET | `/api/models` | List available ASR and LLM models |
| POST | `/api/transcripts` | Submit a new transcription job (M1) |
| GET | `/api/transcripts/{job_id}/status` | Poll transcription job status (M1) |
| GET | `/api/transcripts/{job_id}` | Fetch the timestamped transcript (M1) |
| POST | `/api/transcripts/{transcript_id}/summarize` | Request a comprehensive summary (M3) |
| GET | `/api/summaries/{summary_id}` | Fetch a cached summary (M3) |
| POST | `/api/transcripts/{transcript_id}/qa` | Ask a bounded question over the transcript (M4) |

## Running tests

```bash
cd backend
python -m pytest app/tests/ -v
```

## Testing ASR locally

> The faster-whisper smoke test below is being retired in M0 along with the faster-whisper provider. M1 introduces a WhisperX-based smoke test in its place. Treat this section as historical reference until M1 lands.

You can smoke-test the faster-whisper ASR service against any local WAV file
without running the full server.

**Create a test WAV file** (tone only — confirms model loads, no speech):

```bash
ffmpeg -f lavfi -i "sine=frequency=440:duration=5" -ar 16000 -ac 1 test.wav
```

**Run the smoke test:**

```bash
cd backend
python scripts/smoke_test_asr.py test.wav --model base
```

**With a real speech file:**

```bash
python scripts/smoke_test_asr.py path/to/speech.wav --model base --lang en
```

**Options:**

| Flag | Default | Description |
|---|---|---|
| `--model` | `base` | Whisper model size: `tiny`, `base`, `small`, `medium`, `large-v3` |
| `--lang` | auto | BCP-47 language code; omit to auto-detect |
| `--task` | `transcribe` | `transcribe` or `translate` (translate targets English) |
| `--device` | `cpu` | `cpu` or `cuda` |
| `--compute-type` | `int8` | `int8`, `float16`, or `float32` |

The first run downloads the model weights from Hugging Face (~74 MB for `base`).
Subsequent runs use the local cache.

## Environment variables

Place these in `backend/.env` to override defaults. Key variables:

| Variable | Default | Description |
|---|---|---|
| `DATABASE_URL` | `sqlite:///./app.db` | SQLite database path |
| `AUDIO_CACHE_DIR` | `./audio_cache` | Cached WAVs, per-job work dirs, `uploads_staging/`, and `uploads/{id}/source.mp4` until the job completes |
| `ASR_MAX_WAV_DURATION_SECONDS` | `600` | If normalized WAV is longer (seconds), ASR runs in multiple chunks |
| `ASR_CHUNK_DURATION_SECONDS` | `600` | Maximum length of each ASR chunk (seconds) |
| `MAX_UPLOAD_BYTES` | `2147483648` | Maximum size for `POST /api/transcripts/upload` (default 2 GiB) |
| `USER_CREDENTIALS_FILENAME` | _(empty)_ | If set to a basename only (e.g. `api_credentials.json`), enables `GET`/`PUT /api/user-credentials` to read/write that file **inside** `AUDIO_CACHE_DIR`. Leave empty to disable server-side credential sync. **Do not expose the API to untrusted networks** when this is enabled — the file contains secrets in plaintext. |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL |
| `DEFAULT_LLM_MODEL` | `qwen2.5:1.5b` | Default LLM model |
| `OLLAMA_QWEN_LIGHT_MODEL` | `qwen2.5:1.5b` | Ollama tag for the lightweight Qwen model |
| `OLLAMA_QWEN_MODEL` | `qwen2.5:7b-instruct` | Ollama tag for the full Qwen 7B model |
| `OLLAMA_LLAMA_MODEL` | `llama3.1:8b-instruct` | Ollama tag for the Llama 8B model |
| `WHISPERX_MODEL_SIZE` | `small` | WhisperX model size (`tiny`, `base`, `small`, `medium`, `large-v3`) |
| `WHISPERX_DEVICE` | `cpu` | Device for WhisperX (`cpu` or `cuda`) |
| `WHISPERX_VAD_METHOD` | `pyannote` | VAD backend; set to `silero` to skip the HF token requirement |

**SQLite upgrades:** If you reuse an old `app.db` from before `videos.source_kind` existed, delete it and restart, or start the API once so `init_db` applies the additive migration, or run manually: `ALTER TABLE videos ADD COLUMN source_kind VARCHAR DEFAULT 'youtube';`

**BYOK API keys:** The web UI can store OpenAI-compatible keys in the browser (localStorage) and export/import a JSON backup. Keys are sent to the backend only on summarize/Q&A requests and are not stored in the database. Optional server sync writes the same JSON to a file under `AUDIO_CACHE_DIR` when `USER_CREDENTIALS_FILENAME` is set; treat that file like a secret (`chmod 600`) and never commit it to git.
