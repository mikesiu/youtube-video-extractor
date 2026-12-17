# YouTube Video Extractor

A local-first web app that accepts a YouTube URL and a user prompt, then extracts only the information relevant to the prompt from the video.

## Requirements

### System dependencies

These must be installed on your machine before running the backend **on the host** (Honcho / manual paths). With **Docker Compose**, `ffmpeg` and `Deno` are included in the API/worker image; **Ollama** should still run on the host for local LLMs unless you add a separate Ollama container.

| Dependency | Purpose | Install |
|---|---|---|
| **Python 3.11+** | Backend runtime | [python.org](https://www.python.org) |
| **ffmpeg** | Audio conversion (to 16kHz mono WAV) | `sudo apt install ffmpeg` / `brew install ffmpeg` |
| **Deno** | JS runtime for yt-dlp when fetching YouTube media | [deno.land](https://deno.land) (`curl -fsSL https://deno.land/install.sh \| sh`) or `sudo apt install deno` where available — ensure `deno` is on your `PATH` for the RQ worker |
| **Ollama** | Local LLM serving | [ollama.ai](https://ollama.ai) |
| **Redis** | Job queue and caching | `sudo apt install redis-server` / `brew install redis` (Compose can run Redis in Docker; see [Path B](#path-b--docker-compose-redis--api--worker--frontend-in-one-command) below) |
| **Docker** (optional) | Single-command stack via Compose | [Docker Engine](https://docs.docker.com/engine/) + Compose v2 (`docker compose`) |

> ffmpeg is required for any job that uses speech-to-text (ASR). It must be on your `PATH`.

> **YouTube / yt-dlp:** Without Deno on the `PATH` of the **transcription RQ worker**, yt-dlp may warn that no JS runtime is available; captions often still work, but the WhisperX fallback can miss some audio formats on newer or restricted videos. The backend passes `remote_components=["ejs:github"]` so yt-dlp can fetch the JS challenge solver on demand. **`curl-cffi` is pinned below version 0.15** (see `requirements.txt`): newer `curl_cffi` releases are unsupported by yt-dlp until upstream adds them, otherwise impersonation silently falls back.

### Python dependencies

```bash
cd backend
pip install -r requirements.txt
```

This installs `curl-cffi` in a yt-dlp-compatible version range so YouTube impersonation works.

**Optional — single-process orchestration (Honcho):** From the repo root, `honcho start` runs the API, RQ worker, and Next.js together (see [Running the app](#running-the-app)). Install once:

```bash
cd backend
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
```

**WhisperX (M1) and ROCm:** On AMD GPUs under WSL/Ubuntu, install the ROCm PyTorch wheel first using `backend/requirements-rocm.txt`, then install the rest with `pip install --no-deps -r requirements.txt` so WhisperX does not pull a CUDA-only `torch`. Set `HSA_OVERRIDE_GFX_VERSION` if your GFX version is unsupported. PyAnnote VAD may require accepting model terms on Hugging Face and setting `HF_TOKEN`; if PyAnnote fails to load, the worker falls back to Silero VAD.

**RQ worker (transcription):** The worker listens on the `transcription` queue. In day-to-day use, start it via **Honcho** or **Docker Compose** below instead of a dedicated terminal.

## Running the app

You always need **Ollama** and **Redis** available somewhere (local install, OS service, or Redis inside Docker Compose). The **API**, **RQ worker**, and **Next.js** can run in **one terminal** via Honcho or Docker Compose.

### First-time setup (once)

**1. Clone the repo**

```bash
git clone <repo>
cd youtube-video-extractor
```

**2. Backend virtualenv**

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -r requirements-dev.txt
```

Create a `.env` file in `backend/` if you need to override any defaults (see [Environment variables](#environment-variables)):

```bash
# minimal — silero VAD avoids the Hugging Face token requirement
echo "WHISPERX_VAD_METHOD=silero" > .env
```

**3. Frontend dependencies**

```bash
cd ../frontend
npm install
```

**4. Ollama models**

```bash
# lightweight default (recommended — low memory)
ollama pull qwen2.5:1.5b

# larger models (optional — require 8 GB+ RAM)
ollama pull qwen2.5:7b-instruct
ollama pull llama3.1:8b-instruct
```

### Path A — Single terminal with Honcho (recommended without Docker)

Honcho reads the repo-root [`Procfile`](Procfile) and starts **FastAPI**, **RQ worker**, and **Next.js** together. It does **not** start Redis or Ollama; run those separately (or use your OS service manager so they are already up).

On **Linux/WSL**, the virtualenv lives under **`backend/.venv`** (activate with `source backend/.venv/bin/activate`). On Windows, use `backend\.venv\Scripts\activate`.

1. Start **Redis** (`redis-server` or `brew services start redis`) and **Ollama** (`ollama serve` or a background service).
2. Optional checks: `./scripts/check-prereqs.sh`
3. From the **repository root**:

```bash
honcho start
# or, if honcho is only in the backend venv:
backend/.venv/bin/honcho start
```

**Overmind** users can run the same Procfile: `overmind start` (see [Overmind](https://github.com/DarthSim/overmind)).

Open `http://localhost:3000`. API: `http://localhost:8001` — `curl http://localhost:8001/api/health` should return `{"status":"ok"}`. (Host port `8001` avoids clashing with other apps on `8000`; Redis is published on `6380`.)

From the repo root you can also run `npm run dev:honcho` if you use the root [`package.json`](package.json) and have `honcho` on your `PATH`.

### Path B — Docker Compose (Redis + API + worker + frontend in one command)

Requires [Docker Engine](https://docs.docker.com/engine/) and the Compose plugin (`docker compose`).

1. Start **Ollama on the host** (`ollama serve`) so local LLM calls work from the containers.
2. From the **repository root**:

```bash
docker compose up --build
```

Or: `npm run dev:compose`.

Compose brings up **Redis**, **API**, **RQ worker**, and **Next.js**. The API and worker use `OLLAMA_BASE_URL=http://host.docker.internal:11434` to reach Ollama on the host. On Linux, `extra_hosts: host.docker.internal:host-gateway` is set in [`compose.yaml`](compose.yaml) (Docker 20.10+). On macOS/Windows Docker Desktop, `host.docker.internal` is available by default.

The browser uses `NEXT_PUBLIC_API_URL=http://localhost:8001` so the UI talks to the published API port on the host.

**Caveats:** The [`backend/Dockerfile`](backend/Dockerfile) image is **CPU-oriented** for WhisperX and ASR. For **CUDA / ROCm**, prefer Path A on the host. The first image build downloads large Python wheels (PyTorch, WhisperX, etc.) and can take a long time.

### Path C — Manual multi-terminal (advanced)

Use this when you want each process isolated (for example separate log files or attach a debugger to only uvicorn).

**Quick status check**

```bash
redis-cli ping                          # expect: PONG
curl -s http://localhost:11434/api/version   # expect: {"version":"..."}
curl -s http://localhost:8000/api/health     # expect: {"status":"ok"}
rq info --url redis://localhost:6379
curl -s -o /dev/null -w "%{http_code}" http://localhost:3000  # expect: 200
```

**Start each long-running process**

| Step | Command |
|---|---|
| Ollama | `ollama serve` |
| Redis | `redis-server` (skip if already listening on 6379) |
| RQ worker | `cd backend && source .venv/bin/activate && rq worker transcription` |
| FastAPI | `cd backend && source .venv/bin/activate && uvicorn app.main:app --reload` |
| Next.js | `cd frontend && npm run dev` |

Open `http://localhost:3000`.

## Desktop / installer (Phase 2)

For a double-click or installer experience (wrapping Honcho or Compose, or bundling dependencies), see [`docs/desktop-wrapper-phase2.md`](docs/desktop-wrapper-phase2.md).

## API endpoints

> The extraction endpoints (`POST /api/videos/extract`, `GET /api/jobs/{id}`, `GET /api/results/{id}`) are being retired in M0. The new staged pipeline is documented in `docs/build-spec.md`.

| Method | Path | Description |
|---|---|---|
| GET | `/api/health` | Health check |
| GET | `/api/models` | List available ASR and LLM models |
| POST | `/api/transcripts` | Submit a new transcription job (M1) |
| GET | `/api/transcripts/{job_id}/status` | Poll transcription job status (M1) |
| GET | `/api/transcripts/{job_id}` | Fetch the timestamped transcript (M1) |
| POST | `/api/transcripts/{transcript_id}/summarize` | Request a comprehensive summary (M3); optional `language`: `en` (default) or `zh-Hant` |
| POST | `/api/transcripts/{transcript_id}/knowledge` | Generate a structured knowledge Markdown document; optional `language`: `en` (default) or `zh-Hant` |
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
| `CORS_ALLOW_ORIGINS` | localhost `3000` and `5200` (see `config.py`) | Comma-separated browser origins allowed to call the API. Add your Next.js origin if it uses another port. |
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
| `WHISPERX_NO_REPEAT_NGRAM_SIZE` | `4` | CTranslate2 decode limit to reduce phrase/char loops |
| `WHISPERX_REPETITION_PENALTY` | `1.05` | Mild decode penalty against repeated tokens |

**SQLite upgrades:** If you reuse an old `app.db` from before `videos.source_kind` existed, delete it and restart, or start the API once so `init_db` applies the additive migration, or run manually: `ALTER TABLE videos ADD COLUMN source_kind VARCHAR DEFAULT 'youtube';`

**BYOK API keys:** The web UI can store OpenAI-compatible keys in the browser (localStorage) and export/import a JSON backup. Keys are sent to the backend only on summarize/Q&A requests and are not stored in the database. Optional server sync writes the same JSON to a file under `AUDIO_CACHE_DIR` when `USER_CREDENTIALS_FILENAME` is set; treat that file like a secret (`chmod 600`) and never commit it to git.
