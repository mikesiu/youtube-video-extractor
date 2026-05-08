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

## Setup

### 1. Clone and configure

```bash
git clone <repo>
cd youtube-video-extractor
cp .env.example .env
# Edit .env if needed
```

### 2. Install backend dependencies

```bash
cd backend
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Pull Ollama models

```bash
ollama pull qwen2.5:7b-instruct
ollama pull llama3.1:8b-instruct
```

### 4. Start Redis

```bash
redis-server
```

### 5. Run the backend

```bash
cd backend
uvicorn app.main:app --reload
```

The API will be available at `http://localhost:8000`.

### 6. (Future) Run the frontend

```bash
cd frontend
npm install
npm run dev
```

The frontend will be available at `http://localhost:3000`.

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

See `.env.example` for all available settings. Key variables:

| Variable | Default | Description |
|---|---|---|
| `DATABASE_URL` | `sqlite:///./app.db` | SQLite database path |
| `AUDIO_CACHE_DIR` | `./audio_cache` | Directory for cached WAV files |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL |
| `DEFAULT_ASR_ENGINE` | `faster_whisper` | Default ASR engine |
| `DEFAULT_LLM_MODEL` | `qwen2.5-7b-instruct` | Default LLM model |
| `WHISPER_MODEL_SIZE` | `base` | Whisper model size for ASR |
| `WHISPER_DEVICE` | `cpu` | Device for faster-whisper (`cpu` or `cuda`) |
| `WHISPER_COMPUTE_TYPE` | `int8` | CTranslate2 quantization type |
