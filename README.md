# YouTube Video Extractor

A local-first web app that accepts a YouTube URL and a user prompt, then extracts only the information relevant to the prompt from the video.

## Requirements

### System dependencies

These must be installed on your machine before running the backend:

| Dependency | Purpose | Install |
|---|---|---|
| **Python 3.11+** | Backend runtime | [python.org](https://www.python.org) |
| **ffmpeg** | Audio conversion (to 16kHz mono WAV) | `sudo apt install ffmpeg` / `brew install ffmpeg` |
| **Ollama** | Local LLM serving | [ollama.ai](https://ollama.ai) |
| **Redis** | Job queue and caching | `sudo apt install redis-server` / `brew install redis` |

> ffmpeg is required for any job that uses speech-to-text (ASR). It must be on your `PATH`.

### Python dependencies

```bash
cd backend
pip install -r requirements.txt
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

| Method | Path | Description |
|---|---|---|
| GET | `/api/health` | Health check |
| GET | `/api/models` | List available ASR and LLM models |
| POST | `/api/videos/extract` | Submit a new extraction job |
| GET | `/api/jobs/{job_id}` | Poll job status |
| GET | `/api/results/{job_id}` | Fetch extraction result |

## Running tests

```bash
cd backend
python -m pytest app/tests/ -v
```

## Testing ASR locally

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
