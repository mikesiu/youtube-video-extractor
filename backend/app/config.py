from functools import lru_cache
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    app_env: str = "development"
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    database_url: str = "sqlite:///./app.db"
    redis_url: str = "redis://localhost:6379/0"

    ollama_base_url: str = "http://localhost:11434"
    ollama_qwen_model: str = "qwen2.5:7b-instruct"
    ollama_llama_model: str = "llama3.1:8b-instruct"
    ollama_request_timeout: int = 120  # seconds
    ollama_num_ctx: int = 32768  # context window tokens sent to Ollama; increase for full_transcript mode

    default_asr_engine: str = "faster_whisper"
    default_llm_model: str = "qwen2.5-7b-instruct"

    audio_cache_dir: str = "./audio_cache"

    # Dolphin ASR settings
    dolphin_venv_python: str = ".venv-dolphin/bin/python"
    dolphin_runner_script: str = "scripts/dolphin_runner.py"
    dolphin_model_dir: str = "~/.cache/dolphin"
    dolphin_model_size: str = "small"
    dolphin_device: str = "cpu"

    # faster-whisper settings
    # Model sizes: tiny | base | small | medium | large-v2 | large-v3
    # Larger models are more accurate but require more RAM and are slower.
    whisper_model_size: str = "base"
    whisper_device: str = "cpu"        # "cpu" or "cuda"
    whisper_compute_type: str = "int8"  # int8 | float16 | float32

    # Retrieval settings
    # highlights_first mode uses retrieval_top_k; full_detail uses retrieval_top_k_full_detail.
    retrieval_top_k: int = 10
    retrieval_top_k_full_detail: int = 25
    # Set to true only if sentence-transformers is installed (not in requirements.txt)
    enable_embedding_retrieval: bool = False
    embedding_model_name: str = "all-MiniLM-L6-v2"

    model_config = {"env_file": ".env"}


@lru_cache()
def get_settings() -> Settings:
    return Settings()
