import os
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
    ollama_request_timeout: int = 120
    default_llm_model: str = "qwen2.5-7b-instruct"

    audio_cache_dir: str = "./audio_cache"

    whisperx_model_size: str = "large-v2"
    whisperx_device: str = "cuda"
    whisperx_compute_type: str = "float16"
    whisperx_batch_size: int = 8
    whisperx_vad_method: str = "pyannote"
    whisperx_chunk_size: int = 30
    whisperx_align_model: str = ""
    hip_visible_devices: str = ""

    model_config = {"env_file": ".env"}

    def apply_rocm_env(self) -> None:
        if self.hip_visible_devices:
            os.environ["HIP_VISIBLE_DEVICES"] = self.hip_visible_devices
        # ROCm uses the CUDA API surface in PyTorch; device stays "cuda".
        if self.whisperx_device == "cuda" and os.environ.get("HSA_OVERRIDE_GFX_VERSION"):
            pass


@lru_cache()
def get_settings() -> Settings:
    s = Settings()
    s.apply_rocm_env()
    return s
