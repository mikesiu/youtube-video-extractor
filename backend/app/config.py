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
    default_llm_model: str = "qwen2.5-7b-instruct"

    audio_cache_dir: str = "./audio_cache"

    model_config = {"env_file": ".env"}


@lru_cache()
def get_settings() -> Settings:
    return Settings()
