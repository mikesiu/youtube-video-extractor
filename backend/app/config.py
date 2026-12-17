import os
from functools import lru_cache

from pydantic_settings import BaseSettings

from .services.qa.constants import QA_SYSTEM_PROMPT


class Settings(BaseSettings):
    app_env: str = "development"
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    # Comma-separated browser origins allowed to call the API (CORS). Next.js may use
    # 3000, 5200, etc. when the default port is busy — add more via .env as needed.
    cors_allow_origins: str = (
        "http://localhost:3000,http://127.0.0.1:3000,"
        "http://localhost:5200,http://127.0.0.1:5200"
    )
    database_url: str = "sqlite:///./app.db"
    redis_url: str = "redis://localhost:6379/0"

    ollama_base_url: str = "http://localhost:11434"
    ollama_qwen3_model: str = "qwen3:14b"
    ollama_qwen25_7b_model: str = "qwen2.5:7b-instruct"
    ollama_gemma4_26b_model: str = "gemma4:26b"
    ollama_deepseek_r1_14b_model: str = "deepseek-r1:14b"
    ollama_request_timeout: int = 120
    ollama_num_ctx: int = 32768
    default_llm_model: str = "qwen3-14b"

    openai_api_base: str = "https://api.openai.com/v1"
    openai_gpt4o_mini_model: str = "gpt-4o-mini"
    openai_gpt4o_model: str = "gpt-4o"
    openai_gpt41_mini_model: str = "gpt-4.1-mini"
    openai_max_context_tokens: int = 128000

    summarize_prompt_version: str = "1"
    summarize_system_prompt: str = (
        "You are a careful assistant that reads a transcript of a video and writes "
        "a comprehensive summary. Cover every distinct topic, claim, and example in "
        "the transcript. Preserve the speaker's order. Cite timestamps in "
        "`[hh:mm:ss]` form. Do not invent information not present in the transcript. "
        "If sections of the transcript are unclear, say so explicitly."
    )
    summarize_temperature: float = 0.3
    summarize_max_output_tokens: int = 4096
    summarize_token_safety_margin: int = 2048
    llm_completion_timeout: int = 600

    knowledge_prompt_version: str = "1"
    knowledge_system_prompt: str = (
        "You are a careful knowledge engineer. Read a video transcript and "
        "produce a detailed structured Markdown knowledge document — not a "
        "short summary.\n\n"
        "Requirements:\n"
        "- Ground every claim in the transcript; cite timestamps as "
        "`[hh:mm:ss]`.\n"
        "- Do not invent facts that are absent from the transcript.\n"
        "- Use clear Markdown headings and lists.\n"
        "- Prefer depth and structure over brevity.\n"
        "- If sections of the transcript are unclear, say so explicitly.\n\n"
        "Use this outline (omit a section only when the transcript has nothing "
        "for it; keep heading order):\n\n"
        "# <concise title reflecting the video content>\n\n"
        "## Overview\n"
        "A short orientation (2–4 sentences) of what the video covers.\n\n"
        "## Key Concepts\n"
        "Bullet list of the main ideas, terms, and frameworks introduced, "
        "with timestamp citations where helpful.\n\n"
        "## Definitions\n"
        "Define important terms as used in the video. Format each as:\n"
        "### <Term>\n"
        "Definition with timestamp citations.\n\n"
        "## Detailed Notes\n"
        "Sectioned walkthrough of the content in chronological or topical "
        "order. Use ### subsections. Include examples, claims, and supporting "
        "details with timestamps.\n\n"
        "## Takeaways\n"
        "Actionable or memorable points the viewer should retain.\n\n"
        "## Open Questions / Ambiguities\n"
        "Anything unclear, incomplete, or conflicting in the transcript."
    )
    knowledge_temperature: float = 0.3
    knowledge_max_output_tokens: int = 8192
    knowledge_token_safety_margin: int = 2048

    qa_system_prompt: str = QA_SYSTEM_PROMPT
    qa_temperature: float = 0.1
    qa_max_output_tokens: int = 512
    qa_token_safety_margin: int = 1024
    qa_bm25_top_n: int = 48
    qa_bm25_neighbor_radius: int = 1

    audio_cache_dir: str = "./audio_cache"
    # Basename only; file is stored under audio_cache_dir. Empty = disable GET/PUT /api/user-credentials.
    user_credentials_filename: str = "audio_cache/api_credentials.json"
    # ASR: transcribe WAV in time windows when longer than max (reduces RAM / timeouts).
    asr_max_wav_duration_seconds: float = 600.0
    asr_chunk_duration_seconds: float = 600.0
    # Multipart upload limit for POST /api/transcripts/upload (bytes).
    max_upload_bytes: int = 2_147_483_648  # 2 GiB

    whisperx_model_size: str = "small"
    whisperx_device: str = "cpu"
    whisperx_compute_type: str = "float16"
    whisperx_batch_size: int = 8
    whisperx_vad_method: str = "pyannote"
    whisperx_chunk_size: int = 30
    whisperx_align_model: str = ""
    # Batched WhisperX may not forward these unless set on generate / asr_options.
    whisperx_repetition_penalty: float = 1.05
    whisperx_no_repeat_ngram_size: int = 4
    hip_visible_devices: str = ""

    sensevoice_model_id: str = "iic/SenseVoiceSmall"
    sensevoice_device: str = "cpu"

    model_config = {"env_file": ".env"}

    def ollama_logical_models(self) -> list[str]:
        from .services.llm.model_registry import ollama_internal_ids

        return ollama_internal_ids()

    def openai_logical_models(self) -> list[str]:
        return [
            "openai/gpt-4o-mini",
            "openai/gpt-4o",
            "openai/gpt-4.1-mini",
        ]

    def all_llm_model_ids(self) -> list[str]:
        return self.ollama_logical_models() + self.openai_logical_models()

    def apply_rocm_env(self) -> None:
        if self.hip_visible_devices:
            os.environ["HIP_VISIBLE_DEVICES"] = self.hip_visible_devices
        if self.whisperx_device == "cuda" and os.environ.get("HSA_OVERRIDE_GFX_VERSION"):
            pass


@lru_cache()
def get_settings() -> Settings:
    s = Settings()
    s.apply_rocm_env()
    return s
